"""
Generate world model vs FBA scatter plot data.
Run episodes with PPO, compare predicted vs real FBA delta flux.
"""

import torch
import numpy as np
import cobra
import os

cobra.Configuration().solver = "gurobi"
import pandas as pd
from pathlib import Path
from sb3_contrib import MaskablePPO
from scripts.train.train_rl_v7 import GraphActorCriticPolicyV7
from envs.metabolic_env import GraphWorldEnvV5

device = "cuda" if torch.cuda.is_available() else "cpu"
target_gem = "Dictyoglomus_thermophilum_17"
OUT_CSV = Path("results/world_vs_fba_scatter.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
print("Loading world model...")
ckpt = torch.load(
    "models/graph_world_model_v3_best.pth", map_location=device, weights_only=False
)
from models.architectures.world_model_v3 import GraphWorldModelV3

world_model = GraphWorldModelV3(
    reaction_feat_dim=3,
    hidden_dim=128,
    num_layers=4,
    num_species=100,
    species_emb_dim=32,
    dropout=0.1,
).to(device)
world_model.load_state_dict(ckpt["model"])
world_model.eval()
print("Loading agent...")
agent = MaskablePPO.load("models/graph_ppo_v7_best", device=device)
env = GraphWorldEnvV5(
    world_model, gem_list=[target_gem], top_k_candidates=100, max_kos=5, device=device
)
print("Loading COBRA model...")
df_paths = pd.read_csv("gems_split.csv")
row = df_paths[df_paths["gem_id"] == target_gem].iloc[0]
sbml_path = os.path.join("..", "embl_gems", row["path"])
cobra_model = cobra.io.read_sbml_model(sbml_path)
graph = torch.load(f"data/graphs/{target_gem}.pt", weights_only=False)
reaction_ids = graph.reaction_ids
cobra_rxn_ids = set((r.id for r in cobra_model.reactions))
candidates = env.gem_info[target_gem]["candidate_indices"]
sp_idx = env.gem_to_idx[target_gem]
nr = env.gem_info[target_gem]["num_rxns"]


def run_real_fba(model, ko_reactions, target_rxn_id):
    with model:
        for rxn_id in ko_reactions:
            if rxn_id in model.reactions:
                model.reactions.get_by_id(rxn_id).knock_out()
        sol = model.optimize()
        if sol.status == "optimal" and target_rxn_id in model.reactions:
            return float(sol.fluxes[target_rxn_id])
    raise RuntimeError(f"FBA failed for target {target_rxn_id}: status={sol.status}")


def get_world_flux(ko_mask, target_idx):
    info = env.gem_info[target_gem]
    static_feats = info["static_feats"].to(device)
    ko_t = torch.tensor(ko_mask, dtype=torch.float32, device=device)
    s_indices = info["s_indices"].to(device)
    s_values = info["s_values"].to(device)
    sp_t = torch.tensor(sp_idx, device=device)
    with torch.no_grad():
        v = world_model(
            static_feats,
            ko_t,
            target_idx,
            s_indices,
            s_values,
            info["num_mets"],
            info["num_rxns"],
            sp_t,
        )
    return float(v[target_idx].item())


rows = []
n_trials = 100
print(f"Running {n_trials} trials...")
for trial in range(n_trials):
    obs, _ = env.reset()
    target_cand = int(np.argmax(obs["target_in_candidates"]))
    target_rxn_idx = candidates[target_cand]
    target_rxn_id = reaction_ids[target_rxn_idx]
    if target_rxn_id not in cobra_rxn_ids:
        raise KeyError(f"Target reaction missing from COBRA model: {target_rxn_id}")
    wt_mask = np.ones(nr, dtype=np.float32)
    wm_wt = get_world_flux(wt_mask, target_rxn_idx)
    fba_wt = run_real_fba(cobra_model, [], target_rxn_id)
    ko_ids = []
    ko_indices = []
    done = False
    while not done:
        mask = env.action_masks()
        action, _ = agent.predict(obs, deterministic=True, action_masks=mask)
        action = int(action)
        if action < len(candidates):
            idx = candidates[action]
            ko_indices.append(idx)
            ko_ids.append(reaction_ids[idx])
        obs, reward, done, _, info = env.step(action)
    final_mask = np.ones(nr, dtype=np.float32)
    for idx in ko_indices:
        final_mask[idx] = 0.0
    wm_final = get_world_flux(final_mask, target_rxn_idx)
    fba_final = run_real_fba(cobra_model, ko_ids, target_rxn_id)
    rows.append(
        {
            "trial": trial,
            "target_rxn": target_rxn_id,
            "wm_wt": wm_wt,
            "fba_wt": fba_wt,
            "wm_final": wm_final,
            "fba_final": fba_final,
            "wm_delta": wm_final - wm_wt,
            "fba_delta": fba_final - fba_wt,
            "n_kos": len(ko_ids),
            "ko_ids": ";".join(ko_ids),
        }
    )
    if (trial + 1) % 20 == 0:
        print(f"  Trial {trial + 1}/{n_trials}")
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"\nSaved {len(df)} rows to {OUT_CSV}")
print(df.describe())
