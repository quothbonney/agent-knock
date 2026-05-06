"""
RL Environment v5 - Production multi-GEM environment.

Key improvements over v4:
1. Per-GEM reward normalization with precomputed baselines
2. GEM embedding in observations for multi-task learning
3. Cleaner candidate selection with WT flux info
4. Support for both single-GEM and multi-GEM modes
5. FBA validation interface
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import os
import pandas as pd
from models.architectures.world_model import GraphWorldModelV2
import cobra


class GraphWorldEnvV5(gym.Env):
    """
    Production RL environment for multi-GEM metabolic design.

    Key features:
    - Per-GEM reward normalization using precomputed (mu, sigma)
    - GEM embedding for multi-task learning
    - Candidate reactions filtered by WT flux magnitude
    - Action masking for valid KOs only
    - Optional exact FBA mode (bypasses World Model)
    """

    def __init__(
        self,
        world_model,
        graphs_dir="data/graphs",
        gems_split_csv="gems_split.csv",
        split="train",
        max_kos=5,
        device="cuda",
        gem_list=None,
        top_k_candidates=100,
        reward_baselines=None,
        gem_sample_weights=None,
        use_fba=False,
        embl_gems_dir=None,
    ):
        """
        Args:
            world_model: Trained GraphWorldModel for flux prediction (optional if use_fba=True)
            gem_list: List of specific GEMs to use (None = use split)
            top_k_candidates: Number of candidate reactions per GEM
            reward_baselines: Dict {gem_id: (mu, sigma)} for reward normalization
            gem_sample_weights: Dict {gem_id: weight} for non-uniform GEM sampling
            use_fba: If True, uses exact COBRApy FBA instead of World Model
            embl_gems_dir: Directory containing .xml/.json GEM files (needed for FBA)
        """
        super().__init__()
        self.world_model = world_model
        if self.world_model:
            self.world_model.eval()
        self.device = device
        self.max_kos = max_kos
        self.top_k = top_k_candidates
        self.reward_baselines = reward_baselines or {}
        self.gem_sample_weights = gem_sample_weights
        self.use_fba = use_fba
        package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.embl_gems_dir = embl_gems_dir or os.path.abspath(
            os.path.join(package_root, "..", "embl_gems")
        )
        df = pd.read_csv(gems_split_csv)
        self.all_gem_ids = sorted(df["gem_id"].unique())
        self.gem_to_idx = {gem_id: i for (i, gem_id) in enumerate(self.all_gem_ids)}
        self.num_species = len(self.all_gem_ids)
        if gem_list is not None:
            self.gem_ids = gem_list
        elif split != "all":
            df = df[df["split"] == split]
            self.gem_ids = df["gem_id"].tolist()
        else:
            self.gem_ids = self.all_gem_ids
        self.cobra_models = {}
        self.gem_info = {}
        for gem_id in self.gem_ids:
            if self.use_fba:
                path_row = df[df["gem_id"] == gem_id]
                if not path_row.empty:
                    rel_path = path_row.iloc[0]["path"]
                    full_path = os.path.join(self.embl_gems_dir, rel_path)
                    if os.path.exists(full_path):
                        model = cobra.io.read_sbml_model(full_path)
                        self.cobra_models[gem_id] = model
            graph_path = os.path.join(graphs_dir, f"{gem_id}.pt")
            if os.path.exists(graph_path):
                g = torch.load(graph_path, weights_only=False)
                nr = g["reaction"].num_nodes
                wt_flux = self._compute_wt_flux(g, gem_id)
                flux_abs = np.abs(wt_flux)
                n_cands = min(self.top_k, nr)
                candidate_indices = np.argsort(flux_abs)[-n_cands:]
                candidate_indices = np.sort(candidate_indices)
                reaction_ids = g.reaction_ids if hasattr(g, "reaction_ids") else None
                idx_to_id = None
                if reaction_ids:
                    idx_to_id = {i: reaction_ids[i] for i in range(len(reaction_ids))}
                self.gem_info[gem_id] = {
                    "static_feats": g["reaction"].x,
                    "num_rxns": nr,
                    "num_mets": g["metabolite"].num_nodes,
                    "s_indices": torch.stack([g.s_row, g.s_col]),
                    "s_values": g.s_val,
                    "candidate_indices": candidate_indices,
                    "wt_flux": wt_flux,
                    "reaction_ids": reaction_ids,
                    "idx_to_id": idx_to_id,
                }
        if self.use_fba:
            self.valid_gems = [
                g for g in self.gem_ids if g in self.gem_info and g in self.cobra_models
            ]
        else:
            self.valid_gems = [g for g in self.gem_ids if g in self.gem_info]
        if not self.valid_gems:
            raise ValueError(
                f"No valid GEMs found! gem_ids={self.gem_ids}, use_fba={use_fba}"
            )
        if self.gem_sample_weights:
            weights = np.array(
                [self.gem_sample_weights.get(g, 1.0) for g in self.valid_gems]
            )
            self.gem_probs = weights / weights.sum()
        else:
            self.gem_probs = None
        self.action_space = spaces.Discrete(self.top_k)
        self.observation_space = spaces.Dict(
            {
                "candidate_ko_mask": spaces.Box(
                    low=0, high=1, shape=(self.top_k,), dtype=np.float32
                ),
                "candidate_wt_flux": spaces.Box(
                    low=-100, high=100, shape=(self.top_k,), dtype=np.float32
                ),
                "target_in_candidates": spaces.Box(
                    low=0, high=1, shape=(self.top_k,), dtype=np.float32
                ),
                "gem_embedding": spaces.Box(
                    low=0, high=1, shape=(self.num_species,), dtype=np.float32
                ),
                "num_kos_remaining": spaces.Box(
                    low=0, high=max_kos, shape=(1,), dtype=np.float32
                ),
                "candidate_gnn_emb": spaces.Box(
                    low=-10, high=10, shape=(self.top_k, 128), dtype=np.float32
                ),
            }
        )
        self.current_gem_id = None
        self.current_ko_mask = None
        self.current_target_idx = None
        self.num_kos = 0
        self.initial_flux = None

    def _compute_wt_flux(self, graph, gem_id):
        """Compute wild-type flux prediction (using FBA or WM)."""
        nr = graph["reaction"].num_nodes
        if self.use_fba and gem_id in self.cobra_models:
            model = self.cobra_models[gem_id]
            rxn_ids = graph.reaction_ids
            with model:
                sol = model.optimize()
                if sol.status != "optimal":
                    raise RuntimeError(f"FBA failed for {gem_id}: status={sol.status}")
                fluxes = np.zeros(nr, dtype=np.float32)
                for i, rid in enumerate(rxn_ids):
                    fluxes[i] = sol.fluxes[rid]
                return fluxes
        nm = graph["metabolite"].num_nodes
        static_feats = graph["reaction"].x.to(self.device)
        ko_mask = torch.ones(nr, device=self.device)
        s_indices = torch.stack([graph.s_row, graph.s_col]).to(self.device)
        s_values = graph.s_val.to(self.device)
        sp_idx = torch.tensor(self.gem_to_idx[gem_id], device=self.device)
        with torch.no_grad():
            v = self.world_model(
                static_feats, ko_mask, 0, s_indices, s_values, nm, nr, sp_idx
            )
        return v.cpu().numpy()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.gem_probs is not None:
            idx = self.np_random.choice(len(self.valid_gems), p=self.gem_probs)
            self.current_gem_id = self.valid_gems[idx]
        else:
            self.current_gem_id = self.np_random.choice(self.valid_gems)
        info = self.gem_info[self.current_gem_id]
        nr = info["num_rxns"]
        candidates = info["candidate_indices"]
        self.current_ko_mask = np.ones(nr, dtype=np.float32)
        target_cand_idx = self.np_random.integers(0, len(candidates))
        self.current_target_idx = candidates[target_cand_idx]
        self.num_kos = 0
        self.initial_flux = self._predict_target_flux()
        return (
            self._get_obs(),
            {"action_mask": self.action_masks(), "gem_id": self.current_gem_id},
        )

    def _get_obs(self):
        info = self.gem_info[self.current_gem_id]
        candidates = info["candidate_indices"]
        n_cands = len(candidates)
        cand_ko = np.zeros(self.top_k, dtype=np.float32)
        cand_ko[:n_cands] = self.current_ko_mask[candidates]
        cand_flux = np.zeros(self.top_k, dtype=np.float32)
        wt = info["wt_flux"]
        wt_std = np.std(wt) + 1e-08
        cand_flux[:n_cands] = np.clip(wt[candidates] / wt_std, -10, 10)
        target_ind = np.zeros(self.top_k, dtype=np.float32)
        target_pos = np.where(candidates == self.current_target_idx)[0]
        if len(target_pos) > 0:
            target_ind[target_pos[0]] = 1.0
        gem_emb = np.zeros(self.num_species, dtype=np.float32)
        gem_emb[self.gem_to_idx[self.current_gem_id]] = 1.0
        cand_gnn_emb = np.zeros((self.top_k, 128), dtype=np.float32)
        if hasattr(self.world_model, "get_reaction_embeddings"):
            nr = info["num_rxns"]
            static_feats = info["static_feats"].to(self.device)
            ko_mask = torch.tensor(
                self.current_ko_mask, dtype=torch.float, device=self.device
            )
            s_indices = info["s_indices"].to(self.device)
            s_values = info["s_values"].to(self.device)
            sp_idx = torch.tensor(
                self.gem_to_idx[self.current_gem_id], device=self.device
            )
            with torch.no_grad():
                h_r = self.world_model.get_reaction_embeddings(
                    static_feats,
                    ko_mask,
                    self.current_target_idx,
                    s_indices,
                    s_values,
                    info["num_mets"],
                    nr,
                    sp_idx,
                )
            candidate_embs = h_r[candidates]
            cand_gnn_emb[:n_cands] = candidate_embs.cpu().numpy()
        return {
            "candidate_ko_mask": cand_ko,
            "candidate_wt_flux": cand_flux,
            "target_in_candidates": target_ind,
            "gem_embedding": gem_emb,
            "num_kos_remaining": np.array(
                [self.max_kos - self.num_kos], dtype=np.float32
            ),
            "candidate_gnn_emb": cand_gnn_emb,
        }

    def action_masks(self) -> np.ndarray:
        """Mask over candidate actions."""
        info = self.gem_info[self.current_gem_id]
        candidates = info["candidate_indices"]
        n_cands = len(candidates)
        mask = np.zeros(self.top_k, dtype=bool)
        for i in range(n_cands):
            rxn_idx = candidates[i]
            if (
                self.current_ko_mask[rxn_idx] == 1
                and rxn_idx != self.current_target_idx
            ):
                mask[i] = True
        return mask

    def _predict_target_flux(self):
        """Predict flux of target reaction (FBA or WM)."""
        if self.use_fba:
            model = self.cobra_models[self.current_gem_id]
            info = self.gem_info[self.current_gem_id]
            idx_to_id = info["idx_to_id"]
            if idx_to_id is None:
                raise RuntimeError(f"Missing reaction IDs for {self.current_gem_id}")
            target_id = idx_to_id[self.current_target_idx]
            ko_indices = np.where(self.current_ko_mask == 0)[0]
            ko_ids = [idx_to_id[i] for i in ko_indices if i in idx_to_id]
            with model:
                for rxn_id in ko_ids:
                    model.reactions.get_by_id(rxn_id).knock_out()
                sol = model.optimize()
                if sol.status != "optimal":
                    raise RuntimeError(
                        f"FBA failed for {self.current_gem_id}: status={sol.status}"
                    )
                return sol.fluxes[target_id]
        info = self.gem_info[self.current_gem_id]
        nr = info["num_rxns"]
        static_feats = info["static_feats"].to(self.device)
        ko_mask = torch.tensor(
            self.current_ko_mask, dtype=torch.float, device=self.device
        )
        s_indices = info["s_indices"].to(self.device)
        s_values = info["s_values"].to(self.device)
        sp_idx = torch.tensor(self.gem_to_idx[self.current_gem_id], device=self.device)
        with torch.no_grad():
            v = self.world_model(
                static_feats,
                ko_mask,
                self.current_target_idx,
                s_indices,
                s_values,
                info["num_mets"],
                nr,
                sp_idx,
            )
        return v[self.current_target_idx].item()

    def step(self, action):
        info = self.gem_info[self.current_gem_id]
        candidates = info["candidate_indices"]
        n_cands = len(candidates)
        reward = 0
        terminated = False
        if action < n_cands:
            rxn_idx = candidates[action]
            if (
                self.current_ko_mask[rxn_idx] == 1
                and rxn_idx != self.current_target_idx
            ):
                self.current_ko_mask[rxn_idx] = 0
                self.num_kos += 1
        if self.num_kos >= self.max_kos:
            terminated = True
        if not self.action_masks().any():
            terminated = True
        delta_flux = None
        if terminated:
            final_flux = self._predict_target_flux()
            delta_flux = final_flux - self.initial_flux
            if self.current_gem_id in self.reward_baselines:
                mu, sigma = self.reward_baselines[self.current_gem_id]
                reward = (delta_flux - mu) / (sigma + 1e-08)
            else:
                reward = delta_flux * 100.0
        obs = self._get_obs()
        return (
            obs,
            reward,
            terminated,
            False,
            {
                "action_mask": self.action_masks(),
                "flux": self._predict_target_flux() if terminated else None,
                "initial_flux": self.initial_flux,
                "delta_flux": delta_flux,
                "gem_id": self.current_gem_id,
            },
        )

    def get_ko_set(self):
        """Return current KO set as reaction indices."""
        return np.where(self.current_ko_mask == 0)[0].tolist()

    def get_ko_reaction_ids(self):
        """Return current KO set as reaction IDs."""
        info = self.gem_info[self.current_gem_id]
        rxn_ids = info.get("reaction_ids")
        if rxn_ids is None:
            return self.get_ko_set()
        ko_indices = self.get_ko_set()
        return [rxn_ids[i] for i in ko_indices]


def compute_per_gem_baselines(env, n_episodes_per_gem=50):
    """
    Compute (mu, sigma) of delta_flux under random policy for each GEM.
    Returns dict {gem_id: (mu, sigma)}.
    """
    baselines = {}
    for gem_id in env.valid_gems:
        delta_fluxes = []
        original_gems = env.valid_gems
        env.valid_gems = [gem_id]
        for _ in range(n_episodes_per_gem):
            obs, info = env.reset()
            done = False
            while not done:
                mask = env.action_masks()
                valid = np.where(mask)[0]
                if len(valid) == 0:
                    break
                action = np.random.choice(valid)
                obs, reward, done, _, info = env.step(action)
            if info.get("delta_flux") is not None:
                delta_fluxes.append(info["delta_flux"])
        env.valid_gems = original_gems
        if len(delta_fluxes) > 0:
            baselines[gem_id] = (
                float(np.mean(delta_fluxes)),
                float(np.std(delta_fluxes)) + 1e-08,
            )
        else:
            baselines[gem_id] = (0.0, 1.0)
    return baselines
