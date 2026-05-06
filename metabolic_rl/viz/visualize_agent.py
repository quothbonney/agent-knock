"""
Generate a standalone HTML visualization of the RL agent's design.

1. Loads the RL agent (v7) and World Model (v3).
2. Runs an episode on Dictyoglomus_thermophilum_17.
3. Computes real FBA fluxes for WT and the Agent's Mutant.
4. Generates 'agent_viz.html' with embedded Escher builder and flux data.
"""

import torch
import numpy as np
import cobra
import json
import os

cobra.Configuration().solver = "gurobi"
from sb3_contrib import MaskablePPO
import pandas as pd
from scripts.train.train_rl_v7 import GraphActorCriticPolicyV7
from envs.metabolic_env import GraphWorldEnvV5
from models.architectures.world_model_v3 import GraphWorldModelV3


def main():
    device = torch.device("cpu")
    GEM_ID = "Dictyoglomus_thermophilum_17"
    print(f"Loading World Model...")
    wm_path = "models/graph_world_model_v3_best.pth"
    wm_ckpt = torch.load(wm_path, map_location=device, weights_only=False)
    world_model = GraphWorldModelV3(
        reaction_feat_dim=3,
        hidden_dim=128,
        num_layers=4,
        num_species=100,
        species_emb_dim=32,
        dropout=0.1,
    ).to(device)
    print("Loaded v3 World Model")
    world_model.load_state_dict(wm_ckpt["model"])
    world_model.eval()
    print(f"Creating Environment for {GEM_ID}...")
    env = GraphWorldEnvV5(
        world_model, gem_list=[GEM_ID], top_k_candidates=100, max_kos=5, device=device
    )
    print(f"Loading Agent...")
    model_path = "models/graph_ppo_v7_best"
    model = MaskablePPO.load(model_path, device=device)
    print("Running Agent Episode...")
    obs, info = env.reset()
    done = False
    ko_indices = []
    while not done:
        action_mask = env.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=action_mask)
        candidates = env.gem_info[GEM_ID]["candidate_indices"]
        if action < len(candidates):
            rxn_idx = candidates[action]
            ko_indices.append(int(rxn_idx))
        obs, reward, done, _, info = env.step(action)
    print(f"Agent finished. Predicted Flux Change: {info['delta_flux']:.4f}")
    print(f"Proposed KOs (indices): {ko_indices}")
    print("Running FBA validation...")
    df = pd.read_csv("gems_split.csv")
    row = df[df["gem_id"] == GEM_ID].iloc[0]
    cobra_model = cobra.io.read_sbml_model(os.path.join("..", "embl_gems", row["path"]))
    g = torch.load(f"data/graphs/{GEM_ID}.pt", weights_only=False)
    graph_rxn_ids = g.reaction_ids
    ko_rxn_ids = []
    for idx in ko_indices:
        ko_rxn_ids.append(graph_rxn_ids[idx])
    print(f"KO Reaction IDs: {ko_rxn_ids}")
    with cobra_model:
        sol = cobra_model.optimize()
        wt_fluxes = sol.fluxes.to_dict()
        wt_obj = sol.objective_value
    with cobra_model:
        for rid in ko_rxn_ids:
            if rid in cobra_model.reactions:
                cobra_model.reactions.get_by_id(rid).knock_out()
        sol_mut = cobra_model.optimize()
        if sol_mut.status != "optimal":
            raise RuntimeError(f"FBA failed for mutant: status={sol_mut.status}")
        mut_fluxes = sol_mut.fluxes.to_dict()
        mut_obj = sol_mut.objective_value
    print(f"Growth: WT={wt_obj:.4f} -> Mutant={mut_obj:.4f}")
    wt_fluxes = {k: round(v, 6) for (k, v) in wt_fluxes.items()}
    mut_fluxes = {k: round(v, 6) for (k, v) in mut_fluxes.items()}
    model_json_str = cobra.io.to_json(cobra_model)
    data_dump = {
        "wt_fluxes": wt_fluxes,
        "mutant_fluxes": mut_fluxes,
        "ko_reactions": ko_rxn_ids,
        "gem_id": GEM_ID,
        "wt_obj": wt_obj,
        "mut_obj": mut_obj,
    }
    html_content = f"""\n<!DOCTYPE html>\n<html>\n<head>\n    <title>RL Metabolic Designer - {GEM_ID}</title>\n    <meta charset="utf-8"/>\n    <script src="https://unpkg.com/escher@1.7.3/dist/escher.min.js"></script>\n    <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>\n    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/twitter-bootstrap/4.6.0/css/bootstrap.min.css">\n    <style>\n        body {{ padding: 20px; }}\n        #map_container {{ height: 800px; width: 100%; border: 1px solid #ccc; }}\n        .control-panel {{ margin-bottom: 20px; padding: 15px; background: #f8f9fa; border-radius: 5px; }}\n        .highlight {{ font-weight: bold; color: #d9534f; }}\n    </style>\n</head>\n<body>\n    <div class="container-fluid">\n        <h2>RL Metabolic Design: <i>{GEM_ID}</i></h2>\n        \n        <div class="row control-panel">\n            <div class="col-md-3">\n                <label>Visualization Mode:</label>\n                <select id="flux-selector" class="form-control">\n                    <option value="wt">Wild Type Fluxes</option>\n                    <option value="mutant" selected>RL Mutant Fluxes</option>\n                    <option value="diff">Flux Difference (Mutant - WT)</option>\n                </select>\n            </div>\n            <div class="col-md-6">\n                <p><strong>Growth:</strong> WT: {wt_obj:.4f} &rarr; Mutant: <span id="obj-val">{mut_obj:.4f}</span></p>\n                <p><strong>Knockouts:</strong> <span class="highlight">{', '.join(ko_rxn_ids)}</span></p>\n            </div>\n            <div class="col-md-3">\n                <button class="btn btn-primary" onclick="resetCamera()">Reset View</button>\n            </div>\n        </div>\n\n        <div id="map_container"></div>\n    </div>\n\n    <script>\n        const modelData = {model_json_str};\n        const simData = {json.dumps(data_dump)};\n        let escherBuilder = null;\n\n        function initEscher() {{\n            const options = {{\n                menu: 'all',\n                fill_screen: false,\n                never_ask_before_quit: true,\n                show_gene_reaction_rules: false\n            }};\n            \n            escherBuilder = escher.Builder(null, modelData, simData.wt_fluxes, d3.select('#map_container'), options);\n            updateFluxes();\n        }}\n\n        function updateFluxes() {{\n            const mode = $('#flux-selector').val();\n            let fluxData = {{}};\n            \n            if (mode === 'wt') {{\n                fluxData = simData.wt_fluxes;\n            }} else if (mode === 'mutant') {{\n                fluxData = simData.mutant_fluxes;\n            }} else if (mode === 'diff') {{\n                for (const rxn in simData.wt_fluxes) {{\n                    const wt = simData.wt_fluxes[rxn] || 0;\n                    const mut = simData.mutant_fluxes[rxn] || 0;\n                    fluxData[rxn] = mut - wt;\n                }}\n            }}\n            escherBuilder.set_reaction_data(fluxData);\n        }}\n\n        function resetCamera() {{\n            escherBuilder.map.zoom_extent_canvas();\n        }}\n\n        $(document).ready(function() {{\n            initEscher();\n            $('#flux-selector').change(updateFluxes);\n        }});\n    </script>\n</body>\n</html>\n    """
    with open("agent_viz.html", "w") as f:
        f.write(html_content)
    print("\nGenerated 'agent_viz.html'.")


if __name__ == "__main__":
    main()
