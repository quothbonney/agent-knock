"""
Graph World Model v2 - Fixed to actually learn KO→flux causality.

Key fixes:
1. KO gating: Zero out messages from KO'd reactions (structural, not just a feature)
2. Global goal embedding: Target is a global context, not a sparse one-hot
3. Separate species embedding broadcast
"""

import torch
import torch.nn as nn


class GraphWorldModelV2(nn.Module):
    """
    Graph world model with proper KO gating and goal conditioning.

    KO'd reactions have their messages zeroed out - they can't just be ignored as a feature.
    Goal is represented as a global embedding concatenated to all nodes.
    """

    def __init__(
        self,
        reaction_feat_dim=3,
        hidden_dim=128,
        num_layers=4,
        num_species=1000,
        species_emb_dim=32,
        goal_emb_dim=32,
        max_reactions=3000,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.species_emb = nn.Embedding(num_species, species_emb_dim)
        self.goal_emb = nn.Embedding(max_reactions, goal_emb_dim)
        self.reaction_in = nn.Linear(
            reaction_feat_dim + species_emb_dim + goal_emb_dim, hidden_dim
        )
        self.metabolite_emb = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "r2m": nn.Linear(hidden_dim, hidden_dim),
                        "m2r": nn.Linear(hidden_dim, hidden_dim),
                        "r_norm": nn.LayerNorm(hidden_dim),
                        "m_norm": nn.LayerNorm(hidden_dim),
                    }
                )
            )
        self.reaction_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        static_feats,
        ko_mask,
        target_idx,
        s_indices,
        s_values,
        num_mets,
        num_rxns,
        species_idx,
    ):
        """
        static_feats: [Nr, 3] - [rev, lb_sign, ub_sign]
        ko_mask: [Nr] - 1 for active, 0 for KO'd
        target_idx: scalar - which reaction is the optimization target
        s_indices: [2, nnz] sparse S matrix indices
        s_values: [nnz] stoichiometric coefficients
        num_mets, num_rxns: dimensions
        species_idx: scalar species index

        Returns: [Nr] predicted fluxes
        """
        device = static_feats.device
        sp_emb = self.species_emb(species_idx)
        sp_broadcast = sp_emb.unsqueeze(0).expand(num_rxns, -1)
        target_idx_clamped = min(target_idx, self.goal_emb.num_embeddings - 1)
        goal_emb = self.goal_emb(torch.tensor(target_idx_clamped, device=device))
        goal_broadcast = goal_emb.unsqueeze(0).expand(num_rxns, -1)
        x_in = torch.cat([static_feats, sp_broadcast, goal_broadcast], dim=1)
        h_r = self.reaction_in(x_in)
        h_m = self.metabolite_emb.expand(num_mets, -1).to(device)
        s_abs = s_values.abs().float()
        ko_gate = ko_mask.float().unsqueeze(-1)
        for layer in self.layers:
            msg_r = layer["r2m"](h_r) * ko_gate
            S_r2m = torch.sparse_coo_tensor(
                s_indices, s_abs, (num_mets, num_rxns), device=device
            )
            h_m_agg = torch.sparse.mm(S_r2m, msg_r)
            h_m = layer["m_norm"](h_m + torch.relu(h_m_agg))
            msg_m = layer["m2r"](h_m)
            S_m2r = torch.sparse_coo_tensor(
                torch.stack([s_indices[1], s_indices[0]]),
                s_abs,
                (num_rxns, num_mets),
                device=device,
            )
            h_r_agg = torch.sparse.mm(S_m2r, msg_m)
            h_r = layer["r_norm"](h_r + torch.relu(h_r_agg) * ko_gate)
        v_hat = self.reaction_out(h_r).squeeze(-1)
        v_hat = v_hat * ko_mask.float()
        return v_hat
