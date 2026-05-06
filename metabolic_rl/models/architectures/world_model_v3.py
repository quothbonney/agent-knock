"""
Graph World Model v3 - Production version with dropout for regularization.

Changes from v2:
1. Dropout in reaction/metabolite MLPs (not in message passing)
2. Configurable dropout rate
3. Same KO gating and goal conditioning as v2
"""

import torch
import torch.nn as nn


class GraphWorldModelV3(nn.Module):
    """
    Graph world model with KO gating, goal conditioning, and dropout.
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
        dropout=0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.species_emb = nn.Embedding(num_species, species_emb_dim)
        self.goal_emb = nn.Embedding(max_reactions, goal_emb_dim)
        self.reaction_in = nn.Sequential(
            nn.Linear(reaction_feat_dim + species_emb_dim + goal_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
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
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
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
        device = static_feats.device
        sp_emb = self.species_emb(species_idx)
        sp_broadcast = sp_emb.unsqueeze(0).expand(num_rxns, -1)
        target_idx_clamped = min(target_idx, self.goal_emb.num_embeddings - 1)
        goal_emb = self.goal_emb.weight[target_idx_clamped]
        goal_broadcast = goal_emb.unsqueeze(0).expand(num_rxns, -1)
        x_in = torch.cat([static_feats, sp_broadcast, goal_broadcast], dim=1)
        h_r = self.reaction_in(x_in)
        h_m = self.metabolite_emb.expand(num_mets, -1)
        s_abs = s_values.abs()
        ko_gate = ko_mask.unsqueeze(-1)
        S_r2m = torch.sparse_coo_tensor(
            s_indices, s_abs, (num_mets, num_rxns), device=device
        ).coalesce()
        S_m2r = torch.sparse_coo_tensor(
            torch.stack([s_indices[1], s_indices[0]]),
            s_abs,
            (num_rxns, num_mets),
            device=device,
        ).coalesce()
        for layer in self.layers:
            msg_r = layer["r2m"](h_r) * ko_gate
            h_m_agg = torch.sparse.mm(S_r2m, msg_r)
            h_m = layer["m_norm"](h_m + torch.relu(h_m_agg))
            msg_m = layer["m2r"](h_m)
            h_r_agg = torch.sparse.mm(S_m2r, msg_m)
            h_r = layer["r_norm"](h_r + torch.relu(h_r_agg) * ko_gate)
        v_hat = self.reaction_out(h_r).squeeze(-1) * ko_mask
        return v_hat

    def get_reaction_embeddings(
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
        device = static_feats.device
        sp_emb = self.species_emb(species_idx)
        sp_broadcast = sp_emb.unsqueeze(0).expand(num_rxns, -1)
        target_idx_clamped = min(target_idx, self.goal_emb.num_embeddings - 1)
        goal_emb = self.goal_emb.weight[target_idx_clamped]
        goal_broadcast = goal_emb.unsqueeze(0).expand(num_rxns, -1)
        x_in = torch.cat([static_feats, sp_broadcast, goal_broadcast], dim=1)
        h_r = self.reaction_in(x_in)
        h_m = self.metabolite_emb.expand(num_mets, -1)
        s_abs = s_values.abs()
        ko_gate = ko_mask.unsqueeze(-1)
        S_r2m = torch.sparse_coo_tensor(
            s_indices, s_abs, (num_mets, num_rxns), device=device
        ).coalesce()
        S_m2r = torch.sparse_coo_tensor(
            torch.stack([s_indices[1], s_indices[0]]),
            s_abs,
            (num_rxns, num_mets),
            device=device,
        ).coalesce()
        for layer in self.layers:
            msg_r = layer["r2m"](h_r) * ko_gate
            h_m_agg = torch.sparse.mm(S_r2m, msg_r)
            h_m = layer["m_norm"](h_m + torch.relu(h_m_agg))
            msg_m = layer["m2r"](h_m)
            h_r_agg = torch.sparse.mm(S_m2r, msg_m)
            h_r = layer["r_norm"](h_r + torch.relu(h_r_agg) * ko_gate)
        return h_r
