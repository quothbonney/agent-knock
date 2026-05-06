"""
Graph dataset v2 - With in-GEM train/val splits for proper debugging.

Key changes:
1. Split samples within each GEM (not across GEMs) for in-distribution validation
2. Separate static features from KO/target for cleaner model input
3. Cross-GEM test set kept separate
"""

import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class GraphFluxDatasetV2(Dataset):
    """
    Dataset with in-GEM train/val splits.

    split='train_in' or 'val_in': 80/20 split of samples within train GEMs
    split='test_cross': held-out GEMs for cross-GEM generalization test
    """

    def __init__(
        self,
        split,
        datasets_dir=os.path.join(PROJECT_ROOT, "data/flux_datasets"),
        graphs_dir=os.path.join(PROJECT_ROOT, "data/graphs"),
        gems_split_csv=os.path.join(PROJECT_ROOT, "gems_split.csv"),
        in_gem_val_ratio=0.2,
        seed=42,
    ):
        self.datasets_dir = datasets_dir
        self.graphs_dir = graphs_dir
        df = pd.read_csv(gems_split_csv)
        self.all_gem_ids = sorted(df["gem_id"].unique())
        self.gem_to_idx = {gem_id: i for (i, gem_id) in enumerate(self.all_gem_ids)}
        self.num_species = len(self.all_gem_ids)
        if split in ["train_in", "val_in"]:
            gem_df = df[df["split"] == "train"]
        elif split == "test_cross":
            gem_df = df[df["split"].isin(["val", "test"])]
        else:
            gem_df = df
        self.samples = []
        self.graph_cache = {}
        self.data_cache = {}
        rng = np.random.RandomState(seed)
        print(f"Indexing {split} dataset...")
        for _, row in gem_df.iterrows():
            gem_id = row["gem_id"]
            npz_path = os.path.join(datasets_dir, f"{gem_id}_samples.npz")
            graph_path = os.path.join(graphs_dir, f"{gem_id}.pt")
            if not os.path.exists(npz_path) or not os.path.exists(graph_path):
                continue
            with np.load(npz_path) as data:
                n_samples = data["target_rxn_idx"].shape[0]
            if split in ["train_in", "val_in"]:
                indices = np.arange(n_samples)
                rng.shuffle(indices)
                n_val = int(n_samples * in_gem_val_ratio)
                if split == "train_in":
                    sample_indices = indices[n_val:]
                else:
                    sample_indices = indices[:n_val]
            else:
                sample_indices = range(n_samples)
            for i in sample_indices:
                self.samples.append((gem_id, int(i)))
        n_gems = len(set((s[0] for s in self.samples)))
        print(f"Found {len(self.samples)} samples across {n_gems} GEMs.")

    def __len__(self):
        return len(self.samples)

    def _load_graph(self, gem_id):
        if gem_id not in self.graph_cache:
            graph_path = os.path.join(self.graphs_dir, f"{gem_id}.pt")
            self.graph_cache[gem_id] = torch.load(graph_path, weights_only=False)
        return self.graph_cache[gem_id]

    def _load_data(self, gem_id):
        if gem_id not in self.data_cache:
            npz_path = os.path.join(self.datasets_dir, f"{gem_id}_samples.npz")
            self.data_cache[gem_id] = np.load(npz_path)
        return self.data_cache[gem_id]

    def __getitem__(self, idx):
        gem_id, sample_idx = self.samples[idx]
        graph = self._load_graph(gem_id)
        data = self._load_data(gem_id)
        ko_mask = torch.tensor(data["ko_masks"][sample_idx], dtype=torch.float)
        target_idx = int(data["target_rxn_idx"][sample_idx])
        fluxes = torch.tensor(data["fluxes"][sample_idx], dtype=torch.float)
        scales = (
            torch.tensor(data["scales"], dtype=torch.float)
            if "scales" in data
            else torch.ones_like(fluxes)
        )
        static_feats = graph["reaction"].x
        nr = static_feats.size(0)
        s_indices = torch.stack([graph.s_row, graph.s_col])
        s_values = graph.s_val
        num_mets = graph["metabolite"].num_nodes
        bounds = graph["reaction"].bounds
        return {
            "static_feats": static_feats,
            "ko_mask": ko_mask,
            "target_idx": target_idx,
            "y": fluxes,
            "scales": scales,
            "s_indices": s_indices,
            "s_values": s_values,
            "bounds": bounds,
            "num_mets": num_mets,
            "num_rxns": nr,
            "species_idx": self.gem_to_idx[gem_id],
            "gem_id": gem_id,
        }


def collate_graph_batch_v2(batch_list):
    """Simple collate - return as list for batch_size=1 processing."""
    return batch_list
