"""Active learning dataset that generates FBA data on-the-fly."""

import torch
import numpy as np
from torch.utils.data import Dataset
import cobra
import pandas as pd
import os
import multiprocessing as mp
import uuid

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBL_GEMS_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "embl_gems"))


class ActiveLearningDataset(Dataset):

    def __init__(
        self,
        base_dataset,
        gems_split_csv=os.path.join(PROJECT_ROOT, "gems_split.csv"),
        n_workers=4,
        cache_dir=os.path.join(PROJECT_ROOT, "data/active_cache"),
    ):
        self.base_dataset = base_dataset
        self.n_workers = n_workers
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.gem_paths = {}
        df = pd.read_csv(gems_split_csv)
        for _, row in df.iterrows():
            self.gem_paths[row["gem_id"]] = os.path.join(EMBL_GEMS_ROOT, row["path"])
        self.active_samples = []
        self._load_cache()
        self.pool = None

    def _cache_path(self, sample):
        gem_id = sample["gem_id"]
        uid = uuid.uuid4().hex
        return os.path.join(self.cache_dir, f"{gem_id}__{uid}.npz")

    def _save_sample(self, sample):
        path = self._cache_path(sample)
        np.savez_compressed(
            path,
            gem_id=sample["gem_id"],
            ko_mask=sample["ko_mask"],
            target_idx=sample["target_idx"],
            fluxes=sample["fluxes"],
        )

    def _load_cache(self):
        for name in os.listdir(self.cache_dir):
            if not name.endswith(".npz"):
                continue
            path = os.path.join(self.cache_dir, name)
            data = np.load(path, allow_pickle=False)
            gem_id = str(data["gem_id"])
            ko_mask = data["ko_mask"].astype(np.float32)
            fluxes = data["fluxes"].astype(np.float32)
            target_idx = int(data["target_idx"])
            self.active_samples.append(
                {
                    "gem_id": gem_id,
                    "ko_mask": ko_mask,
                    "target_idx": target_idx,
                    "fluxes": fluxes,
                }
            )

    @property
    def num_species(self):
        return self.base_dataset.num_species

    def start_workers(self):
        if self.pool is None:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(
                self.n_workers, initializer=init_worker, initargs=(self.gem_paths,)
            )

    def generate_batch(self, requests):
        self.start_workers()
        worker_args = []
        for gem_id, ko_idx, target_idx in requests:
            graph = self.base_dataset._load_graph(gem_id)
            if not hasattr(graph, "reaction_ids"):
                continue
            rxn_ids = graph.reaction_ids
            ko_ids = [rxn_ids[i] for i in ko_idx]
            worker_args.append((gem_id, ko_ids, target_idx))
        results = self.pool.map(run_fba_worker, worker_args)
        new_count = 0
        for i, res in enumerate(results):
            graph = self.base_dataset._load_graph(res["gem_id"])
            rxn_ids = graph.reaction_ids
            nr = len(rxn_ids)
            fluxes = np.zeros(nr, dtype=np.float32)
            for j, rid in enumerate(rxn_ids):
                fluxes[j] = res["flux_dict"][rid]
            ko_mask = np.ones(nr, dtype=np.float32)
            ko_mask[requests[i][1]] = 0.0
            sample = {
                "gem_id": res["gem_id"],
                "ko_mask": ko_mask,
                "target_idx": requests[i][2],
                "fluxes": fluxes,
            }
            self.active_samples.append(sample)
            self._save_sample(sample)
            new_count += 1
        print(f"Active Learning: Generated {new_count}/{len(requests)} valid samples.")

    def __len__(self):
        return len(self.base_dataset) + len(self.active_samples)

    def __getitem__(self, idx):
        if idx < len(self.base_dataset):
            return self.base_dataset[idx]
        sample = self.active_samples[idx - len(self.base_dataset)]
        graph = self.base_dataset._load_graph(sample["gem_id"])
        nr = graph["reaction"].num_nodes
        return {
            "static_feats": graph["reaction"].x,
            "ko_mask": torch.tensor(sample["ko_mask"], dtype=torch.float),
            "target_idx": sample["target_idx"],
            "y": torch.tensor(sample["fluxes"], dtype=torch.float),
            "scales": torch.ones(nr, dtype=torch.float),
            "s_indices": torch.stack([graph.s_row, graph.s_col]),
            "s_values": graph.s_val,
            "bounds": graph["reaction"].bounds,
            "num_mets": graph["metabolite"].num_nodes,
            "num_rxns": nr,
            "species_idx": self.base_dataset.gem_to_idx[sample["gem_id"]],
            "gem_id": sample["gem_id"],
        }


_cobra_models = {}


def init_worker(gem_paths):
    global _cobra_models, _gem_paths
    cobra.Configuration().solver = "gurobi"
    _cobra_models = {}
    _gem_paths = gem_paths


def run_fba_worker(args):
    gem_id, ko_ids, target_idx = args
    global _cobra_models, _gem_paths
    if gem_id not in _cobra_models:
        model = cobra.io.read_sbml_model(_gem_paths[gem_id])
        model.solver = "gurobi"
        _cobra_models[gem_id] = model
    with _cobra_models[gem_id]:
        for rxn_id in ko_ids:
            if rxn_id in _cobra_models[gem_id].reactions:
                _cobra_models[gem_id].reactions.get_by_id(rxn_id).knock_out()
        solution = _cobra_models[gem_id].optimize()
        if solution.status != "optimal":
            raise RuntimeError(f"FBA failed for {gem_id}: status={solution.status}")
        return {
            "gem_id": gem_id,
            "ko_ids": ko_ids,
            "target_idx": target_idx,
            "flux_dict": solution.fluxes.to_dict(),
            "status": solution.status,
        }
