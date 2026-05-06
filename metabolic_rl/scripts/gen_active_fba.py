import argparse
import numpy as np
import os
from metabolic_rl.data.graph_dataset import GraphFluxDatasetV2
from metabolic_rl.data.active_dataset import ActiveLearningDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gems_split_csv", default=os.path.join(PROJECT_ROOT, "gems_split.csv")
    )
    parser.add_argument(
        "--datasets_dir", default=os.path.join(PROJECT_ROOT, "data/flux_datasets")
    )
    parser.add_argument(
        "--graphs_dir", default=os.path.join(PROJECT_ROOT, "data/graphs")
    )
    parser.add_argument(
        "--cache_dir", default=os.path.join(PROJECT_ROOT, "data/active_cache")
    )
    parser.add_argument("--n_workers", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_batches", type=int, default=100)
    args = parser.parse_args()
    train_ds = GraphFluxDatasetV2(
        split="train_in",
        datasets_dir=args.datasets_dir,
        graphs_dir=args.graphs_dir,
        gems_split_csv=args.gems_split_csv,
    )
    active_ds = ActiveLearningDataset(
        train_ds,
        gems_split_csv=args.gems_split_csv,
        n_workers=args.n_workers,
        cache_dir=args.cache_dir,
    )
    print(f"Starting with {len(active_ds.active_samples)} cached active samples.")
    for b in range(args.n_batches):
        requests = []
        for _ in range(args.batch_size):
            gem_id = train_ds.all_gem_ids[np.random.randint(len(train_ds.all_gem_ids))]
            graph = train_ds._load_graph(gem_id)
            nr = graph["reaction"].num_nodes
            n_kos = np.random.randint(1, 6)
            ko_indices = np.random.choice(nr, n_kos, replace=False).tolist()
            target_idx = int(np.random.randint(nr))
            requests.append((gem_id, ko_indices, target_idx))
        print(f"Batch {b + 1}/{args.n_batches}: requesting {len(requests)} FBAs")
        active_ds.generate_batch(requests)
        print(f"Total cached active samples: {len(active_ds.active_samples)}")


if __name__ == "__main__":
    main()
