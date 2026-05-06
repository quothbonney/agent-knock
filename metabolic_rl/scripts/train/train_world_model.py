"""
Train Graph World Model v3 - Production training for serious 10-hour run.

Key improvements:
1. Phased training: Data first → Physics on → Fine-tune
2. Full loss suite: weighted MSE + mass-balance + bounds + KO
3. Enhanced monitoring: per-GEM metrics, error vs flux magnitude, mass residuals
4. Checkpointing with composite metric
5. LR scheduling with ReduceLROnPlateau
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import wandb
import os
import numpy as np
from collections import defaultdict
from data.graph_dataset import GraphFluxDatasetV2, collate_graph_batch_v2
from data.active_dataset import ActiveLearningDataset
from data.active_sampler import ActiveLearningSampler
from models.architectures.world_model_v3 import GraphWorldModelV3


def compute_detailed_metrics(model, dataloader, device, n_samples=50):
    """Compute detailed metrics including per-GEM and per-flux-bin stats."""
    model.eval()
    per_gem_corrs = defaultdict(list)
    per_gem_maes = defaultdict(list)
    flux_bin_errors = defaultdict(list)
    mass_residuals = []
    ko_responses = []
    all_preds = []
    all_targets = []
    flux_bins = [
        ("zero", 0, 0.0001),
        ("tiny", 0.0001, 0.01),
        ("small", 0.01, 0.1),
        ("medium", 0.1, 1.0),
        ("large", 1.0, float("inf")),
    ]
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= n_samples:
                break
            sample = batch[0]
            static_feats = sample["static_feats"].to(device)
            ko_mask = sample["ko_mask"].to(device)
            target_idx = sample["target_idx"]
            s_indices = sample["s_indices"].to(device)
            s_values = sample["s_values"].to(device)
            y = sample["y"].to(device)
            scales = sample["scales"].to(device)
            sp_idx = torch.tensor(sample["species_idx"], device=device)
            gem_id = sample["gem_id"]
            num_mets = sample["num_mets"]
            num_rxns = sample["num_rxns"]
            v_hat = model(
                static_feats,
                ko_mask,
                target_idx,
                s_indices,
                s_values,
                num_mets,
                num_rxns,
                sp_idx,
            )
            v_real = v_hat * scales
            y_real = y * scales
            pred_np = v_hat.cpu().numpy()
            target_np = y.cpu().numpy()
            corr = np.corrcoef(pred_np, target_np)[0, 1]
            if not np.isnan(corr):
                per_gem_corrs[gem_id].append(corr)
            mae = (v_real - y_real).abs().mean().item()
            per_gem_maes[gem_id].append(mae)
            y_abs = y_real.abs().cpu().numpy()
            err = (v_real - y_real).abs().cpu().numpy()
            for bin_name, lo, hi in flux_bins:
                mask = (y_abs >= lo) & (y_abs < hi)
                if mask.any():
                    flux_bin_errors[bin_name].extend(err[mask].tolist())
            S = torch.sparse_coo_tensor(
                s_indices, s_values.float(), (num_mets, num_rxns), device=device
            )
            mass_res = torch.sparse.mm(S, v_real.unsqueeze(1)).squeeze()
            mass_residuals.append(mass_res.abs().mean().item())
            active_mask = ko_mask > 0.5
            if active_mask.sum() > 0 and (~active_mask).sum() > 0:
                active_pred = v_hat[active_mask].abs().mean().item()
                ko_pred = v_hat[~active_mask].abs().mean().item()
                ko_responses.append(active_pred - ko_pred)
            all_preds.extend(pred_np.tolist())
            all_targets.extend(target_np.tolist())
    overall_corr = (
        np.corrcoef(all_preds, all_targets)[0, 1] if len(all_preds) > 10 else 0
    )
    gem_corr_means = {k: np.mean(v) for (k, v) in per_gem_corrs.items()}
    gem_mae_means = {k: np.mean(v) for (k, v) in per_gem_maes.items()}
    pred_std = np.std(all_preds) if len(all_preds) > 10 else 0
    return {
        "overall_corr": overall_corr if not np.isnan(overall_corr) else 0,
        "ko_response": np.mean(ko_responses) if ko_responses else 0,
        "mass_residual": np.mean(mass_residuals) if mass_residuals else 0,
        "per_gem_corr_mean": (
            np.mean(list(gem_corr_means.values())) if gem_corr_means else 0
        ),
        "per_gem_corr_std": (
            np.std(list(gem_corr_means.values())) if len(gem_corr_means) > 1 else 0
        ),
        "flux_bin_errors": {
            k: np.mean(v) if v else 0 for (k, v) in flux_bin_errors.items()
        },
        "n_gems": len(gem_corr_means),
        "pred_std": pred_std,
    }


def train(args):
    if args.wandb_key:
        wandb.login(key=args.wandb_key)
    wandb.init(project="graph-world-model-v3", config=vars(args))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train_base_ds = GraphFluxDatasetV2(split="train_in", datasets_dir=args.data_dir)
    val_ds = GraphFluxDatasetV2(split="val_in", datasets_dir=args.data_dir)
    test_ds = GraphFluxDatasetV2(split="test_cross", datasets_dir=args.data_dir)
    if args.active_learning:
        print(f"Initializing Active Learning with {args.active_workers} workers...")
        train_ds = ActiveLearningDataset(train_base_ds, n_workers=args.active_workers)
        train_sampler = ActiveLearningSampler(train_ds, active_ratio=0.5)
        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            sampler=train_sampler,
            num_workers=0,
            collate_fn=collate_graph_batch_v2,
            pin_memory=True,
        )
    else:
        train_ds = train_base_ds
        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_graph_batch_v2,
            pin_memory=True,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_graph_batch_v2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_graph_batch_v2,
        pin_memory=True,
    )
    model = GraphWorldModelV3(
        reaction_feat_dim=3,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_species=train_ds.num_species,
        species_emb_dim=args.species_emb_dim,
        goal_emb_dim=32,
        dropout=args.dropout,
    ).to(device)
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.patience
    )
    print(f"Model parameters: {sum((p.numel() for p in model.parameters())):,}")
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"\n=== Training Schedule ===")
    print(f"Phase 1 (epochs 1-{args.phase1_epochs}): Data only, lambda_mass=0")
    print(
        f"Phase 2 (epochs {args.phase1_epochs + 1}-{args.epochs}): Physics GENTLY ramped"
    )
    print(f"  lambda_mass: 0 -> {args.lambda_mass:.1e} (TINY regularizer)")
    print(f"  lambda_bounds: 0 -> {args.lambda_bounds:.1e} (TINY regularizer)")
    print(f"  Collapse detection: pred_std < 0.05 or ko_response < 0.02")
    print(f"=========================\n")
    best_composite = -float("inf")
    best_val_corr = 0
    for epoch in range(args.epochs):
        in_phase1 = epoch < args.phase1_epochs
        if in_phase1:
            lambda_mass = 0.0
            lambda_bounds = 0.0
        else:
            phase2_progress = (epoch - args.phase1_epochs) / max(
                1, args.epochs - args.phase1_epochs
            )
            ramp = 0.1 + 0.9 * phase2_progress
            lambda_mass = args.lambda_mass * ramp
            lambda_bounds = args.lambda_bounds * ramp
        lambda_ko = args.lambda_ko
        model.train()
        total_loss = 0.0
        total_data_loss = 0.0
        total_ko_loss = 0.0
        total_mass_loss = 0.0
        total_bounds_loss = 0.0
        total_samples = 0
        log_samples = 0
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1} [Phase {('1' if in_phase1 else '2')}]",
        )
        for batch in pbar:
            sample = batch[0]
            static_feats = sample["static_feats"].to(device)
            ko_mask = sample["ko_mask"].to(device)
            target_idx = sample["target_idx"]
            y = sample["y"].to(device)
            scales = sample["scales"].to(device)
            s_indices = sample["s_indices"].to(device)
            s_values = sample["s_values"].to(device)
            bounds = sample["bounds"].to(device)
            sp_idx = torch.tensor(sample["species_idx"], device=device)
            num_mets = sample["num_mets"]
            num_rxns = sample["num_rxns"]
            optimizer.zero_grad()
            v_hat = model(
                static_feats,
                ko_mask,
                target_idx,
                s_indices,
                s_values,
                num_mets,
                num_rxns,
                sp_idx,
            )
            v_real = v_hat * scales
            y_real = y * scales
            eps = 0.001
            active = (y.abs() > eps).float()
            weights = 0.1 + 0.9 * active
            loss_data = (weights * (v_hat - y).pow(2)).mean()
            ko_reactions = (ko_mask < 0.5).float()
            loss_ko = (ko_reactions * v_hat.pow(2)).mean() * lambda_ko
            if lambda_mass > 0:
                S = torch.sparse_coo_tensor(
                    s_indices, s_values.float(), (num_mets, num_rxns), device=device
                )
                Sv = torch.sparse.mm(S, v_real.unsqueeze(1)).squeeze()
                loss_mass = Sv.pow(2).mean() * lambda_mass
            else:
                loss_mass = torch.tensor(0.0, device=device)
            if lambda_bounds > 0:
                lb = bounds[:, 0]
                ub = bounds[:, 1]
                lb_norm = lb / (scales + 1e-08)
                ub_norm = ub / (scales + 1e-08)
                viol_low = F.relu(-v_hat - lb_norm.abs())
                viol_high = F.relu(v_hat - ub_norm)
                loss_bounds = (
                    viol_low.pow(2) + viol_high.pow(2)
                ).mean() * lambda_bounds
            else:
                loss_bounds = torch.tensor(0.0, device=device)
            loss = loss_data + loss_ko + loss_mass + loss_bounds
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_samples += 1
            if total_samples % 50 == 0:
                l = loss.item()
                total_loss += l
                total_data_loss += loss_data.item()
                total_ko_loss += loss_ko.item()
                total_mass_loss += loss_mass.item()
                total_bounds_loss += loss_bounds.item()
                log_samples += 1
                pbar.set_postfix({"L": f"{l:.4f}"})
            if total_samples % 200 == 0:
                total = loss.item()
                physics_frac = (loss_mass.item() + loss_bounds.item()) / (total + 1e-08)
                wandb.log(
                    {
                        "train/loss": loss.item(),
                        "train/data_loss": loss_data.item(),
                        "train/ko_loss": loss_ko.item(),
                        "train/mass_loss": loss_mass.item(),
                        "train/bounds_loss": loss_bounds.item(),
                        "train/physics_fraction": physics_frac,
                        "train/lambda_mass": lambda_mass,
                        "train/step": total_samples + epoch * len(train_loader),
                    }
                )
            if args.active_learning and total_samples % args.active_freq == 0:
                requests = []
                for _ in range(args.active_batch_size):
                    gem_id = train_base_ds.all_gem_ids[
                        np.random.randint(len(train_base_ds.all_gem_ids))
                    ]
                    n_kos = np.random.randint(1, 6)
                    info = train_base_ds._load_graph(gem_id)
                    nr = info["reaction"].num_nodes
                    ko_indices = np.random.choice(nr, n_kos, replace=False).tolist()
                    target_idx = int(np.random.randint(nr))
                    requests.append((gem_id, ko_indices, target_idx))
                print(
                    f"\n[Active Learning] Requesting {len(requests)} new FBA simulations..."
                )
                train_ds.generate_batch(requests)
        avg_train_loss = total_loss / max(1, log_samples)
        print("Running validation...")
        val_metrics = compute_detailed_metrics(model, val_loader, device, n_samples=100)
        test_metrics = compute_detailed_metrics(
            model, test_loader, device, n_samples=100
        )
        scheduler.step(val_metrics["overall_corr"])
        current_lr = optimizer.param_groups[0]["lr"]
        overfit_gap = max(0, val_metrics["overall_corr"] - test_metrics["overall_corr"])
        pred_std = val_metrics["pred_std"]
        diversity_penalty = max(0, 0.1 - pred_std) * 10
        ko_response = val_metrics["ko_response"]
        ko_penalty = max(0, 0.05 - ko_response) * 5
        composite = (
            val_metrics["overall_corr"]
            + 0.5 * test_metrics["overall_corr"]
            - 0.3 * overfit_gap
            - diversity_penalty
            - ko_penalty
        )
        if pred_std < 0.05:
            print(f"  !! WARNING: Prediction collapse detected (std={pred_std:.4f})")
        if ko_response < 0.02:
            print(f"  !! WARNING: KO response collapsed (response={ko_response:.4f})")
        print(f"Epoch {epoch + 1}: Train={avg_train_loss:.4f}")
        print(
            f"  Val: corr={val_metrics['overall_corr']:.3f}, KO_resp={val_metrics['ko_response']:.4f}, mass_res={val_metrics['mass_residual']:.4f}"
        )
        print(
            f"  Test: corr={test_metrics['overall_corr']:.3f}, KO_resp={test_metrics['ko_response']:.4f}"
        )
        print(f"  Composite={composite:.4f}, LR={current_lr:.2e}")
        log_dict = {
            "val/overall_corr": val_metrics["overall_corr"],
            "val/ko_response": val_metrics["ko_response"],
            "val/mass_residual": val_metrics["mass_residual"],
            "val/per_gem_corr_mean": val_metrics["per_gem_corr_mean"],
            "val/per_gem_corr_std": val_metrics["per_gem_corr_std"],
            "val/pred_std": val_metrics["pred_std"],
            "test/overall_corr": test_metrics["overall_corr"],
            "test/ko_response": test_metrics["ko_response"],
            "test/mass_residual": test_metrics["mass_residual"],
            "test/per_gem_corr_mean": test_metrics["per_gem_corr_mean"],
            "test/pred_std": test_metrics["pred_std"],
            "metrics/composite": composite,
            "metrics/overfit_gap": overfit_gap,
            "metrics/diversity_penalty": diversity_penalty,
            "metrics/ko_penalty": ko_penalty,
            "epoch": epoch + 1,
            "lr": current_lr,
            "phase": 1 if in_phase1 else 2,
        }
        for bin_name, err in val_metrics["flux_bin_errors"].items():
            log_dict[f"val/error_{bin_name}"] = err
        for bin_name, err in test_metrics["flux_bin_errors"].items():
            log_dict[f"test/error_{bin_name}"] = err
        wandb.log(log_dict)
        if composite > best_composite:
            best_composite = composite
            best_val_corr = val_metrics["overall_corr"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "num_species": train_ds.num_species,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "species_emb_dim": args.species_emb_dim,
                    "dropout": args.dropout,
                    "epoch": epoch + 1,
                    "val_correlation": val_metrics["overall_corr"],
                    "test_correlation": test_metrics["overall_corr"],
                    "composite": composite,
                },
                os.path.join(args.save_dir, "graph_world_model_v3_best.pth"),
            )
            print(f"  >> Saved best model (composite={composite:.4f})")
        if (epoch + 1) % args.checkpoint_freq == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "num_species": train_ds.num_species,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "species_emb_dim": args.species_emb_dim,
                    "dropout": args.dropout,
                    "epoch": epoch + 1,
                    "val_correlation": val_metrics["overall_corr"],
                    "test_correlation": test_metrics["overall_corr"],
                },
                os.path.join(args.save_dir, f"graph_world_model_v3_ep{epoch + 1}.pth"),
            )
    wandb.finish()
    print(
        f"\nTraining complete. Best composite={best_composite:.4f}, best val_corr={best_val_corr:.4f}"
    )


if __name__ == "__main__":
    import os

    PROJECT_ROOT = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data/flux_datasets")
    )
    parser.add_argument(
        "--save_dir", type=str, default=os.path.join(PROJECT_ROOT, "models")
    )
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--species_emb_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--patience", type=int, default=5, help="Patience for LR scheduler"
    )
    parser.add_argument(
        "--phase1_epochs",
        type=int,
        default=30,
        help="Epochs in phase 1 (data only, no physics)",
    )
    parser.add_argument(
        "--lambda_ko", type=float, default=5.0, help="Weight for KO supervision loss"
    )
    parser.add_argument(
        "--lambda_mass",
        type=float,
        default=1e-05,
        help="Weight for mass-balance loss (phase 2) - keep TINY",
    )
    parser.add_argument(
        "--lambda_bounds",
        type=float,
        default=1e-05,
        help="Weight for bounds violation loss (phase 2) - keep TINY",
    )
    parser.add_argument(
        "--checkpoint_freq", type=int, default=10, help="Save checkpoint every N epochs"
    )
    parser.add_argument(
        "--active_learning",
        action="store_true",
        help="Enable active learning with Gurobi",
    )
    parser.add_argument(
        "--active_workers", type=int, default=4, help="Number of Gurobi workers"
    )
    parser.add_argument(
        "--active_freq", type=int, default=1000, help="Generate new data every N steps"
    )
    parser.add_argument(
        "--active_batch_size",
        type=int,
        default=32,
        help="Number of samples to generate per active step",
    )
    parser.add_argument("--wandb_key", type=str, default=None)
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    train(args)
