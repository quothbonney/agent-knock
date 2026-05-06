"""
Train RL agent using exact FBA for rewards (No World Model proxy).

This is slower but provides "ground truth" optimization.
Uses the same S2V-DQN architecture (v7) but replaces the WM flux prediction
with real COBRApy FBA calls.
"""

import argparse
import torch
import os
import numpy as np
import wandb
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym
import json
from scripts.train.train_rl_v7 import GraphActorCriticPolicyV7, PerGemEvalCallback
from envs.metabolic_env import GraphWorldEnvV5, compute_per_gem_baselines


def mask_fn(env: gym.Env) -> np.ndarray:
    return env.action_masks()


def train(args):
    if args.wandb_key:
        wandb.login(key=args.wandb_key)
    gem_list = args.gem_list.split(",")
    run_name = f"fba_s2v_{'_'.join([g[:4] for g in gem_list])}"
    wandb.init(project="graph-rl-fba", name=run_name, config=vars(args))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading World Model (for embeddings only): {args.world_model}")
    ckpt = torch.load(args.world_model, map_location=device, weights_only=False)
    model_keys = list(ckpt["model"].keys())
    is_v3 = any(("reaction_in.0." in k for k in model_keys))
    if not is_v3:
        raise ValueError("S2V Policy requires GraphWorldModelV3 for embeddings")
    from models.architectures.world_model_v3 import GraphWorldModelV3

    world_model = GraphWorldModelV3(
        reaction_feat_dim=3,
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        num_species=ckpt["num_species"],
        species_emb_dim=ckpt["species_emb_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    world_model.load_state_dict(ckpt["model"])
    world_model.eval()
    for p in world_model.parameters():
        p.requires_grad = False
    print("  World model loaded (frozen).")
    print(f"\nCreating FBA environment with GEMs: {gem_list}")
    print("  (This may take a moment to load COBRA models...)")
    base_env = GraphWorldEnvV5(
        world_model,
        split="train",
        device=device,
        max_kos=args.max_kos,
        gem_list=gem_list,
        top_k_candidates=args.top_k,
        reward_baselines=None,
        use_fba=True,
    )
    print("Computing per-GEM random baselines (FBA mode - slow)...")
    baseline_episodes = min(args.baseline_episodes, 20)
    reward_baselines = compute_per_gem_baselines(
        base_env, n_episodes_per_gem=baseline_episodes
    )
    for gem_id, (mu, sigma) in reward_baselines.items():
        print(f"  {gem_id}: mu={mu:.6f}, sigma={sigma:.6f}")
        wandb.log({f"baseline/{gem_id}_mu": mu, f"baseline/{gem_id}_sigma": sigma})
    scaled_baselines = {
        gem_id: (mu, sigma / args.reward_scale)
        for (gem_id, (mu, sigma)) in reward_baselines.items()
    }

    def make_env():
        env = GraphWorldEnvV5(
            world_model,
            split="train",
            device=device,
            max_kos=args.max_kos,
            gem_list=gem_list,
            top_k_candidates=args.top_k,
            reward_baselines=scaled_baselines,
            use_fba=True,
        )
        env = ActionMasker(env, mask_fn)
        return env

    env = DummyVecEnv([make_env])
    eval_env = GraphWorldEnvV5(
        world_model,
        split="train",
        device=device,
        max_kos=args.max_kos,
        gem_list=gem_list,
        top_k_candidates=args.top_k,
        reward_baselines=None,
        use_fba=True,
    )
    policy_kwargs = {
        "num_species": base_env.num_species,
        "gem_emb_dim": args.gem_emb_dim,
    }
    model = MaskablePPO(
        GraphActorCriticPolicyV7,
        env,
        verbose=1,
        policy_kwargs=policy_kwargs,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        device=device,
    )
    print(f"\n=== Training Config (FBA S2V) ===")
    print(f"  GEMs: {gem_list}")
    print(f"  Mode: Exact FBA (No Proxy)")
    print(f"  Steps: {args.steps}")
    print(f"============================\n")
    callback = PerGemEvalCallback(
        eval_env=eval_env,
        gem_list=gem_list,
        eval_freq=args.eval_freq,
        n_eval_per_gem=args.n_eval_per_gem,
        save_path=args.models_dir,
    )
    model.learn(total_timesteps=args.steps, callback=callback)
    final_name = f"fba_s2v_{'_'.join([g[:4] for g in gem_list])}_final"
    model.save(os.path.join(args.models_dir, final_name))
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument(
        "--world_model",
        type=str,
        default="models/graph_world_model_v3_best.pth",
        help="Path to v3 world model (needed for GNN embeddings)",
    )
    parser.add_argument(
        "--steps", type=int, default=100000, help="FBA is slow, maybe use fewer steps"
    )
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--n_steps", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--ent_coef", type=float, default=0.03)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument(
        "--gem_list",
        type=str,
        default="Dictyoglomus_thermophilum_17,Methylophilus_methylotrophus_18,Pelobacter_carbinolicus_19",
    )
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--max_kos", type=int, default=5)
    parser.add_argument("--reward_scale", type=float, default=10.0)
    parser.add_argument("--baseline_episodes", type=int, default=20)
    parser.add_argument("--gem_emb_dim", type=int, default=16)
    parser.add_argument("--eval_freq", type=int, default=5000)
    parser.add_argument("--n_eval_per_gem", type=int, default=10)
    parser.add_argument("--wandb_key", type=str, default=None)
    args = parser.parse_args()
    train(args)
