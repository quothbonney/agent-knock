"""
Train RL agent v7 - S2V-DQN style Graph Policy.

Key improvements over v6:
1. True Graph RL Policy: Each candidate scored using its specific GNN embedding.
2. S2V-style Architecture: Actor uses per-candidate features, not pooled.
3. Uses updated Environment with candidate_gnn_emb.
"""

import argparse
import torch
import os
import numpy as np
import wandb
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
import gymnasium as gym
from gymnasium import spaces
import torch.nn as nn
import torch.nn.functional as F
import json
from typing import Dict, Optional, Tuple
from models.architectures.world_model import GraphWorldModelV2
from envs.metabolic_env import GraphWorldEnvV5, compute_per_gem_baselines


class S2VActionHead(nn.Module):
    """
    Scoring head for S2V policy.
    Inputs: Flattened features containing [global_feats, candidate_feats_1, ..., candidate_feats_K]
    Output: [B, top_k] logits
    """

    def __init__(self, input_dim, top_k, cand_feat_dim, global_feat_dim, hidden_dim=64):
        super().__init__()
        self.top_k = top_k
        self.cand_feat_dim = cand_feat_dim
        self.global_feat_dim = global_feat_dim
        self.scorer = nn.Sequential(
            nn.Linear(cand_feat_dim + global_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        B = x.shape[0]
        global_feats = x[:, : self.global_feat_dim]
        cand_flat = x[:, self.global_feat_dim :]
        cand_feats = cand_flat.view(B, self.top_k, self.cand_feat_dim)
        global_expanded = global_feats.unsqueeze(1).expand(-1, self.top_k, -1)
        combined = torch.cat([cand_feats, global_expanded], dim=-1)
        logits = self.scorer(combined).squeeze(-1)
        return logits


class S2VValueHead(nn.Module):
    """
    Value head for S2V policy.
    Uses global features + pooled candidate features.
    """

    def __init__(self, input_dim, top_k, cand_feat_dim, global_feat_dim, hidden_dim=64):
        super().__init__()
        self.top_k = top_k
        self.cand_feat_dim = cand_feat_dim
        self.global_feat_dim = global_feat_dim
        self.pool_attn = nn.Sequential(
            nn.Linear(cand_feat_dim, 32), nn.Tanh(), nn.Linear(32, 1)
        )
        self.value_net = nn.Sequential(
            nn.Linear(global_feat_dim + cand_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        B = x.shape[0]
        global_feats = x[:, : self.global_feat_dim]
        cand_flat = x[:, self.global_feat_dim :]
        cand_feats = cand_flat.view(B, self.top_k, self.cand_feat_dim)
        attn = self.pool_attn(cand_feats)
        weights = torch.softmax(attn, dim=1)
        pooled_cand = (cand_feats * weights).sum(dim=1)
        combined = torch.cat([global_feats, pooled_cand], dim=-1)
        return self.value_net(combined)


class GraphActorCriticPolicyV7(MaskableActorCriticPolicy):
    """
    Custom Policy that implements S2V-style scoring.
    Overrides extract_features to flatten obs into a structure S2V heads can use.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space,
        lr_schedule: Schedule,
        gem_emb_dim=16,
        num_species=100,
        **kwargs,
    ):
        self.gem_emb_dim = gem_emb_dim
        self.num_species = num_species
        self.top_k = observation_space["candidate_ko_mask"].shape[0]
        self.gnn_dim = 128
        self.local_dim = 3
        self.cand_feat_dim = self.gnn_dim + self.local_dim
        self.context_dim = 16
        self.global_feat_dim = self.context_dim + self.gem_emb_dim
        self.total_dim = self.global_feat_dim + self.top_k * self.cand_feat_dim
        kwargs["features_extractor_class"] = BaseFeaturesExtractor
        kwargs["features_extractor_kwargs"] = {"features_dim": self.total_dim}
        kwargs["net_arch"] = []
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

        def dummy_forward(obs):
            return torch.zeros(1, self.total_dim, device=self.device)

        self.features_extractor.forward = dummy_forward
        self.gem_embedding = nn.Embedding(num_species, gem_emb_dim)
        self.context_encoder = nn.Linear(1, self.context_dim)
        self.action_net = S2VActionHead(
            self.total_dim, self.top_k, self.cand_feat_dim, self.global_feat_dim
        )
        self.value_net = S2VValueHead(
            self.total_dim, self.top_k, self.cand_feat_dim, self.global_feat_dim
        )

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        action_masks: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass in all the networks, including the critic.
        """
        features = self.extract_features(obs)
        latent_pi, latent_vf = (features, features)
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return (actions, values, log_prob)

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        """
        Retrieve action distribution given the latent codes.
        """
        action_logits = self.action_net(latent_pi)
        return self.action_dist.proba_distribution(action_logits=action_logits)

    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Get the estimated values according to the current policy given the observations.
        """
        features = self.extract_features(obs)
        return self.value_net(features)

    def extract_features(
        self, obs: Dict[str, torch.Tensor], features_extractor=None
    ) -> torch.Tensor:
        """
        Flatten everything into one giant vector.
        Structure: [GEM_EMB(16) | CONTEXT(16) | CAND_1(131) | ... | CAND_K(131)]
        """
        B = obs["candidate_ko_mask"].shape[0]
        device = obs["candidate_ko_mask"].device
        gem_one_hot = obs["gem_embedding"]
        gem_idx = gem_one_hot.argmax(dim=-1)
        gem_emb = self.gem_embedding(gem_idx)
        ctx = self.context_encoder(obs["num_kos_remaining"])
        global_feats = torch.cat([gem_emb, ctx], dim=-1)
        ko = obs["candidate_ko_mask"]
        flux = obs["candidate_wt_flux"]
        tgt = obs["target_in_candidates"]
        local = torch.stack([ko, flux, tgt], dim=-1)
        gnn = obs["candidate_gnn_emb"]
        cand_feats = torch.cat([gnn, local], dim=-1)
        cand_flat = cand_feats.view(B, -1)
        features = torch.cat([global_feats, cand_flat], dim=-1)
        return features


class PerGemEvalCallback(BaseCallback):
    """
    Enhanced callback with per-GEM evaluation and best checkpoint tracking.
    """

    def __init__(
        self,
        eval_env,
        gem_list,
        eval_freq=10000,
        n_eval_per_gem=30,
        save_path="models",
        verbose=0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.gem_list = gem_list
        self.eval_freq = eval_freq
        self.n_eval_per_gem = n_eval_per_gem
        self.save_path = save_path
        self.episode_rewards = []
        self.episode_lengths = []
        self.last_eval_step = 0
        self.best_mean_delta_flux = -float("inf")
        self.best_checkpoint_step = 0
        self.eval_history = []

    def _on_step(self) -> bool:
        if len(self.model.ep_info_buffer) > 0:
            for ep_info in list(self.model.ep_info_buffer)[-10:]:
                self.episode_rewards.append(ep_info["r"])
                self.episode_lengths.append(ep_info["l"])
        if self.n_calls - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.n_calls
            self._run_per_gem_eval()
        if self.n_calls % 1000 == 0 and len(self.episode_rewards) > 0:
            wandb.log(
                {
                    "train/episode_reward_mean": np.mean(self.episode_rewards[-100:]),
                    "train/episode_reward_std": np.std(self.episode_rewards[-100:]),
                    "train/episode_length_mean": np.mean(self.episode_lengths[-100:]),
                    "train/step": self.n_calls,
                }
            )
        return True

    def _run_per_gem_eval(self):
        """Run evaluation on each GEM separately."""
        per_gem_results = {}
        all_delta_fluxes = []
        all_actions = []
        for gem_id in self.gem_list:
            gem_results = self._eval_single_gem(gem_id)
            per_gem_results[gem_id] = gem_results
            all_delta_fluxes.extend(gem_results["delta_fluxes"])
            all_actions.extend(gem_results["all_actions"])
        mean_delta_flux = np.mean(all_delta_fluxes) if all_delta_fluxes else 0
        unique_actions = len(set(all_actions))
        log_dict = {
            "eval/mean_delta_flux": mean_delta_flux,
            "eval/unique_actions": unique_actions,
            "eval/step": self.n_calls,
        }
        for gem_id, results in per_gem_results.items():
            prefix = f"eval/{gem_id}"
            log_dict[f"{prefix}/delta_flux_mean"] = results["delta_flux_mean"]
            log_dict[f"{prefix}/delta_flux_std"] = results["delta_flux_std"]
            log_dict[f"{prefix}/pct_positive"] = results["pct_positive"]
            log_dict[f"{prefix}/unique_actions"] = results["unique_actions"]
        wandb.log(log_dict)
        if mean_delta_flux > self.best_mean_delta_flux:
            self.best_mean_delta_flux = mean_delta_flux
            self.best_checkpoint_step = self.n_calls
            save_name = os.path.join(self.save_path, "graph_ppo_v7_best")
            self.model.save(save_name)
            print(
                f"\n  >> New best! mean_delta_flux={mean_delta_flux:.6f} at step {self.n_calls}"
            )
            for gem_id, results in per_gem_results.items():
                print(
                    f"     {gem_id}: {results['delta_flux_mean']:.6f} ({results['pct_positive']:.0f}% pos)"
                )
        self.eval_history.append(
            {
                "step": self.n_calls,
                "mean_delta_flux": mean_delta_flux,
                **{
                    f"{g}_delta": r["delta_flux_mean"]
                    for (g, r) in per_gem_results.items()
                },
            }
        )

    def _eval_single_gem(self, target_gem):
        """Evaluate on a single GEM."""
        delta_fluxes = []
        all_actions = []
        original_gems = self.eval_env.valid_gems
        self.eval_env.valid_gems = [target_gem]
        for _ in range(self.n_eval_per_gem):
            obs, info = self.eval_env.reset()
            done = False
            ep_actions = []
            while not done:
                action_mask = self.eval_env.action_masks()
                action, _ = self.model.predict(
                    obs, deterministic=True, action_masks=action_mask
                )
                ep_actions.append(int(action))
                obs, reward, done, _, info = self.eval_env.step(action)
            if info.get("delta_flux") is not None:
                delta_fluxes.append(info["delta_flux"])
            all_actions.extend(ep_actions)
        self.eval_env.valid_gems = original_gems
        return {
            "delta_fluxes": delta_fluxes,
            "delta_flux_mean": np.mean(delta_fluxes) if delta_fluxes else 0,
            "delta_flux_std": np.std(delta_fluxes) if delta_fluxes else 0,
            "pct_positive": (
                100 * np.mean([x > 0 for x in delta_fluxes]) if delta_fluxes else 0
            ),
            "unique_actions": len(set(all_actions)),
            "all_actions": all_actions,
        }


def mask_fn(env: gym.Env) -> np.ndarray:
    return env.action_masks()


def train(args):
    if args.wandb_key:
        wandb.login(key=args.wandb_key)
    gem_list = args.gem_list.split(",")
    run_name = f"v7_s2v_{'_'.join([g[:4] for g in gem_list])}"
    wandb.init(project="graph-rl-v4", name=run_name, config=vars(args))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading World Model: {args.world_model}")
    ckpt = torch.load(args.world_model, map_location=device, weights_only=False)
    model_keys = list(ckpt["model"].keys())
    is_v3 = any(("reaction_in.0." in k for k in model_keys))
    if not is_v3:
        raise ValueError(
            "S2V-DQN Policy requires GraphWorldModelV3 (for get_reaction_embeddings)"
        )
    from models.architectures.world_model_v3 import GraphWorldModelV3

    world_model = GraphWorldModelV3(
        reaction_feat_dim=3,
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        num_species=ckpt["num_species"],
        species_emb_dim=ckpt["species_emb_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    print("  Using v3 world model")
    world_model.load_state_dict(ckpt["model"])
    world_model.eval()
    for p in world_model.parameters():
        p.requires_grad = False
    print(f"  val_corr={ckpt['val_correlation']:.3f}")
    wandb.config.update({"world_model_path": args.world_model})
    print(f"\nCreating environment with GEMs: {gem_list}")
    base_env = GraphWorldEnvV5(
        world_model,
        split="train",
        device=device,
        max_kos=args.max_kos,
        gem_list=gem_list,
        top_k_candidates=args.top_k,
        reward_baselines=None,
    )
    print("Computing per-GEM random baselines...")
    reward_baselines = compute_per_gem_baselines(
        base_env, n_episodes_per_gem=args.baseline_episodes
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
    print(f"\n=== Training Config (v7 S2V) ===")
    print(f"  GEMs: {gem_list}")
    print(f"  Action space: {args.top_k} candidates")
    print(f"  Max KOs: {args.max_kos}")
    print(f"  Reward scale: {args.reward_scale}")
    print(f"  ent_coef: {args.ent_coef}")
    print(f"  Total steps: {args.steps}")
    print(f"============================\n")
    callback = PerGemEvalCallback(
        eval_env=eval_env,
        gem_list=gem_list,
        eval_freq=args.eval_freq,
        n_eval_per_gem=args.n_eval_per_gem,
        save_path=args.models_dir,
    )
    print("Starting RL Training (v7 S2V)...")
    model.learn(total_timesteps=args.steps, callback=callback)
    final_name = f"graph_ppo_v7_{'_'.join([g[:4] for g in gem_list])}_final"
    model.save(os.path.join(args.models_dir, final_name))
    with open(os.path.join(args.models_dir, "v7_eval_history.json"), "w") as f:
        json.dump(callback.eval_history, f, indent=2)
    print(f"\nTraining complete.")
    print(
        f"Best checkpoint at step {callback.best_checkpoint_step} with mean_delta_flux={callback.best_mean_delta_flux:.6f}"
    )
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument(
        "--world_model",
        type=str,
        default="models/graph_world_model_v3_best.pth",
        help="Path to frozen world model checkpoint (Must be v3)",
    )
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--n_steps", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--ent_coef",
        type=float,
        default=0.03,
        help="Entropy coefficient - higher = more exploration",
    )
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument(
        "--gem_list",
        type=str,
        default="Dictyoglomus_thermophilum_17,Methylophilus_methylotrophus_18,Pelobacter_carbinolicus_19",
    )
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--max_kos", type=int, default=5)
    parser.add_argument(
        "--reward_scale",
        type=float,
        default=10.0,
        help="Scale rewards after per-GEM normalization",
    )
    parser.add_argument("--baseline_episodes", type=int, default=50)
    parser.add_argument(
        "--gem_emb_dim", type=int, default=16, help="Learned GEM embedding dimension"
    )
    parser.add_argument(
        "--eval_freq", type=int, default=10000, help="Per-GEM eval every N steps"
    )
    parser.add_argument(
        "--n_eval_per_gem", type=int, default=30, help="Episodes per GEM during eval"
    )
    parser.add_argument("--wandb_key", type=str, default=None)
    args = parser.parse_args()
    train(args)
