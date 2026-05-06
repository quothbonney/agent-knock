#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"
export PYTHONNOUSERSITE=1
PYTHON="${PYTHON:-python}"

case "$1" in
  train-world-model)
    $PYTHON scripts/train/train_world_model.py \
      --epochs 60 \
      --phase1_epochs 60 \
      --hidden_dim 128 \
      --num_layers 4 \
      --lr 1e-3 \
      --lambda_mass 0 \
      --lambda_bounds 0 \
      "${@:2}"
    ;;

  train-world-model-active)
    $PYTHON scripts/train/train_world_model.py \
      --epochs 300 \
      --phase1_epochs 100 \
      --hidden_dim 128 \
      --num_layers 4 \
      --lr 1e-3 \
      --lambda_mass 1e-6 \
      --lambda_bounds 1e-6 \
      --active_learning \
      --active_workers 32 \
      --active_freq 500 \
      --active_batch_size 64 \
      "${@:2}"
    ;;
    
  gen-active-fba)
    (cd "$SCRIPT_DIR/.." && $PYTHON -m metabolic_rl.scripts.gen_active_fba \
      --n_workers 32 \
      --batch_size 64 \
      --n_batches 100 \
      "${@:2}")
    ;;
    
  train-rl-v7)
    $PYTHON scripts/train/train_rl_v7.py \
      --world_model models/graph_world_model_v3_best.pth \
      --gem_list Dictyoglomus_thermophilum_17,Methylophilus_methylotrophus_18,Pelobacter_carbinolicus_19 \
      --steps 300000 \
      --ent_coef 0.03 \
      "${@:2}"
    ;;
    
  train-rl-fba)
    $PYTHON scripts/train/train_rl_fba.py \
      --world_model models/graph_world_model_v3_best.pth \
      --gem_list Dictyoglomus_thermophilum_17,Methylophilus_methylotrophus_18,Pelobacter_carbinolicus_19 \
      --steps 1000000 \
      --n_steps 1024 \
      "${@:2}"
    ;;
    
  eval)
    $PYTHON scripts/eval/validate_world_vs_fba.py "${@:2}"
    ;;
    
  viz)
    $PYTHON viz/visualize_agent.py "${@:2}"
    ;;
    
  *)
    echo "Usage: $0 {train-world-model|train-world-model-active|gen-active-fba|train-rl-v7|train-rl-fba|eval|viz}"
    echo ""
    echo "Commands:"
    echo "  train-world-model         Train the graph world model (basic)"
    echo "  train-world-model-active  Train with active learning (production)"
    echo "  gen-active-fba            Generate FBA samples for active learning"
    echo "  train-rl-v7               Train RL agent (v7 S2V-DQN style)"
    echo "  train-rl-fba              Train RL agent using exact FBA (slow but accurate)"
    echo "  eval                      Evaluate PPO vs baselines"
    echo "  viz                       Generate visualization"
    exit 1
    ;;
esac
