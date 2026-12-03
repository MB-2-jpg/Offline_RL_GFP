#!/usr/bin/env bash
cd "/home/bagga/Desktop/MVA courses/robotics/Offline_RL_GFP"
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
for S in ${SEEDS:-0 1}; do
  for K in 1 2; do
    .venv/bin/python src/scripts/baseline_k.py ks=$K seeds=$S steps=150000 eval_interval=150000 save_dir=output/baseline_k_fast > output/baseline_k_fast/K${K}_s${S}.log 2>&1 &
  done
  wait
done
