# Vendored upstream: the authors' GFP reference implementation

Everything in this directory is the authors' code, copied **verbatim** and left
unedited, so that `git diff` against the source repository is empty.

| | |
|---|---|
| repository | <https://github.com/Simple-Robotics/guided-flow-policy> |
| commit | `1abbd5f0e287caf9bda70e7bc655d0a499ac8401` |
| commit date | 2026-09-28 |
| licence | Apache-2.0 / Inria — see [LICENSE](LICENSE) |
| paper | Tiofack, Le Hellard, Schramm, Perrin-Gilbert, Carpentier, *Guided Flow Policy: Learning from High-Value Actions in Offline Reinforcement Learning*, ICLR 2026, [arXiv:2512.03973](https://arxiv.org/abs/2512.03973) |

The repository is itself a fork of [FQL](https://github.com/seohongpark/fql)
(Park et al., 2025), which the authors' file headers record.

## What this project imports from here

| upstream file | used for |
|---|---|
| `agents/gfp.py` | `GFPAgent` — the algorithm. `gfp_eta.agent.EtaGFPAgent` subclasses it and overrides only the three methods that touch `eta` |
| `utils/networks.py` | `Value`, `ActorVectorField`, `MLP` — critic, flow field and one-step actor, with the authors' init |
| `utils/flax_utils.py` | `ModuleDict`, `TrainState`, `nonpytree_field` — the parameter/optimiser plumbing |
| `utils/datasets.py` | `Dataset`, `GPU_dataset_sample` — the on-device sampler used by the fused update |
| `envs/minari_utils.py` | Minari episode flattening and the pinned reference scores |
| `hyperparams/gfp_params.csv` | the published per-task `alpha` and `eta_temperature` for all 64 task groups |
| `results/per_task/*.csv`, `results/aggregated/*.csv` | the authors' published scores on 144 tasks, for reference |
| `agents/fql.py`, `iql.py`, `rebrac.py`, `ifql.py` | baselines, available but not used by the first notebook |
| `main.py`, `config/` | the authors' Hydra entry point, kept for reference; this project uses its own loop in `gfp_eta/train.py` |

## Refreshing it

```bash
bash scripts/vendor_upstream.sh          # re-clone at the pinned commit
bash scripts/vendor_upstream.sh main     # or follow the branch and re-pin
```
