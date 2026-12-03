import sys
sys.path.insert(0, "src")
from gfp_eta.config import RunConfig, build_agent_config
from gfp_eta.eta import EtaConfig
from gfp_eta.train import train
for v in ("current", "next"):
    rc = RunConfig(dataset_id="cube-double-play-singletask-task2-v0", seed=0, preset="paper",
                   offline_steps=200_000, eval_episodes=20, eval_interval=50_000, log_interval=5_000,
                   checkpoint_interval=50_000, vabc_target_obs=v, save_dir="output/vabc_quick")
    a, _ = build_agent_config(rc)
    print("CONFIG", v, {k: a[k] for k in ("alpha", "eta_temperature", "target_agg", "target_use_next", "batch_size", "discount")}, flush=True)
    train(rc, EtaConfig(mode="constant", eta=1e-2))
