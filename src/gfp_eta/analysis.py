"""Read run logs back into pandas frames.

Every run writes `<save_dir>/<run_name>/log.json`.  These helpers turn a
directory of those into two tidy frames: one row per run (`runs_frame`) and one
row per logged training step (`metrics_frame`).
"""

import glob
import json
import os

import numpy as np
import pandas as pd


def load_logs(save_dir="output/runs", pattern="*"):
    """Load every `log.json` under `save_dir` into a list of dicts."""
    paths = sorted(glob.glob(os.path.join(save_dir, pattern, "log.json")))
    logs = []
    for p in paths:
        try:
            with open(p) as f:
                log = json.load(f)
            log["_path"] = p
            logs.append(log)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  ! skipping unreadable {p}: {e}")
    return logs


def short_name(dataset_id):
    """`puzzle-4x4-noisy-task3` / `hopper` -- a label for figures and tables."""
    if dataset_id.startswith("D4RL/"):  # Minari D4RL: D4RL/pen/human-v2
        return "-".join(dataset_id.split("/")[1:]).removesuffix("-v2")
    if "/" in dataset_id:  # Minari: mujoco/hopper/simple-v0
        return dataset_id.split("/")[1]
    return dataset_id.replace("-singletask", "").removesuffix("-v0")


def _quality(dataset_id):
    if "/" in dataset_id:
        return dataset_id.split("/")[2].split("-")[0]
    for q in ("noisy", "play", "stitch", "navigate", "explore"):
        if f"-{q}-" in dataset_id:
            return q
    return ""


def _eta_tag(log):
    """A short label for the run's temperature strategy."""
    e = log["eta_config"]
    mode = e["mode"]
    if mode == "constant":
        tag = "off (FQL)" if e["eta"] == 0 else f"const {e['eta']:g}"
    elif mode == "anneal":
        tag = f"anneal {e['eta_start']:g}->{e['eta_end']:g}"
    elif mode == "oscillate":
        period = (
            f"T={e['osc_period']:g}" if e.get("osc_period")
            else f"{e.get('osc_cycles', 0):g} cyc"
        )
        tag = f"osc {e['eta']:g} +-{e['osc_amplitude']:g}dec {period}"
    elif mode == "ramp":
        kind = e.get("ramp_kind", "decay")
        if kind == "logdecay":
            tag = f"log-decay {e['ramp_start']:g}->{e['eta']:g}, tau={e['ramp_tau']:g}"
        else:
            f = "exp(-t/tau)" if kind == "decay" else "(1-exp(-t/tau))"
            tag = f"{e.get('ramp_scale', 1):g} eta* {f}, tau={e['ramp_tau']:g}"
            if e.get("ramp_omega"):
                tag += f" x|cos wt|, w={e['ramp_omega']:.3g}"
    elif mode == "spread":
        tag = f"spread u*={e['target_logit']:g}"
    elif mode == "target_ess":
        tag = f"ess n*={e['target_ess']:g}"
    elif mode == "target_sharpness":
        tag = f"sharp m*={e['target_sharpness']:g}"
    elif mode == "relative_mass":
        tag = f"relmass k={e['mass_kappa']:g}"
    elif mode == "policy_gap":
        tag = f"pgap d*={e['gap_target']:g}^{e['gap_exponent']:g}"
    elif mode == "policy_dispersion":
        tag = f"pdisp u*={e['target_logit']:g} K={e['policy_probe_samples']}"
    else:
        tag = mode
    if mode != "oscillate" and e.get("osc_amplitude", 0):
        tag += f" +osc{e['osc_amplitude']:g}dec"
    if e.get("warmup_steps"):
        tag += f" +warm{e['warmup_steps']:g}"
    return tag


def runs_frame(logs):
    """One row per run: configuration plus final scores and guidance statistics."""
    rows = []
    for log in logs:
        e, f = log["eta_config"], log.get("final", {})
        row = dict(
            run_name=log["run_name"],
            dataset=log["run_config"]["dataset_id"],
            env=short_name(log["run_config"]["dataset_id"]),
            quality=_quality(log["run_config"]["dataset_id"]),
            preset=log["run_config"]["preset"],
            tag=log["run_config"].get("tag", ""),
            action_space=(log.get("action_space") or {}).get("kind", "raw"),
            seed=log["run_config"]["seed"],
            steps=log["train_config"]["offline_steps"],
            alpha=log["agent_config"]["alpha"],
            eta_mode=e["mode"],
            eta=e["eta"],
            eta_tag=_eta_tag(log),
            target_logit=e.get("target_logit"),
            target_sharpness=e.get("target_sharpness"),
            target_ess=e.get("target_ess"),
            mass_kappa=e.get("mass_kappa"),
            gap_target=e.get("gap_target"),
            gap_exponent=e.get("gap_exponent"),
            policy_probe_samples=e.get("policy_probe_samples"),
            osc_amplitude=e.get("osc_amplitude", 0.0),
            osc_period=e.get("osc_period", 0),
            osc_cycles=e.get("osc_cycles", 0.0),
            osc_shape=e.get("osc_shape"),
            osc_decay=e.get("osc_decay", 0.0),
            warmup_steps=e.get("warmup_steps", 0),
            paper_eta=log.get("paper_eta"),
            wallclock_s=log.get("wallclock_s", np.nan),
        )
        row.update({k: v for k, v in f.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        # atol=0: etas differ by decades here, so a tolerance floor would
        # wrongly call eta=0 "equal to" a published eta of 1e-6.
        df["is_paper_eta"] = (df.eta_mode == "constant") & np.isclose(
            df.eta.astype(float), df.paper_eta.astype(float), rtol=1e-6, atol=0.0
        )
    return df


def metrics_frame(logs):
    """One row per logged training step, tagged with the run's identity."""
    frames = []
    for log in logs:
        tm = log.get("train_metrics", [])
        if not tm:
            continue
        d = pd.DataFrame(tm)
        d["run_name"] = log["run_name"]
        d["dataset"] = log["run_config"]["dataset_id"]
        d["env"] = short_name(log["run_config"]["dataset_id"])
        d["eta_mode"] = log["eta_config"]["mode"]
        d["eta"] = log["eta_config"]["eta"]
        d["eta_tag"] = _eta_tag(log)
        d["seed"] = log["run_config"]["seed"]
        d["action_space"] = (log.get("action_space") or {}).get("kind", "raw")
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def evals_frame(logs):
    """One row per evaluation point, long-form over the two policies."""
    rows = []
    for log in logs:
        for ev in log.get("evals", []):
            for comp in ("actor", "vabc"):
                if comp not in ev:
                    continue
                rows.append(
                    dict(
                        run_name=log["run_name"],
                        dataset=log["run_config"]["dataset_id"],
                        env=short_name(log["run_config"]["dataset_id"]),
                        eta_mode=log["eta_config"]["mode"],
                        eta=log["eta_config"]["eta"],
                        eta_tag=_eta_tag(log),
                        seed=log["run_config"]["seed"],
                        action_space=(log.get("action_space") or {}).get("kind", "raw"),
                        step=ev["step"],
                        policy=comp,
                        score=ev[comp]["normalized_score"],
                        score_std=ev[comp]["normalized_score_std"],
                        episode_length=ev[comp]["episode_length"],
                    )
                )
    return pd.DataFrame(rows)


def fmt_eta(df, cols=("eta", "paper_eta", "mean_eta/eta_used")):
    """Format eta-like columns in scientific notation.

    `DataFrame.round` is useless on these: eta spans 1e-7..1e1, so rounding to a
    few decimals collapses every small value to 0.00.
    """
    out = df.copy()
    for c in cols:
        if c in out:
            out[c] = out[c].map(
                lambda v: "" if pd.isna(v) else ("0" if v == 0 else f"{v:.0e}")
            )
    return out


def summarise_constant_sweep(runs, policy="actor"):
    """Score vs eta, averaged over seeds, for the constant-eta runs only."""
    col = f"{policy}_final"
    sub = runs[(runs.eta_mode == "constant") & runs[col].notna()]
    if sub.empty:
        return sub
    return (
        sub.groupby(["dataset", "env", "eta"], as_index=False)
        .agg(
            score=(col, "mean"),
            score_sd=(col, "std"),
            n_seeds=(col, "size"),
            paper_eta=("paper_eta", "first"),
        )
        .sort_values(["dataset", "eta"])
    )
