#!/usr/bin/env bash
# One-shot Colab environment for the OGBench temperature study.  Idempotent.
#
# Deliberately NOT `set -e`: one failing pip step must not skip every later
# install. Each group is installed on its own, failures print pip's real
# error, and check_env.py gives the verdict at the end.
#
# Two non-obvious choices:
#  * jax is left alone when it already sees a GPU: on a Colab GPU runtime it is
#    built against the right CUDA, and `pip install -U jax` would replace it
#    with the CPU wheel.
#  * dm_control is installed WITHOUT its dependency `labmaze`, which has no
#    wheel for Colab's Python 3.13 (and cannot be built there). OGBench only
#    uses `dm_control.mjcf`, which never imports labmaze. mujoco is held below 4
#    and paired with the dm_control release that targets it (1.0.50 needs
#    mujoco>=3.17).
set -uo pipefail

LOG="${GFP_SETUP_LOG:-/tmp/gfp_setup.log}"
: > "$LOG"
FAILED=()

pip_install() {
    local label="$1"; shift
    echo "==> $label"
    if python -m pip install -q "$@" >>"$LOG" 2>&1; then
        echo "    ok"
    else
        echo "    FAILED: python -m pip install $*"
        tail -15 "$LOG" | sed 's/^/    | /'
        FAILED+=("$label")
    fi
}

echo "==> jax"
python - <<'PY'
import shutil, subprocess, sys
has_nvidia = shutil.which("nvidia-smi") is not None
try:
    import jax
    sees_gpu = any(d.platform == "gpu" for d in jax.devices())
    print(f"    installed: jax {jax.__version__} -> {jax.devices()}")
except ImportError:
    jax, sees_gpu = None, False
if jax is not None and (sees_gpu or not has_nvidia):
    print("    leaving jax alone")
else:
    target = "jax[cuda12]" if has_nvidia else "jax"
    print(f"    installing {target}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", target], check=False)
PY

# Colab ships a jax newer than its flax (old flax calls an API jax removed), so
# flax/optax are upgraded; if that drags jax along, the CUDA build is matched.
JAX_BEFORE="$(python -c 'import jax; print(jax.__version__)' 2>/dev/null || echo none)"
pip_install "flax + optax (upgraded)" -U flax optax
JAX_AFTER="$(python -c 'import jax; print(jax.__version__)' 2>/dev/null || echo none)"
if [ "$JAX_BEFORE" != "$JAX_AFTER" ] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "==> flax moved jax ($JAX_BEFORE -> $JAX_AFTER): matching the CUDA build"
    pip_install "jax[cuda12]==$JAX_AFTER" -U "jax[cuda12]==$JAX_AFTER"
fi

pip_install "gymnasium>=1.1 (vector envs with autoreset disabled)" "gymnasium>=1.1"
pip_install "mujoco (<4)" "mujoco>=3.17,<4"
pip_install "dm_control 1.0.50, without labmaze" --no-deps "dm_control==1.0.50"
pip_install "dm_control's other dependencies" absl-py dm-env dm-tree glfw lxml \
    pyopengl pyparsing protobuf scipy
pip_install "ogbench 1.1.5 (the authors pin ogbench<1.2)" --no-deps "ogbench==1.1.5"
# Minari + the Adroit environments: only for D4RL pen-human (notebook 02).
# Both are pure-python wheels, so they install on Python 3.13.
pip_install "minari (Hugging Face download + HDF5 storage)" "minari[hf,hdf5]>=0.5"
pip_install "gymnasium-robotics (Adroit pen, for evaluation)" "gymnasium-robotics>=1.4"
# the authors' utils/log_utils.py imports omegaconf (and wandb, which gfp_eta
# stubs when absent -- nothing here logs to it)
pip_install "omegaconf" omegaconf
pip_install "distrax (optional: upstream's Gaussian actor only)" distrax

echo
echo "==> verifying: imports, one OGBench env, one GFP update step"
python "$(dirname "${BASH_SOURCE[0]}")/check_env.py"
STATUS=$?
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "    installs that failed: ${FAILED[*]}   (full log: $LOG)"
fi
if [ "$STATUS" -ne 0 ]; then
    echo "    SETUP INCOMPLETE -- see the fix printed above."
    exit 1
fi
echo "==> done"
