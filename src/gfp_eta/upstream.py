"""Import bridge to the authors' reference implementation in `upstream/`.

`upstream/` is the Simple-Robotics/guided-flow-policy repository, vendored
verbatim at the commit recorded below; nothing in it is edited.  Because that
repository is laid out to be run from its own root (`from utils.networks import
...`), importing from it means putting that root on `sys.path`, which this
module does once, on import.  Everything this project needs from the authors is
then re-exported here, so the rest of the package has a single place that knows
where their code lives.

Side effect to be aware of: after importing this module the top-level names
`agents`, `utils`, `envs` and `hyperparams` resolve to the authors' packages.
"""

from __future__ import annotations

import pathlib
import sys

#: the vendored commit; see upstream/UPSTREAM.md.
UPSTREAM_COMMIT = "1abbd5f0e287caf9bda70e7bc655d0a499ac8401"
UPSTREAM_DATE = "2026-09-28"
UPSTREAM_URL = "https://github.com/Simple-Robotics/guided-flow-policy"

UPSTREAM_DIR = pathlib.Path(__file__).resolve().parent.parent / "upstream"


def ensure_on_path() -> pathlib.Path:
    """Put the vendored repository root on `sys.path` (idempotent)."""
    if not UPSTREAM_DIR.is_dir():
        raise RuntimeError(
            f"the authors' code is missing from {UPSTREAM_DIR}. "
            "Run scripts/vendor_upstream.sh to fetch it."
        )
    path = str(UPSTREAM_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return UPSTREAM_DIR


def ensure_distrax() -> str:
    """Make `import distrax` succeed, with a stub if the package is missing.

    `upstream/utils/networks.py` imports distrax at module level and subclasses
    `distrax.Transformed`, so the module must exist before any of the authors'
    networks can be imported -- even though the only thing that uses it is
    their Gaussian `Actor`, which GFP never instantiates (GFP builds `Value`
    and `ActorVectorField`).

    distrax is also the one dependency most likely to fail to install, since it
    pulls in tensorflow-probability.  Rather than let that block the whole
    project, a missing distrax is replaced by a module whose classes are
    subclassable but raise on instantiation: the authors' file imports, GFP
    runs, and anything that genuinely needs distrax fails with an explanation
    instead of an ImportError four frames deep.

    Returns "installed" or "stubbed".  `scripts/selftest.py` checks that the
    stubbed path still builds and trains a GFP agent.
    """
    try:
        import distrax  # noqa: F401

        return "installed"
    except ImportError:
        pass

    import types
    import warnings

    _MSG = (
        "distrax is not installed. This project does not need it -- only the "
        "Gaussian `Actor` in upstream/utils/networks.py does, and GFP never "
        "instantiates it -- so gfp_eta substituted a stub so that module could "
        "be imported. `pip install distrax` if you need the real thing."
    )

    class _Stubbed:
        """Subclassable placeholder; raises if anything tries to use it."""

        def __init__(self, *args, **kwargs):
            raise ImportError(_MSG)

    stub = types.ModuleType("distrax")
    stub.__doc__ = _MSG
    stub.__gfp_eta_stub__ = True
    for name in (
        "Transformed",
        "Block",
        "Tanh",
        "Normal",
        "MultivariateNormalDiag",
        "Distribution",
        "Bijector",
        "Independent",
    ):
        setattr(stub, name, type(name, (_Stubbed,), {}))
    # anything else referenced gets the same treatment rather than AttributeError
    stub.__getattr__ = lambda name: type(name, (_Stubbed,), {})
    sys.modules["distrax"] = stub
    warnings.warn(_MSG, RuntimeWarning, stacklevel=2)
    return "stubbed"


def ensure_wandb() -> str:
    """Make `import wandb` succeed, with a stub if the package is missing.

    The authors' `utils/log_utils.py` imports wandb at module level, and both
    their environment factory (`envs/env_utils.py`) and their evaluation
    (`utils/evaluation.py`) import `log_utils` for the benchmark constants.
    Nothing on those paths ever *calls* wandb -- only their `main.py` logs to
    it -- so a stub keeps their code importable without a wandb account or
    install. Returns "installed" or "stubbed".
    """
    try:
        import wandb  # noqa: F401

        return "installed"
    except ImportError:
        pass
    import types

    stub = types.ModuleType("wandb")
    stub.__doc__ = "gfp_eta stub: wandb is not installed and nothing here logs to it."
    stub.__gfp_eta_stub__ = True

    def _unavailable(*args, **kwargs):
        raise ImportError("wandb is not installed (gfp_eta substituted a stub).")

    stub.__getattr__ = lambda name: _unavailable
    sys.modules["wandb"] = stub
    return "stubbed"


def authors_env_tools():
    """The authors' OGBench environment factory and evaluators.

    Imported lazily, because `envs/env_utils.py` and `utils/evaluation.py` pull
    in `utils/log_utils.py` (omegaconf + wandb), which the Minari path never
    needs. Returns a namespace with `make_env_and_datasets`, `evaluate`,
    `evaluate_parallel`, `extract_success_from_eval_info` and the
    `BENCHMARK_*` names, all exactly as the authors wrote them.
    """
    import types

    ensure_wandb()
    from envs.env_utils import make_env_and_datasets
    from utils.evaluation import (
        evaluate,
        evaluate_parallel,
        extract_success_from_eval_info,
    )
    from utils.log_utils import (
        BENCHMARK_D4RL,
        BENCHMARK_MINARI,
        BENCHMARK_OGBENCH,
        process_env_name,
    )

    return types.SimpleNamespace(
        make_env_and_datasets=make_env_and_datasets,
        evaluate=evaluate,
        evaluate_parallel=evaluate_parallel,
        extract_success_from_eval_info=extract_success_from_eval_info,
        process_env_name=process_env_name,
        BENCHMARK_OGBENCH=BENCHMARK_OGBENCH,
        BENCHMARK_MINARI=BENCHMARK_MINARI,
        BENCHMARK_D4RL=BENCHMARK_D4RL,
    )


ensure_on_path()
DISTRAX = ensure_distrax()

# --- the authors' code, re-exported -----------------------------------------
from agents.gfp import GFPAgent  # noqa: E402
from utils.datasets import (  # noqa: E402
    Dataset,
    GPU_dataset_sample,
    get_size,
)
from utils.flax_utils import (  # noqa: E402
    ModuleDict,
    TrainState,
    nonpytree_field,
)
from utils.networks import (  # noqa: E402
    MLP,
    ActorVectorField,
    Value,
)
from envs import minari_utils  # noqa: E402

__all__ = [
    "DISTRAX",
    "ensure_distrax",
    "ensure_wandb",
    "authors_env_tools",
    "UPSTREAM_COMMIT",
    "UPSTREAM_DATE",
    "UPSTREAM_URL",
    "UPSTREAM_DIR",
    "ensure_on_path",
    "GFPAgent",
    "Dataset",
    "GPU_dataset_sample",
    "get_size",
    "ModuleDict",
    "TrainState",
    "nonpytree_field",
    "MLP",
    "ActorVectorField",
    "Value",
    "minari_utils",
]
