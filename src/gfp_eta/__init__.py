"""Guided Flow Policy with a variable guidance temperature.

The algorithm is the authors' (`upstream/`, imported unchanged); this package
adds the temperature controller, the measurement machinery it needs, and a
training loop that logs both.
"""

from .eta import (
    ADAPTIVE_MODES,
    DQ_STAT_MODES,
    ETA_MODES,
    POLICY_STAT_MODES,
    TIME_MODES,
    EtaConfig,
    EtaState,
)
from .upstream import UPSTREAM_COMMIT, UPSTREAM_URL

__all__ = [
    "EtaConfig",
    "EtaState",
    "ETA_MODES",
    "TIME_MODES",
    "DQ_STAT_MODES",
    "POLICY_STAT_MODES",
    "ADAPTIVE_MODES",
    "UPSTREAM_COMMIT",
    "UPSTREAM_URL",
]

__version__ = "0.1.0"
