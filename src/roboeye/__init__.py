"""RoboEye core library: condition schema, data loading, gap statistics and agreement metrics.

The demo (demo/app.py), the CPU reproduction script (experiments/reproduce.py) and the tests all use this
package, so the gap rule is defined in exactly one place (gaps.py).
"""

from .gaps import GapRule, bh_qvalues, binom_cdf, compute_gaps
from .io import DataError, load_bundle, validate_clips
from .metrics import bootstrap_ci, cohen_kappa
from .schema import CONDITIONS, GEOMETRY, LEVELS, TOOLS, Category, label_column

__all__ = [
    "CONDITIONS",
    "GEOMETRY",
    "LEVELS",
    "TOOLS",
    "Category",
    "label_column",
    "DataError",
    "load_bundle",
    "validate_clips",
    "GapRule",
    "binom_cdf",
    "bh_qvalues",
    "compute_gaps",
    "cohen_kappa",
    "bootstrap_ci",
]
__version__ = "1.0.0"
