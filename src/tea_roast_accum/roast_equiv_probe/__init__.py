"""Five-regime permutation parity verifier and tracemalloc O(N) streaming benchmark."""

from .api import (
    BASE_TS_MS,
    generate_synthetic_tea_samples,
    run_streaming_benchmark,
    verify_five_regime_parity,
)
from .types import (
    BenchmarkReport,
    FiveRegimeParityReport,
    RegimeSnapshot,
)

__all__ = [
    "BASE_TS_MS",
    "BenchmarkReport",
    "FiveRegimeParityReport",
    "RegimeSnapshot",
    "generate_synthetic_tea_samples",
    "run_streaming_benchmark",
    "verify_five_regime_parity",
]
