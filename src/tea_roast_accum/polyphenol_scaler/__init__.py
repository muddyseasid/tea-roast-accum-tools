"""High-baseline tea polyphenol and moisture centered scaling with zero-variance protection."""

from .api import (
    compute_channel_stats,
    fit_polyphenol_profile,
    merge_channel_stats,
    scale_leaf_records,
)
from .types import (
    ChannelMomentStats,
    PolyphenolScaleProfile,
    ScaledTeaSample,
)

__all__ = [
    "ChannelMomentStats",
    "PolyphenolScaleProfile",
    "ScaledTeaSample",
    "compute_channel_stats",
    "fit_polyphenol_profile",
    "merge_channel_stats",
    "scale_leaf_records",
]
