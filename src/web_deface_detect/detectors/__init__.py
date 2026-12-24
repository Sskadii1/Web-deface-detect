"""Extensible signal detector plugin system and academic detection modules."""

from .base import DetectorContext, DetectorRegistry, SignalDetector, SignalFinding
from .dom_pqgram import (
    compute_pqgram_distance,
    compute_pqgram_similarity,
    extract_dom_pqgrams,
)
from .supply_chain import (
    SupplyChainDetector,
    SupplyChainDiff,
    compare_supply_chain,
    extract_security_headers,
    extract_supply_chain_artifacts,
)
from .text_simhash import (
    compute_shingle_jaccard,
    compute_simhash,
    simhash_distance,
    simhash_similarity,
)
from .visual_msssim import compute_color_histogram_jsd, compute_msssim

__all__ = [
    "DetectorContext",
    "DetectorRegistry",
    "SignalDetector",
    "SignalFinding",
    "SupplyChainDetector",
    "SupplyChainDiff",
    "compare_supply_chain",
    "compute_color_histogram_jsd",
    "compute_msssim",
    "compute_pqgram_distance",
    "compute_pqgram_similarity",
    "compute_shingle_jaccard",
    "compute_simhash",
    "extract_dom_pqgrams",
    "extract_security_headers",
    "extract_supply_chain_artifacts",
    "simhash_distance",
    "simhash_similarity",
]
