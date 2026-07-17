from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieval_fusion import reciprocal_rank_fusion  # noqa: E402


def test_rrf_rewards_items_retrieved_by_both_methods() -> None:
    fused = reciprocal_rank_fusion(
        [["dense_only", "shared"], ["shared", "lexical_only"]],
        key=lambda item: item,
        rrf_k=60,
    )
    assert fused[0][0] == "shared"


def test_rrf_deduplicates_within_each_ranking() -> None:
    fused = reciprocal_rank_fusion(
        [["a", "a", "b"], ["b"]],
        key=lambda item: item,
        rrf_k=60,
    )
    assert [key for key, _score in fused].count("a") == 1
