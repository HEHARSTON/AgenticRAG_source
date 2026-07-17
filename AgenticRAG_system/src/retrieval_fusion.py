"""Rank-fusion utilities shared by runtime and evaluation code."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TypeVar


T = TypeVar("T")


def reciprocal_rank_fusion(
    rankings: Sequence[Iterable[T]],
    *,
    key: Callable[[T], Hashable],
    rrf_k: int = 60,
    limit: int | None = None,
) -> list[tuple[Hashable, float]]:
    """Return document keys ordered by reciprocal rank fusion score."""
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")

    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    order = 0
    for ranking in rankings:
        seen_in_ranking: set[Hashable] = set()
        for rank, item in enumerate(ranking, start=1):
            item_key = key(item)
            if item_key in seen_in_ranking:
                continue
            seen_in_ranking.add(item_key)
            first_seen.setdefault(item_key, order)
            order += 1
            scores[item_key] = scores.get(item_key, 0.0) + 1.0 / (rrf_k + rank)

    fused = sorted(scores.items(), key=lambda pair: (-pair[1], first_seen[pair[0]]))
    return fused if limit is None else fused[:limit]
