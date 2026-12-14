"""Top-k ranking metrics for one user: how many of the movies they went on to watch did we put in their list, and how high.

Both metrics divide by the best score possible for that user, min(k, number of relevant movies), so a perfect list
scores 1.0 even when the user has more relevant movies than fit in k slots.
"""

import math


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the reachable relevant movies that appear in the first `k` recommendations."""
    if not relevant:
        raise ValueError("relevant must not be empty")
    hits = len(set(recommended[:k]) & relevant)
    return hits / min(k, len(relevant))


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Like recall, but a hit at rank r is worth 1 / log2(r + 1), so hits near the top count more."""
    if not relevant:
        raise ValueError("relevant must not be empty")
    dcg = sum(1 / math.log2(rank + 1) for rank, movie_id in enumerate(recommended[:k], start=1) if movie_id in relevant)
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal_dcg
