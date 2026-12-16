from math import log2


def evaluate(ranked, relevant):
    """Binary NDCG@10 and candidate recall@100 for one labeled request."""
    truth = set(relevant)
    if not truth:
        raise ValueError("Undefined for empty relevance sets")
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate recommendation")
    ideal = sum(1 / log2(i + 2) for i in range(min(10, len(truth))))
    dcg = sum(1 / log2(i + 2) for i, item in enumerate(ranked[:10]) if item in truth)
    return dcg / ideal, len(truth.intersection(ranked[:100])) / len(truth)
