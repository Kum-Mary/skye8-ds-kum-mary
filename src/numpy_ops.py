from __future__ import annotations

import numpy as np
from timeit import timeit
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def min_max_scale(x: np.ndarray) -> np.ndarray:
    # sacle each column to [0,1] range
    x_min = np.min(x, axis=0)
    x_max = np.max(x, axis=0)
    return (x - x_min) / (x_max - x_min + 1e-8)


def z_score(x: np.ndarray) -> np.ndarray:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    return (x - mean) / (std + 1e-8)


def school_term_deviation(scores, school_ids, terms):
    # score - mean(score of that school in that term) using broadcasting.
    _, school_idx = np.unique(school_ids, return_inverse=True)
    _, term_idx = np.unique(terms, return_inverse=True)

    group_idx = school_idx * (term_idx.max() + 1) + term_idx
    sums = np.bincount(group_idx, weights=scores)
    counts = np.bincount(group_idx)
    means = sums / (counts + 1e-8)

    return scores - means[group_idx]


def school_pairwise_distance(profiles: np.ndarray) -> np.ndarray:
    # Pairwise Euclidean distance using pure broadcasting.
    diff = profiles[:, None, :] - profiles[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def school_pairwise_distance_loop(profiles: np.ndarray) -> np.ndarray:
    # Slow loop version for benchmarking.
    n = len(profiles)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = np.sqrt(((profiles[i] - profiles[j]) ** 2).sum())
    return dist


def verify_against_sklearn(x: np.ndarray) -> None:
    assert np.allclose(min_max_scale(
        x), MinMaxScaler().fit_transform(x), atol=1e-9)
    assert np.allclose(
        z_score(x), StandardScaler().fit_transform(x), atol=1e-9)
    print("✓ min_max_scale and z_score match scikit-learn within 1e-9")


def run_benchmark(profiles: np.ndarray) -> None:
    t_loop = timeit(lambda: school_pairwise_distance_loop(profiles), number=10)
    t_vec = timeit(lambda: school_pairwise_distance(profiles), number=10)
    print(
        f"\nLoop: {t_loop:.4f}s \n Vectorised: {t_vec:.4f}s \n Speed-up: {t_loop/t_vec:.1f}x\n")


def top_similar_schools(dist, names, top_n=3):
    np.fill_diagonal(dist, np.inf)
    pairs = []
    for idx in np.argsort(dist, axis=None):
        i, j = divmod(idx, len(names))
        if i < j:
            pairs.append((names[i], names[j], dist[i, j]))
            if len(pairs) == top_n:
                break
    return pairs


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    fake = rng.normal(size=(500, 5))
    verify_against_sklearn(fake)

    profiles = rng.normal(size=(21, 8))
    names = [f"School_{i}" for i in range(21)]
    dist = school_pairwise_distance(profiles)

    run_benchmark(profiles)
    print("Top 3 most similar schools:")
    for a, b, d in top_similar_schools(dist, names):
        print(f"  {a} ↔ {b}  ({d:.4f})")
