"""Non-GA methods on the same 20-city TSP, to show what the GA buys.

Four baselines, all numpy only and all using the same distance matrix as the GA:

1. random_search       - draw random tours, keep the best (the weakest sensible baseline).
2. nearest_neighbour   - greedy rule of thumb: always go to the closest unvisited city.
3. two_opt_single      - 2-opt local search from ONE random start.
4. simulated_annealing - a different metaheuristic, given the same evaluation budget as the GA.

Each function returns (best_tour, best_length, evaluations) where `evaluations`
is the number of complete tours whose length was computed. For 2-opt this is not
meaningful (it compares edge swaps, not whole tours), so it reports 0.
"""

import numpy as np


def tour_length(tour, dist):
    tour = np.asarray(tour, dtype=int)
    return float(dist[tour, np.roll(tour, -1)].sum())


def random_search(dist, budget, rng):
    """Evaluate `budget` random tours and keep the shortest."""
    n = dist.shape[0]
    best_tour, best_length = None, np.inf
    for _ in range(budget):
        tour = rng.permutation(n)
        length = tour_length(tour, dist)
        if length < best_length:
            best_tour, best_length = tour, length
    return best_tour, best_length, budget


def nearest_neighbour(dist, start=0):
    """Greedy tour from `start`: repeatedly move to the closest unvisited city."""
    n = dist.shape[0]
    unvisited = set(range(n))
    tour = [start]
    unvisited.remove(start)
    while unvisited:
        last = tour[-1]
        nxt = min(unvisited, key=lambda city: dist[last, city])
        tour.append(nxt)
        unvisited.remove(nxt)
    tour = np.array(tour, dtype=int)
    return tour, tour_length(tour, dist), 1


def nearest_neighbour_best_start(dist):
    """Nearest neighbour from every possible start city, keep the best of the n tours."""
    n = dist.shape[0]
    best = None
    for start in range(n):
        tour, length, _ = nearest_neighbour(dist, start)
        if best is None or length < best[1]:
            best = (tour, length)
    return best[0], best[1], n


def two_opt(tour, dist, max_passes=200):
    """Classic 2-opt: reverse a segment whenever that shortens the tour."""
    tour = np.array(tour, dtype=int, copy=True)
    n = len(tour)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                a, b = tour[i], tour[i + 1]
                c, d = tour[j], tour[(j + 1) % n]
                delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
                if delta < -1e-10:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return tour


def two_opt_single(dist, rng):
    """2-opt from one random starting tour (a plain local search, gets stuck in a local optimum)."""
    n = dist.shape[0]
    tour = two_opt(rng.permutation(n), dist)
    return tour, tour_length(tour, dist), 0


def simulated_annealing(dist, budget, rng, t_start=30.0, t_end=0.05):
    """Simulated annealing with segment-reversal moves and geometric cooling.

    Uses exactly `budget` tour evaluations (the first one is the starting tour),
    so it can be given the same budget as the GA.
    """
    n = dist.shape[0]
    current = rng.permutation(n)
    current_len = tour_length(current, dist)
    best, best_len = current.copy(), current_len
    steps = budget - 1
    cooling = (t_end / t_start) ** (1.0 / max(steps, 1))
    temperature = t_start
    for _ in range(steps):
        i, j = np.sort(rng.choice(n, size=2, replace=False))
        candidate = current.copy()
        candidate[i:j + 1] = candidate[i:j + 1][::-1]
        cand_len = tour_length(candidate, dist)
        delta = cand_len - current_len
        if delta < 0 or rng.random() < np.exp(-delta / temperature):
            current, current_len = candidate, cand_len
            if current_len < best_len:
                best, best_len = current.copy(), current_len
        temperature *= cooling
    return best, best_len, budget
