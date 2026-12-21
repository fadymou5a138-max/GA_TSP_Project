"""Travelling Salesman Problem solved with a Genetic Algorithm written from scratch.

Nothing here comes from a GA library: the population, tournament selection, order
crossover (OX), swap mutation, elitism and the generational loop are all written
out. numpy is used only for the distance matrix and array arithmetic.

Problem: visit 20 fixed cities once each and come back to the start, with the
shortest total distance. The cities are generated from a fixed seed, so the
instance is the same on every machine and in every run.

Run this file on its own to see one run:
    python ga_tsp_scratch.py
"""

import time

import numpy as np

# ---------------------------------------------------------------------------
# Problem instance and hyperparameters.
# These values are duplicated in ga_tsp_library.py on purpose, so both
# implementations can be compared under identical settings. compare_runs.py
# checks that the two copies still agree and that both build the same cities.
# ---------------------------------------------------------------------------
INSTANCE_SEED = 20261213
NUM_CITIES = 20

POP_SIZE = 100           # chromosomes per generation
NUM_GENERATIONS = 300    # generations to run
NUM_PARENTS = 50         # parents selected each generation (tournament winners)
TOURNAMENT_K = 3         # candidates per tournament
CROSSOVER_RATE = 0.9     # chance a child is built by OX, else a copy of one parent
MUTATION_RATE = 0.5      # chance a child gets one swap mutation
ELITISM = 2              # best chromosomes copied unchanged into the next generation

HYPERPARAMS = {
    "instance_seed": INSTANCE_SEED,
    "num_cities": NUM_CITIES,
    "pop_size": POP_SIZE,
    "num_generations": NUM_GENERATIONS,
    "num_parents": NUM_PARENTS,
    "tournament_k": TOURNAMENT_K,
    "crossover_rate": CROSSOVER_RATE,
    "mutation_rate": MUTATION_RATE,
    "elitism": ELITISM,
}


# ---------------------------------------------------------------------------
# Problem instance
# ---------------------------------------------------------------------------
def build_instance(seed=INSTANCE_SEED, num_cities=NUM_CITIES):
    """Return the city coordinates as an (num_cities, 2) float array."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 100.0, size=(num_cities, 2))


def distance_matrix(points):
    """Full symmetric matrix of Euclidean distances between the cities."""
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def tour_length(tour, dist):
    """Length of a closed tour: city to city, then back to the first city."""
    tour = np.asarray(tour, dtype=int)
    return float(dist[tour, np.roll(tour, -1)].sum())


# ---------------------------------------------------------------------------
# GA operators
# ---------------------------------------------------------------------------
def random_population(rng, pop_size=POP_SIZE, num_cities=NUM_CITIES):
    """Each chromosome is a random permutation of the city numbers."""
    return np.array([rng.permutation(num_cities) for _ in range(pop_size)], dtype=int)


def tournament_selection(population, lengths, rng, num_parents=NUM_PARENTS, k=TOURNAMENT_K):
    """Pick num_parents parents by tournament: k random candidates, shortest wins.

    Candidates are drawn with replacement, the usual tournament convention (the
    same candidate can appear twice in one tournament), and the same chromosome
    can win several tournaments. That keeps selection pressure on the good tours
    without freezing the population.
    """
    pop_size = population.shape[0]
    parents = np.empty((num_parents, population.shape[1]), dtype=int)
    for i in range(num_parents):
        candidates = rng.integers(0, pop_size, size=k)
        best = candidates[np.argmin(lengths[candidates])]
        parents[i] = population[best]
    return parents


def order_crossover(parent1, parent2, rng):
    """Order crossover (OX): keep a slice of parent1, fill the rest in parent2's order.

    This keeps every child a valid tour (each city exactly once), which is the
    reason a plain single-point crossover cannot be used for the TSP.
    """
    n = len(parent1)
    i, j = np.sort(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=int)
    child[i:j + 1] = parent1[i:j + 1]
    in_slice = set(parent1[i:j + 1].tolist())
    # parent2's genes in the order that starts right after the slice
    fill = [gene for gene in np.roll(parent2, -(j + 1)) if gene not in in_slice]
    positions = [(j + 1 + step) % n for step in range(len(fill))]
    child[positions] = fill
    return child


def swap_mutation(tour, rng):
    """Swap two randomly chosen positions."""
    i, j = rng.choice(len(tour), size=2, replace=False)
    mutated = tour.copy()
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def make_children(parents, rng):
    """Pair the parents up and produce POP_SIZE - ELITISM children."""
    num_children = POP_SIZE - ELITISM
    children = np.empty((num_children, parents.shape[1]), dtype=int)
    num_parents = parents.shape[0]
    for k in range(num_children):
        parent1 = parents[k % num_parents]
        parent2 = parents[(k + 1) % num_parents]
        if rng.random() < CROSSOVER_RATE:
            child = order_crossover(parent1, parent2, rng)
        else:
            child = parent1.copy()
        if rng.random() < MUTATION_RATE:
            child = swap_mutation(child, rng)
        children[k] = child
    return children


# ---------------------------------------------------------------------------
# The generational loop
# ---------------------------------------------------------------------------
def run_ga(seed=0, num_generations=NUM_GENERATIONS, initial_population=None, verbose=False):
    """Run the whole GA once and return the best tour plus per-generation history."""
    rng = np.random.default_rng(seed)
    points = build_instance()
    dist = distance_matrix(points)

    if initial_population is None:
        population = random_population(rng)
    else:
        population = np.array(initial_population, dtype=int, copy=True)
        if population.shape != (POP_SIZE, NUM_CITIES):
            raise ValueError(f"initial_population must be {POP_SIZE}x{NUM_CITIES}, got {population.shape}")

    lengths = np.array([tour_length(chromosome, dist) for chromosome in population])
    evaluations = len(population)  # real count of tour_length calls

    history_best = []
    history_mean = []
    best_tour = population[np.argmin(lengths)].copy()
    best_length = float(lengths.min())

    start = time.perf_counter()
    for generation in range(1, num_generations + 1):
        # 1. Elitism: the best chromosomes survive untouched.
        order = np.argsort(lengths)
        elites = population[order[:ELITISM]].copy()

        # 2. Selection.
        parents = tournament_selection(population, lengths, rng)

        # 3. Crossover and mutation.
        children = make_children(parents, rng)

        # 4. Build the next generation: elites first, then the children.
        population = np.vstack([elites, children])
        lengths = np.array([tour_length(chromosome, dist) for chromosome in population])
        evaluations += len(population)

        generation_best_index = int(np.argmin(lengths))
        generation_best = float(lengths[generation_best_index])
        if generation_best < best_length:
            best_length = generation_best
            best_tour = population[generation_best_index].copy()

        history_best.append(generation_best)
        history_mean.append(float(lengths.mean()))

        if verbose and (generation == 1 or generation % 50 == 0):
            print(f"  generation {generation:4d}  best {generation_best:8.2f}  mean {lengths.mean():8.2f}")

    runtime = time.perf_counter() - start

    return {
        "best_tour": best_tour,
        "best_length": best_length,
        "history_best": np.array(history_best),
        "history_mean": np.array(history_mean),
        "runtime": runtime,
        "generations_run": num_generations,
        "evaluations": evaluations,
    }


def main():
    print(f"Scratch GA on the {NUM_CITIES}-city TSP")
    print(f"  population {POP_SIZE}, generations {NUM_GENERATIONS}, parents {NUM_PARENTS}, "
          f"elitism {ELITISM}, crossover {CROSSOVER_RATE}, mutation {MUTATION_RATE}")
    result = run_ga(seed=1, verbose=True)
    print(f"  best tour length {result['best_length']:.2f}")
    print(f"  tour: {result['best_tour'].tolist()}")
    print(f"  runtime {result['runtime']:.2f} s")


if __name__ == "__main__":
    main()
