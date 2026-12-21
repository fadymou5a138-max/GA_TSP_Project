"""The same Travelling Salesman GA, built on the PyGAD library.

PyGAD does the bookkeeping this time: it holds the population, runs the
generational loop, calls the tournament selection, applies elitism, caches the
fitness values and keeps the history. We only supply the problem (a fitness
function) and the two permutation-safe operators.

Why we still supply the operators: PyGAD's built-in crossover and mutation are
made for real-valued genes (single point, uniform, random replacement). Applied
to a tour they produce chromosomes with repeated or missing cities, so the
result is not a valid route. PyGAD lets you pass your own functions for
`crossover_type` and `mutation_type`, so order crossover (OX) and swap mutation
are plugged in there. Selection, elitism, the loop and the fitness evaluation
all come from PyGAD. This is stated again in README.md and results.md.

Run this file on its own to see one run:
    python ga_tsp_library.py
"""

import time

import numpy as np
import pygad

# ---------------------------------------------------------------------------
# Same instance and same hyperparameters as ga_tsp_scratch.py.
# compare_runs.py checks that the two files still agree.
# ---------------------------------------------------------------------------
INSTANCE_SEED = 20261213
NUM_CITIES = 20

POP_SIZE = 100
NUM_GENERATIONS = 300
NUM_PARENTS = 50
TOURNAMENT_K = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.5
ELITISM = 2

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
# Problem instance (identical to the scratch version)
# ---------------------------------------------------------------------------
def build_instance(seed=INSTANCE_SEED, num_cities=NUM_CITIES):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 100.0, size=(num_cities, 2))


def distance_matrix(points):
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def tour_length(tour, dist):
    tour = np.asarray(tour, dtype=int)
    return float(dist[tour, np.roll(tour, -1)].sum())


def random_population(rng, pop_size=POP_SIZE, num_cities=NUM_CITIES):
    return np.array([rng.permutation(num_cities) for _ in range(pop_size)], dtype=int)


# ---------------------------------------------------------------------------
# Operators handed to PyGAD
# ---------------------------------------------------------------------------
def order_crossover(parent1, parent2, rng):
    """Order crossover (OX). Same implementation as the scratch version."""
    n = len(parent1)
    i, j = np.sort(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=int)
    child[i:j + 1] = parent1[i:j + 1]
    in_slice = set(parent1[i:j + 1].tolist())
    fill = [gene for gene in np.roll(parent2, -(j + 1)) if gene not in in_slice]
    positions = [(j + 1 + step) % n for step in range(len(fill))]
    child[positions] = fill
    return child


def swap_mutation(tour, rng):
    i, j = rng.choice(len(tour), size=2, replace=False)
    mutated = tour.copy()
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def pygad_crossover(parents, offspring_size, ga_instance):
    """PyGAD crossover hook: parents in, (num_offspring, num_genes) children out.

    Crossover only. Mutation is PyGAD's separate step (pygad_mutation below), so
    the two operators stay independent exactly as they are in the scratch
    version.

    The random generator is PyGAD's own, so a run is reproducible from
    `random_seed`.
    """
    rng = ga_instance.numpy_random_generator
    num_offspring, num_genes = offspring_size
    offspring = np.empty((num_offspring, num_genes), dtype=int)
    num_parents = parents.shape[0]
    for k in range(num_offspring):
        parent1 = parents[k % num_parents]
        parent2 = parents[(k + 1) % num_parents]
        if rng.random() < CROSSOVER_RATE:
            offspring[k] = order_crossover(parent1, parent2, rng)
        else:
            offspring[k] = np.array(parent1, dtype=int, copy=True)
    return offspring


def pygad_mutation(offspring, ga_instance):
    """PyGAD mutation hook: one swap mutation per child with probability MUTATION_RATE."""
    rng = ga_instance.numpy_random_generator
    mutated = np.array(offspring, dtype=int, copy=True)
    for k in range(mutated.shape[0]):
        if rng.random() < MUTATION_RATE:
            mutated[k] = swap_mutation(mutated[k], rng)
    return mutated


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def run_ga(seed=0, num_generations=NUM_GENERATIONS, initial_population=None, verbose=False):
    """Run PyGAD once and return the same result shape as the scratch version."""
    points = build_instance()
    dist = distance_matrix(points)

    if initial_population is None:
        rng = np.random.default_rng(seed)
        initial_population = random_population(rng)
    initial_population = np.array(initial_population, dtype=int, copy=True)

    history_best = []
    history_mean = []
    evaluation_count = [0]  # real number of fitness_func calls

    def fitness_func(ga_instance, solution, solution_idx):
        # PyGAD maximises, so the fitness is the negative tour length.
        evaluation_count[0] += 1
        return -tour_length(solution, dist)

    def on_generation(ga_instance):
        lengths = -np.asarray(ga_instance.last_generation_fitness, dtype=float)
        history_best.append(float(lengths.min()))
        history_mean.append(float(lengths.mean()))
        if verbose and (ga_instance.generations_completed % 50 == 0):
            print(f"  generation {ga_instance.generations_completed:4d}  "
                  f"best {lengths.min():8.2f}  mean {lengths.mean():8.2f}")

    ga_instance = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=NUM_PARENTS,
        fitness_func=fitness_func,
        sol_per_pop=POP_SIZE,
        num_genes=NUM_CITIES,
        initial_population=initial_population,
        gene_type=int,
        parent_selection_type="tournament",
        K_tournament=TOURNAMENT_K,
        keep_elitism=ELITISM,
        keep_parents=-1,
        crossover_type=pygad_crossover,
        mutation_type=pygad_mutation,
        random_seed=seed,
        suppress_warnings=True,
        on_generation=on_generation,
    )

    start = time.perf_counter()
    ga_instance.run()
    runtime = time.perf_counter() - start

    best_tour, best_fitness, _ = ga_instance.best_solution()
    best_tour = np.asarray(best_tour, dtype=int)

    return {
        "best_tour": best_tour,
        "best_length": float(tour_length(best_tour, dist)),
        "history_best": np.array(history_best),
        "history_mean": np.array(history_mean),
        "runtime": runtime,
        "generations_run": int(ga_instance.generations_completed),
        "evaluations": evaluation_count[0],
    }


def main():
    print(f"PyGAD {pygad.__version__} GA on the {NUM_CITIES}-city TSP")
    print(f"  population {POP_SIZE}, generations {NUM_GENERATIONS}, parents {NUM_PARENTS}, "
          f"elitism {ELITISM}, crossover {CROSSOVER_RATE}, mutation {MUTATION_RATE}")
    result = run_ga(seed=1, verbose=True)
    print(f"  best tour length {result['best_length']:.2f}")
    print(f"  tour: {result['best_tour'].tolist()}")
    print(f"  runtime {result['runtime']:.2f} s")


if __name__ == "__main__":
    main()
