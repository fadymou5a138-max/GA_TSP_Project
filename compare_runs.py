"""Run both GA implementations 10 times each and compare the measured results.

What it does
1. Checks that ga_tsp_scratch.py and ga_tsp_library.py agree on the instance and
   on every hyperparameter, and that both build exactly the same 20 cities.
2. Builds a reference tour length with 2-opt local search (a heuristic, not a
   proof of the optimum) and sets the "reached the threshold" bar at 1.05 x that.
3. Runs each implementation on the same 10 seeds, giving both the same starting
   population on each seed, and records final tour length, runtime and the
   generation where the best tour first crossed the threshold.
4. Runs four non-GA baselines (random search, nearest neighbour, 2-opt from one
   random start, simulated annealing) on the same seeds for comparison.
5. Writes results.md, convergence.png, routes.png and methods.png next to this
   file, and prints the same tables.

Run:
    python compare_runs.py
"""

import os
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats as scipy_stats
except ImportError:  # the t-test line is optional
    scipy_stats = None

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ga_tsp_scratch as scratch  # noqa: E402
import ga_tsp_library as library  # noqa: E402
import baselines  # noqa: E402

RUN_SEEDS = list(range(1, 11))       # 10 independent runs per implementation
REFERENCE_SEED = 7                   # fixed seed for the 2-opt reference tour
REFERENCE_RESTARTS = 200             # random starts for the 2-opt reference
THRESHOLD_FACTOR = 1.05              # threshold = 1.05 x reference length


# ---------------------------------------------------------------------------
# Reference tour (heuristic lower-ish bound, used only to define the threshold)
# ---------------------------------------------------------------------------
def two_opt(tour, dist, max_passes=200):
    """Classic 2-opt: repeatedly reverse a segment when that shortens the tour."""
    tour = np.array(tour, dtype=int, copy=True)
    n = len(tour)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue  # reversing the whole tour changes nothing
                a, b = tour[i], tour[i + 1]
                c, d = tour[j], tour[(j + 1) % n]
                delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
                if delta < -1e-10:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return tour


def reference_tour(dist, num_cities, seed=REFERENCE_SEED, restarts=REFERENCE_RESTARTS):
    """Best tour found by 2-opt from many random starts."""
    rng = np.random.default_rng(seed)
    best_tour = None
    best_length = np.inf
    for _ in range(restarts):
        tour = two_opt(rng.permutation(num_cities), dist)
        length = scratch.tour_length(tour, dist)
        if length < best_length:
            best_length = length
            best_tour = tour
    return best_tour, best_length


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def check_builtin_operators(dist, num_cities, seed=1, generations=3):
    """Measure what PyGAD's own crossover and mutation do to a tour.

    PyGAD's built-in operators are made for real-valued genes. This runs them on
    the same instance for a few generations and counts how many individuals stop
    being valid tours (a repeated or missing city).
    """
    import pygad

    rng = np.random.default_rng(seed)
    initial_population = scratch.random_population(rng, pop_size=scratch.POP_SIZE,
                                                   num_cities=num_cities)
    counts = {"invalid": 0, "total": 0}

    def on_generation(ga_instance):
        for row in ga_instance.population:
            counts["total"] += 1
            if len(set(np.asarray(row, dtype=int).tolist())) != num_cities:
                counts["invalid"] += 1

    ga_instance = pygad.GA(
        num_generations=generations,
        num_parents_mating=scratch.NUM_PARENTS,
        fitness_func=lambda ga, solution, idx: -scratch.tour_length(solution, dist),
        sol_per_pop=scratch.POP_SIZE,
        num_genes=num_cities,
        initial_population=initial_population,
        gene_type=int,
        gene_space=list(range(num_cities)),
        parent_selection_type="tournament",
        K_tournament=scratch.TOURNAMENT_K,
        keep_elitism=scratch.ELITISM,
        keep_parents=-1,
        crossover_type="single_point",
        mutation_type="random",
        mutation_percent_genes=20,
        random_seed=seed,
        suppress_warnings=True,
        on_generation=on_generation,
    )
    ga_instance.run()
    return counts["invalid"], counts["total"]


def generations_to_threshold(history_best, threshold):
    """First 1-based generation where the best tour is at or below the threshold."""
    hits = np.where(np.asarray(history_best) <= threshold)[0]
    return int(hits[0]) + 1 if len(hits) else None


def is_valid_tour(tour, num_cities):
    return sorted(np.asarray(tour, dtype=int).tolist()) == list(range(num_cities))


def summarise(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) if len(values) > 1 else 0.0)


def run_all():
    # ---- fairness checks -------------------------------------------------
    if scratch.HYPERPARAMS != library.HYPERPARAMS:
        raise SystemExit("Hyperparameters differ between the two implementations; comparison would be unfair.")
    points_scratch = scratch.build_instance()
    points_library = library.build_instance()
    if not np.array_equal(points_scratch, points_library):
        raise SystemExit("The two implementations build different city coordinates.")

    dist = scratch.distance_matrix(points_scratch)
    num_cities = scratch.NUM_CITIES

    print(f"Instance: {num_cities} cities, seed {scratch.INSTANCE_SEED} "
          f"(identical in both implementations: yes)")

    ref_tour, ref_length = reference_tour(dist, num_cities)
    threshold = THRESHOLD_FACTOR * ref_length
    print(f"2-opt reference tour length: {ref_length:.2f} "
          f"(best of {REFERENCE_RESTARTS} random starts, seed {REFERENCE_SEED})")
    print(f"Threshold (1.05 x reference): {threshold:.2f}")
    print()

    implementations = [
        ("From scratch", scratch.run_ga),
        ("PyGAD", library.run_ga),
    ]

    records = {name: [] for name, _ in implementations}

    for seed in RUN_SEEDS:
        # Same starting population for both implementations on this seed.
        initial_population = scratch.random_population(np.random.default_rng(seed))
        for name, runner in implementations:
            result = runner(seed=seed, initial_population=initial_population)
            if not is_valid_tour(result["best_tour"], num_cities):
                raise SystemExit(f"{name} returned an invalid tour on seed {seed}")
            records[name].append({
                "seed": seed,
                "best_length": result["best_length"],
                "runtime": result["runtime"],
                "gen_to_threshold": generations_to_threshold(result["history_best"], threshold),
                "history_best": result["history_best"],
                "history_mean": result["history_mean"],
                "best_tour": result["best_tour"],
                "evaluations": result["evaluations"],
            })
        print(f"  seed {seed:2d}: "
              + "  ".join(f"{name} {records[name][-1]['best_length']:7.2f}" for name, _ in implementations))

    # ---- baselines (non-GA methods) --------------------------------------
    ga_budget = int(np.mean([row["evaluations"] for row in records["From scratch"]]))
    baseline_runners = [
        ("Random search", lambda rng: baselines.random_search(dist, ga_budget, rng)),
        ("Nearest neighbour (best of 20 starts)", lambda rng: baselines.nearest_neighbour_best_start(dist)),
        ("2-opt (1 random start)", lambda rng: baselines.two_opt_single(dist, rng)),
        ("Simulated annealing", lambda rng: baselines.simulated_annealing(dist, ga_budget, rng)),
    ]
    baseline_records = {name: [] for name, _ in baseline_runners}
    for seed in RUN_SEEDS:
        for name, runner in baseline_runners:
            rng = np.random.default_rng(seed)
            t0 = time.perf_counter()
            tour, length, evals = runner(rng)
            elapsed = time.perf_counter() - t0
            if not is_valid_tour(tour, num_cities):
                raise SystemExit(f"{name} returned an invalid tour on seed {seed}")
            baseline_records[name].append({"seed": seed, "best_length": float(length),
                                           "runtime": elapsed, "evaluations": evals})
    baseline_stats = {}
    for name, _ in baseline_runners:
        rows = baseline_records[name]
        lengths = [r["best_length"] for r in rows]
        m, sd = summarise(lengths)
        rm, rsd = summarise([r["runtime"] for r in rows])
        baseline_stats[name] = {"mean_length": m, "sd_length": sd, "best_length": min(lengths),
                                "worst_length": max(lengths), "mean_runtime": rm,
                                "evaluations": rows[0]["evaluations"], "lengths": lengths,
                                "at_reference": sum(1 for v in lengths if abs(v - ref_length) < 1e-6)}

    stats = {}
    for name, _ in implementations:
        rows = records[name]
        lengths = [row["best_length"] for row in rows]
        runtimes = [row["runtime"] for row in rows]
        reached = [row["gen_to_threshold"] for row in rows if row["gen_to_threshold"] is not None]
        mean_len, sd_len = summarise(lengths)
        mean_rt, sd_rt = summarise(runtimes)
        mean_gen, sd_gen = summarise(reached) if reached else (float("nan"), float("nan"))
        stats[name] = {
            "mean_length": mean_len,
            "sd_length": sd_len,
            "best_length": min(lengths),
            "worst_length": max(lengths),
            "mean_runtime": mean_rt,
            "sd_runtime": sd_rt,
            "mean_gen": mean_gen,
            "sd_gen": sd_gen,
            "reached": len(reached),
            "evaluations": int(round(np.mean([r["evaluations"] for r in rows]))),
            "lengths": lengths,
            "at_reference": sum(1 for value in lengths if abs(value - ref_length) < 1e-6),
        }

    if scipy_stats is not None:
        first, second = (name for name, _ in implementations)
        t_stat, p_value = scipy_stats.ttest_ind(stats[first]["lengths"], stats[second]["lengths"],
                                                equal_var=False)
        ttest = {"first": first, "second": second, "t": float(t_stat), "p": float(p_value)}
    else:
        ttest = None

    builtin_invalid, builtin_total = check_builtin_operators(dist, num_cities)
    print(f"PyGAD built-in operators: {builtin_invalid} of {builtin_total} individuals after 3 "
          "generations were not valid tours")
    print()

    return {
        "builtin_check": (builtin_invalid, builtin_total),
        "points": points_scratch,
        "dist": dist,
        "ref_length": ref_length,
        "ref_tour": ref_tour,
        "threshold": threshold,
        "records": records,
        "stats": stats,
        "ttest": ttest,
        "baseline_stats": baseline_stats,
        "ga_budget": ga_budget,
        "implementations": implementations,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_table(data):
    header = (f"{'Implementation':<16}{'Final length mean':>20}{'SD':>9}{'Best':>9}"
              f"{'Runtime s':>12}{'SD':>8}{'Gen to thr.':>14}{'Reached':>10}")
    print()
    print(header)
    print("-" * len(header))
    for name, _ in data["implementations"]:
        s = data["stats"][name]
        gen = "n/a" if np.isnan(s["mean_gen"]) else f"{s['mean_gen']:.1f} ± {s['sd_gen']:.1f}"
        print(f"{name:<16}{s['mean_length']:>20.2f}{s['sd_length']:>9.2f}{s['best_length']:>9.2f}"
              f"{s['mean_runtime']:>12.3f}{s['sd_runtime']:>8.3f}{gen:>14}{s['reached']:>7}/10")


def print_baseline_table(data):
    print()
    print(f"{'Method':<40}{'Mean':>9}{'SD':>8}{'Best':>9}{'Worst':>9}{'Time s':>9}{'Evals':>8}")
    rows = [(n, data['stats'][n]) for n, _ in data['implementations']] + list(data['baseline_stats'].items())
    for name, s in rows:
        print(f"{name:<40}{s['mean_length']:>9.2f}{s['sd_length']:>8.2f}{s['best_length']:>9.2f}"
              f"{s['worst_length']:>9.2f}{s['mean_runtime']:>9.3f}{s['evaluations']:>8}")


def write_results_md(data, path):
    stats = data["stats"]
    names = [name for name, _ in data["implementations"]]
    params = scratch.HYPERPARAMS

    lines = []
    lines.append("# GA on the 20-city TSP: from scratch vs PyGAD\n")
    lines.append("All numbers below were produced by `python compare_runs.py` on this machine "
                 "and are copied from the run output, not estimated.\n")
    lines.append("## Setup\n")
    lines.append(f"- Instance: {params['num_cities']} cities, coordinates from seed {params['instance_seed']}, "
                 "identical for both implementations (checked by the script).")
    lines.append("- Both implementations share: "
                 f"population {params['pop_size']}, generations {params['num_generations']}, "
                 f"parents per generation {params['num_parents']}, tournament size {params['tournament_k']}, "
                 f"crossover rate {params['crossover_rate']}, mutation rate {params['mutation_rate']}, "
                 f"elitism {params['elitism']}.")
    lines.append(f"- Each implementation ran {len(RUN_SEEDS)} times, seeds {RUN_SEEDS[0]}-{RUN_SEEDS[-1]}. "
                 "On each seed both implementations started from the same random population.")
    lines.append(f"- Reference tour from 2-opt local search: {data['ref_length']:.2f} "
                 f"({REFERENCE_RESTARTS} random starts, seed {REFERENCE_SEED}). It is a heuristic bound, "
                 "not a proven optimum.")
    lines.append(f"- Threshold used for \"generations to reach\": {THRESHOLD_FACTOR} x reference = "
                 f"{data['threshold']:.2f}.\n")

    lines.append("## Results\n")
    lines.append("| Implementation | Final tour length, mean ± SD | Best of 10 | Worst of 10 | Runtime per run (s), mean ± SD | Generations to threshold, mean ± SD | Runs that reached it |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in names:
        s = stats[name]
        gen = "not reached" if np.isnan(s["mean_gen"]) else f"{s['mean_gen']:.1f} ± {s['sd_gen']:.1f}"
        lines.append(f"| {name} | {s['mean_length']:.2f} ± {s['sd_length']:.2f} | {s['best_length']:.2f} | "
                     f"{s['worst_length']:.2f} | {s['mean_runtime']:.3f} ± {s['sd_runtime']:.3f} | {gen} | "
                     f"{s['reached']}/10 |")
    lines.append("")
    ev0, ev1 = stats[names[0]]["evaluations"], stats[names[1]]["evaluations"]
    lines.append(f"Fitness evaluations per run (counted, not computed from a formula): {names[0]} {ev0}, "
                 f"{names[1]} {ev1}. PyGAD does not recompute the fitness of chromosomes that reach the "
                 f"next generation unchanged, so it makes fewer evaluations ({ev1/ev0:.0%} of the scratch "
                 f"version) and the runtime column is not an equal-work comparison: it is the total "
                 f"time each engine needs to run the same 300 generations.\n")

    lines.append("## Per-run detail\n")
    lines.append("| Seed | " + " | ".join(f"{name} length" for name in names) + " | " +
                 " | ".join(f"{name} gen to threshold" for name in names) + " | " +
                 " | ".join(f"{name} s" for name in names) + " |")
    lines.append("|---|" + "---|" * (3 * len(names)))
    for i, seed in enumerate(RUN_SEEDS):
        cells = [f"{data['records'][name][i]['best_length']:.2f}" for name in names]
        cells += ["not reached" if data['records'][name][i]['gen_to_threshold'] is None
                  else str(data['records'][name][i]['gen_to_threshold']) for name in names]
        cells += [f"{data['records'][name][i]['runtime']:.3f}" for name in names]
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    lines.append("")

    diff = stats[names[0]]["mean_length"] - stats[names[1]]["mean_length"]
    rt_ratio = stats[names[1]]["mean_runtime"] / stats[names[0]]["mean_runtime"]
    lines.append("## What the numbers say\n")
    lines.append(f"- Mean final tour length: {names[0]} {stats[names[0]]['mean_length']:.2f}, "
                 f"{names[1]} {stats[names[1]]['mean_length']:.2f} "
                 f"(difference {abs(diff):.2f}; the shorter mean is "
                 f"{names[1] if diff > 0 else names[0]}).")
    lines.append(f"- Spread across the 10 runs: SD {stats[names[0]]['sd_length']:.2f} vs "
                 f"{stats[names[1]]['sd_length']:.2f}; best run {stats[names[0]]['best_length']:.2f} vs "
                 f"{stats[names[1]]['best_length']:.2f}.")
    lines.append(f"- Runtime per run: {stats[names[0]]['mean_runtime']:.3f} s vs "
                 f"{stats[names[1]]['mean_runtime']:.3f} s ({rt_ratio:.2f}x).")
    lines.append(f"- Runs that ended exactly on the 2-opt reference tour ({data['ref_length']:.2f}): "
                 f"{stats[names[0]]['at_reference']}/10 vs {stats[names[1]]['at_reference']}/10.")
    if data["ttest"] is not None:
        tt = data["ttest"]
        lines.append(f"- Welch t-test on the two sets of final lengths: t = {tt['t']:.2f}, p = {tt['p']:.2f}. "
                     + ("The difference is not statistically significant at the usual 0.05 level."
                        if tt["p"] >= 0.05 else
                        "The difference is statistically significant at the 0.05 level."))
    lines.append("")
    lines.append("## Comparison with non-GA methods\n")
    lines.append(f"Same 10 seeds. Random search and simulated annealing get {data['ga_budget']} tour "
                 "evaluations, the same budget as the from-scratch GA. Nearest neighbour is deterministic "
                 "(best of the 20 possible start cities, so its 10 runs are identical). 2-opt reports 0 "
                 "evaluations because it compares edge swaps rather than whole tours.\n")
    lines.append("| Method | Final tour length, mean ± SD | Best of 10 | Worst of 10 | Runtime per run (s) | Evaluations | Runs on the reference tour |")
    lines.append("|---|---|---|---|---|---|---|")
    table_rows = [(n, stats[n]) for n in names] + list(data["baseline_stats"].items())
    for name, s in table_rows:
        lines.append(f"| {name} | {s['mean_length']:.2f} ± {s['sd_length']:.2f} | {s['best_length']:.2f} | "
                     f"{s['worst_length']:.2f} | {s['mean_runtime']:.4f} | {s['evaluations']} | {s['at_reference']}/10 |")
    lines.append("")
    lines.append("Figure: `methods.png` (final tour length of every method over the 10 seeds).")
    lines.append("")
    builtin_invalid, builtin_total = data["builtin_check"]
    lines.append("Note on the operators: PyGAD's built-in crossover and mutation are written for "
                 "real-valued genes and break a tour (repeated or missing cities), so the PyGAD run "
                 "receives order crossover and swap mutation as custom functions. Selection, elitism, "
                 "the generational loop and the fitness bookkeeping come from PyGAD. The comparison is "
                 "therefore about the engine, not about different operators. Measured on this instance: "
                 f"with PyGAD's own single-point crossover and random mutation, {builtin_invalid} of "
                 f"{builtin_total} individuals after 3 generations were not valid tours "
                 "(reproduced by `check_builtin_operators` in this script).")
    lines.append("")
    lines.append("Figures: `convergence.png` (best and population-mean tour length per generation, "
                 "averaged over the 10 runs) and `routes.png` (best tour found by each implementation).")
    lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def plot_convergence(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    colors = {"From scratch": "#1f77b4", "PyGAD": "#d62728"}
    generations = np.arange(1, scratch.NUM_GENERATIONS + 1)

    for name, _ in data["implementations"]:
        best = np.array([row["history_best"] for row in data["records"][name]])
        mean = np.array([row["history_mean"] for row in data["records"][name]])
        color = colors.get(name, None)
        for ax, series, label in ((axes[0], best, "best"), (axes[1], mean, "population mean")):
            avg = series.mean(axis=0)
            sd = series.std(axis=0)
            ax.plot(generations, avg, color=color, label=name, linewidth=1.6)
            ax.fill_between(generations, avg - sd, avg + sd, color=color, alpha=0.15, linewidth=0)

    axes[0].axhline(data["threshold"], color="grey", linestyle="--", linewidth=1,
                    label=f"threshold {data['threshold']:.1f}")
    axes[0].axhline(data["ref_length"], color="black", linestyle=":", linewidth=1,
                    label=f"2-opt reference {data['ref_length']:.1f}")

    axes[0].set_title("Best tour length per generation (mean of 10 runs)")
    axes[1].set_title("Population mean tour length per generation (mean of 10 runs)")
    for ax in axes:
        ax.set_xlabel("Generation")
        ax.set_ylabel("Tour length")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"TSP with {scratch.NUM_CITIES} cities: from-scratch GA vs PyGAD, identical settings",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_routes(data, path):
    points = data["points"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (name, _) in zip(axes, data["implementations"]):
        rows = data["records"][name]
        best_row = min(rows, key=lambda row: row["best_length"])
        tour = np.asarray(best_row["best_tour"], dtype=int)
        closed = np.append(tour, tour[0])
        ax.plot(points[closed, 0], points[closed, 1], "-o", color="#1f77b4",
                linewidth=1.4, markersize=5)
        ax.plot(points[tour[0], 0], points[tour[0], 1], "s", color="#d62728",
                markersize=8, label="start / end")
        for city, (x, y) in enumerate(points):
            ax.annotate(str(city), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_title(f"{name}: best tour {best_row['best_length']:.2f} (seed {best_row['seed']})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=9)
    best_tours = {}
    for name, _ in data["implementations"]:
        rows = data["records"][name]
        best_tours[name] = min(rows, key=lambda row: row["best_length"])["best_tour"]
    tours = [np.asarray(tour, dtype=int) for tour in best_tours.values()]
    same_route = len(tours) == 2 and np.array_equal(tours[0], tours[1])
    subtitle = (f"Best route found by each implementation ({scratch.NUM_CITIES} cities)"
                + (" - both landed on the same tour" if same_route else ""))
    fig.suptitle(subtitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_methods(data, path):
    labels, values = [], []
    for name, _ in data["implementations"]:
        labels.append(name + " (GA)")
        values.append(data["stats"][name]["lengths"])
    for name, s in data["baseline_stats"].items():
        labels.append(name)
        values.append(s["lengths"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(values, showmeans=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=8)
    ax.axhline(data["ref_length"], color="black", linestyle=":", label=f"2-opt reference {data['ref_length']:.2f}")
    ax.set_ylim(315, 385)
    rs = data["baseline_stats"].get("Random search")
    if rs is not None:
        ax.annotate(f"Random search is off the scale (mean {rs['mean_length']:.0f})",
                    xy=(3, 383), ha="center", fontsize=8)
    ax.set_ylabel("Final tour length (10 seeds)")
    ax.set_title("GA vs non-GA methods on the 20-city TSP (zoomed in)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    started = time.perf_counter()
    data = run_all()
    print_table(data)
    print_baseline_table(data)
    write_results_md(data, os.path.join(HERE, "results.md"))
    plot_convergence(data, os.path.join(HERE, "convergence.png"))
    plot_routes(data, os.path.join(HERE, "routes.png"))
    plot_methods(data, os.path.join(HERE, "methods.png"))
    print()
    print(f"Wrote results.md, convergence.png, routes.png and methods.png in {HERE}")
    print(f"Total comparison time: {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
