# GA on the 20-city TSP: from scratch vs PyGAD

All numbers below were produced by `python compare_runs.py` on this machine and are copied from the run output, not estimated.

## Setup

- Instance: 20 cities, coordinates from seed 20261213, identical for both implementations (checked by the script).
- Both implementations share: population 100, generations 300, parents per generation 50, tournament size 3, crossover rate 0.9, mutation rate 0.5, elitism 2.
- Each implementation ran 10 times, seeds 1-10. On each seed both implementations started from the same random population.
- Reference tour from 2-opt local search: 322.48 (200 random starts, seed 7). It is a heuristic bound, not a proven optimum.
- Threshold used for "generations to reach": 1.05 x reference = 338.60.

## Results

| Implementation | Final tour length, mean ± SD | Best of 10 | Worst of 10 | Runtime per run (s), mean ± SD | Generations to threshold, mean ± SD | Runs that reached it |
|---|---|---|---|---|---|---|
| From scratch | 327.04 ± 4.81 | 322.48 | 331.83 | 2.936 ± 0.369 | 111.0 ± 57.4 | 10/10 |
| PyGAD | 325.17 ± 4.34 | 322.48 | 331.83 | 3.481 ± 0.265 | 102.3 ± 63.1 | 10/10 |

Fitness evaluations per run (counted, not computed from a formula): From scratch 30100, PyGAD 23319. PyGAD does not recompute the fitness of chromosomes that reach the next generation unchanged, so it makes fewer evaluations (77% of the scratch version) and the runtime column is not an equal-work comparison: it is the total time each engine needs to run the same 300 generations.

## Per-run detail

| Seed | From scratch length | PyGAD length | From scratch gen to threshold | PyGAD gen to threshold | From scratch s | PyGAD s |
|---|---|---|---|---|---|---|
| 1 | 322.48 | 322.48 | 55 | 65 | 2.992 | 3.827 |
| 2 | 322.48 | 331.26 | 70 | 77 | 3.903 | 4.041 |
| 3 | 331.27 | 322.48 | 194 | 102 | 2.680 | 3.219 |
| 4 | 322.48 | 331.83 | 75 | 45 | 2.699 | 3.324 |
| 5 | 331.83 | 331.27 | 122 | 241 | 2.678 | 3.269 |
| 6 | 331.26 | 322.48 | 143 | 147 | 2.755 | 3.434 |
| 7 | 331.83 | 322.48 | 213 | 72 | 2.896 | 3.368 |
| 8 | 322.48 | 322.48 | 94 | 161 | 2.960 | 3.403 |
| 9 | 322.48 | 322.48 | 42 | 76 | 2.726 | 3.599 |
| 10 | 331.83 | 322.48 | 102 | 37 | 3.068 | 3.321 |

## What the numbers say

- Mean final tour length: From scratch 327.04, PyGAD 325.17 (difference 1.87; the shorter mean is PyGAD).
- Spread across the 10 runs: SD 4.81 vs 4.34; best run 322.48 vs 322.48.
- Runtime per run: 2.936 s vs 3.481 s (1.19x).
- Runs that ended exactly on the 2-opt reference tour (322.48): 5/10 vs 7/10.
- Welch t-test on the two sets of final lengths: t = 0.91, p = 0.37. The difference is not statistically significant at the usual 0.05 level.

## Comparison with non-GA methods

Same 10 seeds. Random search and simulated annealing get 30100 tour evaluations, the same budget as the from-scratch GA. Nearest neighbour is deterministic (best of the 20 possible start cities, so its 10 runs are identical). 2-opt reports 0 evaluations because it compares edge swaps rather than whole tours.

| Method | Final tour length, mean ± SD | Best of 10 | Worst of 10 | Runtime per run (s) | Evaluations | Runs on the reference tour |
|---|---|---|---|---|---|---|
| From scratch | 327.04 ± 4.81 | 322.48 | 331.83 | 2.9357 | 30100 | 5/10 |
| PyGAD | 325.17 ± 4.34 | 322.48 | 331.83 | 3.4807 | 23319 | 7/10 |
| Random search | 583.53 ± 19.23 | 561.05 | 612.63 | 0.9239 | 30100 | 0/10 |
| Nearest neighbour (best of 20 starts) | 342.69 ± 0.00 | 342.69 | 342.69 | 0.0024 | 20 | 0/10 |
| 2-opt (1 random start) | 334.45 ± 14.48 | 322.48 | 373.96 | 0.0013 | 0 | 2/10 |
| Simulated annealing | 322.48 ± 0.00 | 322.48 | 322.48 | 1.8938 | 30100 | 10/10 |

Figure: `methods.png` (final tour length of every method over the 10 seeds).

Note on the operators: PyGAD's built-in crossover and mutation are written for real-valued genes and break a tour (repeated or missing cities), so the PyGAD run receives order crossover and swap mutation as custom functions. Selection, elitism, the generational loop and the fitness bookkeeping come from PyGAD. The comparison is therefore about the engine, not about different operators. Measured on this instance: with PyGAD's own single-point crossover and random mutation, 298 of 300 individuals after 3 generations were not valid tours (reproduced by `check_builtin_operators` in this script).

Figures: `convergence.png` (best and population-mean tour length per generation, averaged over the 10 runs) and `routes.png` (best tour found by each implementation).
