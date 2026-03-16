"""
Assignment 6 – Part 1: Empirical Analysis of Selection Algorithms
==================================================================
Benchmarks Median of Medians vs Randomized Quickselect across five
input distributions and six problem sizes, reporting mean wall-clock
times and their ratio.

Run from the project root:
    python part1_empirical_analysis.py

Author : (your name)
Course : MSCS-634 Advanced Big Data and Data Mining
Date   : Spring 2026
"""

import sys
import time
import random
import statistics

# Increase recursion limit as a safety margin for large randomised inputs
sys.setrecursionlimit(50_000)

from part1_selection_algorithms import select_deterministic, select_randomized


# ═══════════════════════════════════════════════════════════════════════════
# Input generators
# ═══════════════════════════════════════════════════════════════════════════

def generate_input(size: int, distribution: str) -> list:
    """
    Build a list of *size* integers matching the requested distribution.

    Distributions
    -------------
    'random'        — uniform random integers in [0, 10·size)
    'sorted'        — 0, 1, 2, …, size-1
    'reverse_sorted'— size-1, size-2, …, 0
    'nearly_sorted' — sorted with ≈5 % of positions randomly swapped
    'duplicates'    — values drawn from a small alphabet (size // 10 + 1)
    """
    if distribution == "random":
        return random.sample(range(size * 10), size)
    if distribution == "sorted":
        return list(range(size))
    if distribution == "reverse_sorted":
        return list(range(size - 1, -1, -1))
    if distribution == "nearly_sorted":
        arr = list(range(size))
        swaps = max(1, size // 20)
        for _ in range(swaps):
            i, j = random.randrange(size), random.randrange(size)
            arr[i], arr[j] = arr[j], arr[i]
        return arr
    if distribution == "duplicates":
        alphabet = max(2, size // 10)
        return [random.randint(0, alphabet) for _ in range(size)]
    raise ValueError(f"Unknown distribution: {distribution!r}")


# ═══════════════════════════════════════════════════════════════════════════
# Benchmarking helper
# ═══════════════════════════════════════════════════════════════════════════

def benchmark(func, arr: list, k: int, trials: int = 7):
    """
    Time *func(arr, k)* over *trials* independent runs.

    Each run receives a fresh copy of *arr* so copying overhead is
    excluded from the measured time.

    Returns
    -------
    (mean_seconds, stdev_seconds)
    """
    times = []
    for _ in range(trials):
        copy = arr[:]
        t0 = time.perf_counter()
        func(copy, k)
        times.append(time.perf_counter() - t0)
    return statistics.mean(times), (statistics.stdev(times) if len(times) > 1 else 0.0)


# ═══════════════════════════════════════════════════════════════════════════
# Main comparison
# ═══════════════════════════════════════════════════════════════════════════

SIZES         = [100, 500, 1_000, 5_000, 10_000, 50_000]
DISTRIBUTIONS = [
    ("random",         "Random"),
    ("sorted",         "Sorted (ascending)"),
    ("reverse_sorted", "Sorted (descending)"),
    ("nearly_sorted",  "Nearly sorted"),
    ("duplicates",     "Heavy duplicates"),
]
TRIALS = 7


def run_empirical_analysis() -> dict:
    """
    Execute the full benchmark matrix and print formatted tables.

    Returns a nested dict results[dist_key][size] = (det_ms, rand_ms).
    """
    results: dict = {key: {} for key, _ in DISTRIBUTIONS}

    for dist_key, dist_label in DISTRIBUTIONS:
        print()
        print("━" * 82)
        print(f"  Distribution: {dist_label}")
        print("━" * 82)
        print(f"  {'n':>7}  {'MoM (ms)':>10}  {'±':>7}  {'RQS (ms)':>10}  {'±':>7}  {'Ratio MoM/RQS':>14}")
        print(f"  {'─'*7}  {'─'*10}  {'─'*7}  {'─'*10}  {'─'*7}  {'─'*14}")

        for size in SIZES:
            arr = generate_input(size, dist_key)
            k   = size // 2        # median element — fair mid-point for both

            det_mean,  det_std  = benchmark(select_deterministic, arr, k, TRIALS)
            rand_mean, rand_std = benchmark(select_randomized,    arr, k, TRIALS)

            det_ms  = det_mean  * 1_000
            det_s   = det_std   * 1_000
            rand_ms = rand_mean * 1_000
            rand_s  = rand_std  * 1_000
            ratio   = det_ms / rand_ms if rand_ms > 0 else float("inf")

            results[dist_key][size] = (det_ms, rand_ms)

            print(
                f"  {size:>7,}  {det_ms:>10.4f}  {det_s:>7.4f}"
                f"  {rand_ms:>10.4f}  {rand_s:>7.4f}  {ratio:>14.2f}x"
            )

    return results


def print_summary(results: dict) -> None:
    """Summarise the average MoM/RQS ratio per distribution."""
    print()
    print("━" * 60)
    print("  SUMMARY — Average ratio (Median-of-Medians / Quickselect)")
    print("━" * 60)
    print(f"  {'Distribution':<28}  {'Avg ratio':>10}  {'Verdict':>20}")
    print(f"  {'─'*28}  {'─'*10}  {'─'*20}")
    for dist_key, dist_label in DISTRIBUTIONS:
        data    = results[dist_key]
        ratios  = [d / r for (d, r) in data.values() if r > 0]
        avg     = statistics.mean(ratios) if ratios else float("nan")
        verdict = "RQS faster" if avg > 1 else "MoM faster"
        print(f"  {dist_label:<28}  {avg:>10.2f}x  {verdict:>20}")
    print()


def print_scaling(results: dict) -> None:
    """
    Show how each algorithm's run-time scales relative to the smallest
    tested input (n=100) for the 'random' and 'sorted' distributions.
    O(n) would appear as a linear multiplier equal to n / 100.
    """
    print("━" * 60)
    print("  SCALING TABLE — time relative to n=100 run")
    print("  (Perfect O(n) ⟹ column equals n / 100)")
    print("━" * 60)

    for dist_key in ("random", "sorted"):
        label    = dict(DISTRIBUTIONS)[dist_key]
        data     = results[dist_key]
        base_det  = data[100][0] or 1e-12
        base_rand = data[100][1] or 1e-12
        print(f"\n  {label}:")
        print(f"  {'n':>7}  {'MoM scale':>12}  {'RQS scale':>12}  {'n/100':>10}")
        print(f"  {'─'*7}  {'─'*12}  {'─'*12}  {'─'*10}")
        for size, (d, r) in data.items():
            print(
                f"  {size:>7,}  {d/base_det:>12.2f}  {r/base_rand:>12.2f}  {size/100:>10.2f}"
            )
    print()


if __name__ == "__main__":
    random.seed(2026)
    print("=" * 82)
    print("  Empirical Analysis: Median of Medians vs Randomized Quickselect")
    print(f"  Trials per configuration: {TRIALS}   |   k = n//2 (median)")
    print("=" * 82)

    results = run_empirical_analysis()
    print_summary(results)
    print_scaling(results)
