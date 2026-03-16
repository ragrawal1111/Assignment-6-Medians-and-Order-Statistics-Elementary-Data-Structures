"""
Assignment 6 – Part 1: Selection Algorithms
============================================
Implements two order-statistic algorithms that find the k-th smallest
element (1-indexed) in an unsorted array:

  1. Median of Medians  – deterministic, worst-case O(n)
  2. Randomized Quickselect – randomized, expected O(n)

Both public interfaces copy the input so the caller's array is never
modified.

Author : (your name)
Course : MSCS-634 Advanced Big Data and Data Mining
Date   : Spring 2026
"""

import random


# ═══════════════════════════════════════════════════════════════════════════
# Internal helpers shared by both algorithms
# ═══════════════════════════════════════════════════════════════════════════

def _insertion_sort(arr, lo, hi):
    """
    Sort arr[lo..hi] in place with insertion sort.

    Used only on groups of ≤ 5 elements, so the constant factor in
    that O(k²) cost is negligible.  For k ≤ 5 it is typically faster
    than the overhead of a recursive sort.
    """
    for i in range(lo + 1, hi + 1):
        key = arr[i]
        j = i - 1
        while j >= lo and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


def _partition_around(arr, lo, hi, pivot_value):
    """
    Lomuto-style partition of arr[lo..hi] so that:
        arr[lo .. p-1]  <  pivot_value
        arr[p]          == pivot_value   (one copy, used as pivot)
        arr[p+1 .. hi]  >= pivot_value

    Finds the first index containing pivot_value, moves it to arr[hi],
    then runs the standard Lomuto loop.

    Returns p – the final resting index of the pivot.

    Time: O(hi − lo + 1)
    """
    # locate first occurrence of pivot_value and send it to the end
    for i in range(lo, hi + 1):
        if arr[i] == pivot_value:
            arr[i], arr[hi] = arr[hi], arr[i]
            break

    pivot = arr[hi]
    store = lo
    for i in range(lo, hi):
        if arr[i] < pivot:
            arr[store], arr[i] = arr[i], arr[store]
            store += 1
    arr[store], arr[hi] = arr[hi], arr[store]
    return store


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Median of Medians  (deterministic worst-case O(n) selection)
# ═══════════════════════════════════════════════════════════════════════════

def _mom_select(arr, lo, hi, k):
    """
    Return the k-th smallest value (1-indexed) in arr[lo..hi].

    Algorithm (Blum–Floyd–Pratt–Rivest–Tarjan, 1973):
      ① Divide arr[lo..hi] into groups of ≤ 5 elements.
      ② Sort each group and collect its median.
      ③ Recursively find M = median of those medians (the pivot).
      ④ Partition arr[lo..hi] around M into three regions:
             left  (< M)  |  M  |  right (≥ M)
      ⑤ Compare k to the rank of M; recurse into the correct region.

    The key guarantee is that M is always between the 30th and 70th
    percentile of arr[lo..hi], so each recursive call on the *data*
    reduces the problem to at most ⌈7n/10⌉ + 6 elements.  Combined
    with the O(n/5) recursive call on the medians, the recurrence
    T(n) ≤ T(n/5) + T(7n/10) + O(n) solves to T(n) = O(n).
    """
    n = hi - lo + 1

    # ── Base case ──────────────────────────────────────────────────
    if n <= 5:
        _insertion_sort(arr, lo, hi)
        return arr[lo + k - 1]

    # ── Step ① & ②: sort each group of 5, collect medians ──────────
    medians = []
    for grp_lo in range(lo, hi + 1, 5):
        grp_hi = min(grp_lo + 4, hi)
        _insertion_sort(arr, grp_lo, grp_hi)
        medians.append(arr[(grp_lo + grp_hi) // 2])   # middle element

    # ── Step ③: pivot = median of medians (recursive call on copy) ──
    m = len(medians)
    pivot_value = _mom_select(medians, 0, m - 1, (m + 1) // 2)

    # ── Step ④: partition the original array around pivot_value ─────
    p = _partition_around(arr, lo, hi, pivot_value)

    # ── Step ⑤: select in the appropriate partition ─────────────────
    rank = p - lo + 1          # 1-based rank of pivot within [lo..hi]
    if k == rank:
        return arr[p]
    elif k < rank:
        return _mom_select(arr, lo, p - 1, k)
    else:
        return _mom_select(arr, p + 1, hi, k - rank)


def select_deterministic(arr, k):
    """
    Return the k-th smallest element of *arr* (1-indexed) using the
    Median of Medians algorithm.

    The input array is **not** modified (an internal copy is used).

    Parameters
    ----------
    arr : list
        Non-empty list of comparable elements.
    k   : int
        1-based rank (k=1 → minimum, k=len(arr) → maximum).

    Returns
    -------
    The k-th smallest value in arr.

    Raises
    ------
    ValueError if arr is empty or k is out of [1, len(arr)].

    Complexity
    ----------
    Time  : O(n) worst case
    Space : O(log n) call stack (each recursive level reduces n by
            a constant factor ≥ 3/10)
    """
    if not arr:
        raise ValueError("Input array must not be empty.")
    if not (1 <= k <= len(arr)):
        raise ValueError(f"k={k} is out of the valid range [1, {len(arr)}].")
    tmp = arr[:]
    return _mom_select(tmp, 0, len(tmp) - 1, k)


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Randomized Quickselect  (expected O(n) selection)
# ═══════════════════════════════════════════════════════════════════════════

def _rand_partition(arr, lo, hi):
    """
    Lomuto partition with a uniformly random pivot chosen from arr[lo..hi].

    After partitioning:
        arr[lo .. p-1]  <  pivot
        arr[p]          == pivot
        arr[p+1 .. hi]  >= pivot

    Returns p.

    Using a random pivot ensures that no adversarial input can force
    worst-case O(n²) behaviour.
    """
    r = random.randint(lo, hi)
    arr[r], arr[hi] = arr[hi], arr[r]        # move random pivot to end
    pivot = arr[hi]
    store = lo
    for i in range(lo, hi):
        if arr[i] < pivot:
            arr[store], arr[i] = arr[i], arr[store]
            store += 1
    arr[store], arr[hi] = arr[hi], arr[store]
    return store


def _rqs_select(arr, lo, hi, k):
    """
    Return the k-th smallest value (1-indexed) in arr[lo..hi] using
    Randomized Quickselect.

    Unlike quicksort, only ONE side of each partition is recursed into,
    giving expected O(n) total work instead of O(n log n).

    Expected recurrence: E[T(n)] ≤ E[T(3n/4)] + O(n) ⟹ T(n) = O(n).
    """
    if lo == hi:
        return arr[lo]
    p    = _rand_partition(arr, lo, hi)
    rank = p - lo + 1
    if k == rank:
        return arr[p]
    elif k < rank:
        return _rqs_select(arr, lo, p - 1, k)
    else:
        return _rqs_select(arr, p + 1, hi, k - rank)


def select_randomized(arr, k):
    """
    Return the k-th smallest element of *arr* (1-indexed) using
    Randomized Quickselect.

    The input array is **not** modified.

    Parameters
    ----------
    arr : list
        Non-empty list of comparable elements.
    k   : int
        1-based rank (k=1 → minimum, k=len(arr) → maximum).

    Returns
    -------
    The k-th smallest value in arr.

    Raises
    ------
    ValueError if arr is empty or k is out of [1, len(arr)].

    Complexity
    ----------
    Time  : O(n) expected,  O(n²) worst case (negligible probability
            with a random pivot)
    Space : O(log n) expected call stack
    """
    if not arr:
        raise ValueError("Input array must not be empty.")
    if not (1 <= k <= len(arr)):
        raise ValueError(f"k={k} is out of the valid range [1, {len(arr)}].")
    tmp = arr[:]
    return _rqs_select(tmp, 0, len(tmp) - 1, k)


# ═══════════════════════════════════════════════════════════════════════════
# Correctness tests
# ═══════════════════════════════════════════════════════════════════════════

def _run_tests():
    """Run a suite of correctness tests comparing both algorithms to sorted()."""
    print("=" * 70)
    print("CORRECTNESS TEST SUITE")
    print("=" * 70)

    rng = random.Random(42)

    cases = [
        ([3, 1, 4, 1, 5, 9, 2, 6],                          3,  "Textbook array,    k=3"),
        ([1, 2, 3, 4, 5],                                    1,  "Sorted asc,        k=1 (min)"),
        ([1, 2, 3, 4, 5],                                    5,  "Sorted asc,        k=5 (max)"),
        ([5, 4, 3, 2, 1],                                    3,  "Reverse sorted,    k=3 (median)"),
        ([7, 7, 7, 7, 7],                                    2,  "All duplicates,    k=2"),
        ([42],                                               1,  "Single element,    k=1"),
        (list(range(100, 0, -1)),                           50,  "n=100 rev-sorted,  k=50"),
        ([rng.randint(0, 999) for _ in range(300)],        150,  "n=300 random,      k=150"),
        ([rng.randint(0, 9)   for _ in range(200)],         77,  "n=200 heavy-dup,  k=77"),
    ]

    passed = 0
    for arr, k, desc in cases:
        expected = sorted(arr)[k - 1]
        det  = select_deterministic(arr, k)
        rand = select_randomized(arr, k)
        ok   = (det == expected == rand)
        passed += int(ok)
        tag  = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {desc:45s} expected={expected:5}  det={det:5}  rand={rand:5}")

    print(f"\n  Result: {passed}/{len(cases)} tests passed.")
    print()


if __name__ == "__main__":
    random.seed(0)
    _run_tests()

    # ── quick demonstration ──────────────────────────────────────────
    print("=" * 70)
    print("DEMO — all order statistics of a small array")
    print("=" * 70)
    demo = [12, 3, 5, 7, 4, 19, 26, 1, 8]
    s    = sorted(demo)
    print(f"Array  : {demo}")
    print(f"Sorted : {s}")
    print()
    print(f"  {'k':>3}  {'Deterministic':>15}  {'Randomized':>12}  {'Sorted check':>14}")
    print("  " + "-" * 48)
    for k in range(1, len(demo) + 1):
        d = select_deterministic(demo, k)
        r = select_randomized(demo, k)
        print(f"  {k:>3}  {d:>15}  {r:>12}  {s[k-1]:>14}")
