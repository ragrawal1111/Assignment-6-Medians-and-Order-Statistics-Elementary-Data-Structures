# Assignment 6: Medians and Order Statistics & Elementary Data Structures

**Course:** MSCS-634 – Advanced Big Data and Data Mining  
**Semester:** Spring 2026

---

## Repository Contents

| File | Description |
|------|-------------|
| `part1_selection_algorithms.py` | Median of Medians & Randomized Quickselect implementations + correctness tests |
| `part1_empirical_analysis.py` | Benchmark script: wall-clock comparison across 5 distributions × 6 sizes |
| `part2_data_structures.py` | DynamicArray, Matrix, Stack, Queue, SinglyLinkedList, RootedTree + tests |
| `report.md` | Full written report with complexity analysis and empirical results |
| `README.md` | This file |

---

## Requirements

- **Python 3.10 or later** (uses `list | None` type-union syntax in docstrings)  
- No external packages required — pure Python standard library only.

---

## How to Run

### 1 – Part 1: Correctness tests

```bash
python part1_selection_algorithms.py
```

Expected output: 9/9 PASS results followed by a demo table showing all order statistics of a small array.

### 2 – Part 1: Empirical analysis

```bash
python part1_empirical_analysis.py
```

Runs 7 trials per (algorithm, distribution, size) combination across:

- **Distributions:** random, sorted ascending, sorted descending, nearly sorted, heavy duplicates  
- **Sizes:** n = 100, 500, 1 000, 5 000, 10 000, 50 000  

Prints formatted timing tables and a scaling analysis.  
Runtime: approximately 2–4 minutes on a modern laptop.

### 3 – Part 2: Data structure tests

```bash
python part2_data_structures.py
```

Exercises all data structure implementations:  
DynamicArray → Matrix → Stack (+ bracket checker) → Queue → SinglyLinkedList → RootedTree.

---

## Summary of Findings

### Part 1 – Selection Algorithms

Both the **Median of Medians** (MoM) and **Randomized Quickselect** (RQS) achieve **O(n)** selection.

| Aspect | Median of Medians | Randomized Quickselect |
|--------|-------------------|----------------------|
| Worst-case | **O(n)** guaranteed | O(n²) — negligible probability |
| Expected | O(n) | **O(n)** |
| Space | O(log n) | O(log n) |
| Practical speed | Slower (~4–7× constant overhead) | **Faster** |
| Best use case | Adversarial / real-time guarantees | General-purpose |

**Empirical result:** RQS is consistently 3–7× faster than MoM across all five tested distributions, due to MoM's overhead of sorting groups and making an extra recursive call on ⌈n/5⌉ medians at every level.  Both algorithms scale linearly with input size, confirming the O(n) theoretical analysis.

### Part 2 – Elementary Data Structures

| Structure | Key strength | Key limitation |
|-----------|-------------|---------------|
| DynamicArray | O(1) random access, O(1) amortised append | O(n) insert/delete in the middle |
| Matrix | O(1) element access, clean linear-algebra API | Dense storage wastes space for sparse matrices |
| Stack (array) | O(1) amortised push/pop, cache-friendly | No O(1) access to elements below the top |
| Queue (circ. buffer) | O(1) amortised enqueue/dequeue, cache-friendly | Fixed-type circular buffer; resize copies all elements |
| SinglyLinkedList | O(1) front insert/delete, no pre-allocated size | O(n) back delete, high pointer overhead, cache-unfriendly |
| RootedTree (LC-RS) | Supports arbitrary branching factor in O(n) space | O(n) to find a node; not sorted by default |

---

## Design Choices

- **No external libraries.** All data structure implementations build from Python's built-in list as the only primitive, demonstrating the logic without hiding it behind `collections.deque` or numpy.  
- **Defensive public interfaces.** Each public function (`select_deterministic`, `select_randomized`, and class methods) validates inputs and raises descriptive exceptions.  
- **Internal copies.** Both selection public wrappers copy the input array so the caller's data is never modified.  
- **Tail pointer in SinglyLinkedList.** Maintains O(1) `insert_back` without sacrificing the simplicity of a singly linked structure.  
- **Left-child / right-sibling tree.** Chosen because it uses O(n) total space regardless of branching factor, and naturally maps to a binary-tree traversal pattern.
