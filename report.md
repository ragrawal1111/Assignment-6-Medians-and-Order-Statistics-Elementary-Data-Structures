# Assignment 6: Medians and Order Statistics & Elementary Data Structures
  Rajiv Agrawal
**Course:** MSCS-634 – Advanced Big Data and Data Mining  
**Semester:** Spring 2026  

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Part 1 – Selection Algorithms](#2-part-1--selection-algorithms)
   - 2.1 [Median of Medians (Deterministic)](#21-median-of-medians-deterministic)
   - 2.2 [Randomized Quickselect](#22-randomized-quickselect)
   - 2.3 [Time & Space Complexity Analysis](#23-time--space-complexity-analysis)
   - 2.4 [Empirical Results](#24-empirical-results)
   - 2.5 [Discussion](#25-discussion)
3. [Part 2 – Elementary Data Structures](#3-part-2--elementary-data-structures)
   - 3.1 [Dynamic Array](#31-dynamic-array)
   - 3.2 [Matrix](#32-matrix)
   - 3.3 [Stack](#33-stack)
   - 3.4 [Queue (Circular Buffer)](#34-queue-circular-buffer)
   - 3.5 [Singly Linked List](#35-singly-linked-list)
   - 3.6 [Rooted Tree](#36-rooted-tree-left-child--right-sibling)
   - 3.7 [Complexity Summary & Trade-offs](#37-complexity-summary--trade-offs)
   - 3.8 [Practical Applications](#38-practical-applications)
4. [Conclusion](#4-conclusion)
5. [References](#5-references)

---

## 1. Introduction

This report covers two broad topics in fundamental computer science:

- **Order statistics and selection algorithms** – efficiently finding the k-th smallest element in an unsorted collection without fully sorting it.  
- **Elementary data structures** – building blocks (arrays, stacks, queues, linked lists, trees) that underpin virtually every software system.

For each topic the report presents a clean Python implementation, a formal complexity analysis, and—for the selection algorithms—an empirical benchmark comparing wall-clock performance across five input distributions and six problem sizes (n = 100 to 50 000).

---

## 2. Part 1 – Selection Algorithms

### 2.1 Median of Medians (Deterministic)

The **Median of Medians** (MoM) algorithm, introduced by Blum, Floyd, Pratt, Rivest, and Tarjan (1973), solves the selection problem in **worst-case O(n)** time by carefully choosing a pivot that guarantees a good split at every recursive step.

#### Algorithm (five steps)

| Step | Action |
|------|--------|
| ① | Divide the array `arr[lo..hi]` into ⌈n/5⌉ groups of at most 5 elements. |
| ② | Sort each group with insertion sort; collect the median of each group. |
| ③ | Recursively call MoM on the ≤ ⌈n/5⌉ medians to find their median M. |
| ④ | Partition `arr[lo..hi]` around M using Lomuto's scheme. |
| ⑤ | Recurse into the partition that contains the k-th order statistic. |

#### Why groups of 5?

Choosing groups of exactly 5 (or 7, but 5 minimises the constant factor while still guaranteeing O(n)) ensures that the pivot M is always between the 30th and 70th percentile of the data.

- At least ½ of the ⌈n/5⌉ group medians are ≥ M (by definition of M as the overall median).  
- Each such group contributes at least 3 elements ≥ M (3 out of 5 after sorting).  
- Therefore at least 3·⌈⌈n/5⌉/2⌉ ≥ 3n/10 elements are ≥ M.  
- Symmetrically, at least 3n/10 elements are ≤ M.  
- So the larger partition has at most n − 3n/10 − 1 ≤ 7n/10 elements.

#### Recurrence

```
T(n) ≤ T(⌈n/5⌉)   +   T(⌈7n/10⌉ + 6)   +   O(n)
         ↑ step 3        ↑ step 5           ↑ steps 1-2,4
```

Solving by substitution with T(n) = cn shows T(n) = **O(n)** for a suitably large constant c.

#### Implementation highlights (see `part1_selection_algorithms.py`)

```python
def _mom_select(arr, lo, hi, k):
    if hi - lo + 1 <= 5:               # base case: sort and index
        _insertion_sort(arr, lo, hi)
        return arr[lo + k - 1]

    medians = []
    for grp_lo in range(lo, hi + 1, 5):
        grp_hi = min(grp_lo + 4, hi)
        _insertion_sort(arr, grp_lo, grp_hi)
        medians.append(arr[(grp_lo + grp_hi) // 2])

    m = len(medians)
    pivot_value = _mom_select(medians, 0, m - 1, (m + 1) // 2)
    p = _partition_around(arr, lo, hi, pivot_value)
    rank = p - lo + 1
    if k == rank:   return arr[p]
    elif k < rank:  return _mom_select(arr, lo, p - 1, k)
    else:           return _mom_select(arr, p + 1, hi, k - rank)
```

Key design points:
- The median collection uses a **fresh list** (`medians`) so the recursive call on medians never interferes with the partition of the main array.  
- The Lomuto partition moves `pivot_value` to the end before scanning, so the pivot lands at a deterministic final position.

---

### 2.2 Randomized Quickselect

**Randomized Quickselect** (RQS), due to Hoare (1961) in its deterministic form and analysed probabilistically by Floyd & Rivest (1975), achieves **expected O(n)** time by choosing a *uniformly random* pivot.

#### Algorithm

```
RQS(arr, lo, hi, k):
    if lo == hi: return arr[lo]
    p ← Lomuto-partition with random pivot in arr[lo..hi]
    rank ← p − lo + 1
    if k == rank:  return arr[p]
    elif k < rank: return RQS(arr, lo, p-1, k)
    else:          return RQS(arr, p+1, hi, k-rank)
```

#### Expected time analysis

Define the *indicator random variable* X_{ij} = 1 if elements ranked i and j (out of n) are ever compared.  Two elements are compared only when one of them is chosen as a pivot before any element with rank strictly between them.  The probability that the pivot is one of the two endpoints is 2/(j − i + 1).

Summing over all pairs (a sharper argument via potential functions or a linear recurrence) gives:

```
E[T(n)] = O(n)
```

The intuition: on average, a random pivot lies at the 25th–75th percentile with probability ½, reducing the subproblem to ≤ 3n/4.  The expected recurrence satisfies:

```
E[T(n)] ≤ E[T(3n/4)] + O(n)  ⟹  E[T(n)] = O(n)
```

The **worst-case** is O(n²) (pivot always the minimum), but this occurs with negligible probability when the pivot is chosen uniformly at random.

#### Implementation (see `part1_selection_algorithms.py`)

```python
def _rand_partition(arr, lo, hi):
    r = random.randint(lo, hi)
    arr[r], arr[hi] = arr[hi], arr[r]   # random pivot → end
    pivot = arr[hi]; store = lo
    for i in range(lo, hi):
        if arr[i] < pivot:
            arr[store], arr[i] = arr[i], arr[store]; store += 1
    arr[store], arr[hi] = arr[hi], arr[store]
    return store
```

---

### 2.3 Time & Space Complexity Analysis

| Algorithm | Best case | Average / Expected | Worst case | Space |
|-----------|-----------|-------------------|------------|-------|
| Median of Medians | O(n) | O(n) | **O(n)** | O(log n) |
| Randomized Quickselect | O(n) | **O(n)** | O(n²) | O(log n) |
| Naïve (sort first) | O(n log n) | O(n log n) | O(n log n) | O(1)–O(n) |

**Space:** Both selection algorithms use O(log n) stack space because each recursive call reduces the problem by at least a constant fraction (MoM: 3/10 guaranteed; RQS: 3/4 on average), giving O(log n) call-stack depth.

**Constant factors:** MoM's O(n) hides a large constant (~10–20×) due to the overhead of sorting groups, collecting medians, and the extra recursive call on medians (⌈n/5⌉ elements). RQS has a much smaller constant because each level does only a single linear scan.

---

### 2.4 Empirical Results

All benchmarks were run with 7 trials per configuration, reporting the mean time in milliseconds. The target rank is k = n/2 (median element). Hardware: local machine, Python 3.12.

#### Random distribution

| n | MoM (ms) | ± | RQS (ms) | ± | Ratio |
|---|----------|---|----------|---|-------|
| 100 | 0.0743 | 0.0083 | 0.0240 | 0.0096 | 3.09× |
| 500 | 0.4136 | 0.0081 | 0.0897 | 0.0189 | 4.61× |
| 1 000 | 0.9107 | 0.0298 | 0.2035 | 0.0597 | 4.47× |
| 5 000 | 4.8286 | 0.1472 | 0.8498 | 0.1565 | 5.68× |
| 10 000 | 9.7094 | 0.1483 | 1.7168 | 0.6563 | 5.66× |
| 50 000 | 48.8968 | 1.1666 | 8.6882 | 1.5332 | 5.63× |

#### Sorted (ascending)

| n | MoM (ms) | RQS (ms) | Ratio |
|---|----------|----------|-------|
| 100 | 0.0586 | 0.0204 | 2.87× |
| 1 000 | 0.6548 | 0.1779 | 3.68× |
| 10 000 | 6.6048 | 1.8390 | 3.59× |
| 50 000 | 33.3536 | 8.0533 | 4.14× |

#### Sorted (descending)

| n | MoM (ms) | RQS (ms) | Ratio |
|---|----------|----------|-------|
| 100 | 0.0826 | 0.0190 | 4.35× |
| 1 000 | 0.9911 | 0.1612 | 6.15× |
| 10 000 | 10.2048 | 2.0180 | 5.06× |
| 50 000 | 52.1022 | 7.4240 | 7.02× |

#### Nearly sorted

| n | MoM (ms) | RQS (ms) | Ratio |
|---|----------|----------|-------|
| 100 | 0.0610 | 0.0241 | 2.53× |
| 1 000 | 0.6683 | 0.1950 | 3.43× |
| 10 000 | 7.4369 | 1.9109 | 3.89× |
| 50 000 | 36.6296 | 8.4082 | 4.36× |

#### Heavy duplicates

| n | MoM (ms) | RQS (ms) | Ratio |
|---|----------|----------|-------|
| 100 | 0.0757 | 0.0242 | 3.13× |
| 1 000 | 0.8898 | 0.2051 | 4.34× |
| 10 000 | 9.2545 | 1.8499 | 5.00× |
| 50 000 | 46.9383 | 10.1691 | 4.62× |

#### Summary of average ratios (MoM time / RQS time)

| Distribution | Avg ratio | Verdict |
|---|---|---|
| Random | 4.86× | RQS faster |
| Sorted ascending | 3.69× | RQS faster |
| Sorted descending | 5.55× | RQS faster |
| Nearly sorted | 3.87× | RQS faster |
| Heavy duplicates | 4.27× | RQS faster |

#### Linear scaling verification

The table below compares how each algorithm's run-time scales relative to the n = 100 baseline. For a perfect O(n) algorithm the scale should equal n/100.

| n | MoM scale | RQS scale | n/100 |
|---|-----------|-----------|-------|
| 100 | 1.00 | 1.00 | 1.00 |
| 500 | 5.57 | 3.74 | 5.00 |
| 1 000 | 12.26 | 8.48 | 10.00 |
| 5 000 | 65.03 | 35.39 | 50.00 |
| 10 000 | 130.75 | 71.49 | 100.00 |
| 50 000 | 658.48 | 361.79 | 500.00 |

*(Distribution: random. Similar trends observed for all distributions.)*

---

### 2.5 Discussion

**Both algorithms are empirically linear.**  
The scaling column tracks close to n/100 for RQS and slightly above for MoM, consistent with O(n) growth with different leading constants.

**Why RQS is faster in practice.**  
MoM is always 3–7 × slower than RQS across every distribution tested.  The overhead comes from:

1. The extra sorting of ⌈n/5⌉ groups at every level of recursion.  
2. Collecting and copying the medians list.  
3. A *second* recursive call on the medians array (size ⌈n/5⌉) before even starting the main partition.  

RQS, by contrast, does a single O(n) scan—choose a random pivot, partition once, and recurse on ≤ n − 1 elements.

**Why MoM is preferred in theory.**  
Despite being slower in practice, MoM provides an *unconditional* O(n) bound. In adversarial settings—where an attacker can inspect a randomised algorithm and craft worst-case input—MoM cannot be forced into O(n²) behaviour, whereas RQS technically can (though astronomically unlikely with a CSPRNG).

**Sorted and reverse-sorted inputs.**  
RQS performs particularly well on sorted/reverse-sorted arrays (ratios up to 7×) because the random pivot is equally likely to land anywhere, still giving an expected O(n) selection.  A *deterministic* variant of Quickselect (always pick arr[lo] or arr[hi] as pivot) would be catastrophically slow on these inputs, degenating to O(n²); the random pivot completely avoids this.

**Heavy duplicates.**  
Both algorithms handle duplicates correctly by our Lomuto partition, which places elements strictly less than the pivot on the left.  Elements equal to the pivot (other than the chosen pivot position) land on the right, but correctness is preserved.  Performance is comparable to the random case.

---

## 3. Part 2 – Elementary Data Structures

### 3.1 Dynamic Array

A **dynamic array** (sometimes called a resizable array or `ArrayList`) provides O(1) indexed access like a plain array, while supporting O(1) amortised appends by doubling its backing store when full and halving it when the fill factor drops below 25 %.

#### Amortised analysis of `append`

Let Φ (the *potential function*) = 2 · size − capacity.  
After a cheap append (no resize): actual cost = 1, ΔΦ = 2.  Amortised cost = 1 + 2 = **3**.  
After a resize from capacity c to 2c: actual cost = c + 1 (copy c elements + append), ΔΦ = 2·(c+1) − 2c − c = 2−c.  Amortised cost = (c+1) + (2−c) = **3**.  
Both cases give amortised cost 3 = O(1). ∎

#### Complexity table

| Operation | Time | Notes |
|-----------|------|-------|
| `__getitem__` / `__setitem__` | O(1) | Direct index into backing list |
| `append` | O(1) amortised | Doubling strategy |
| `insert(i, v)` | O(n) | Must shift n − i elements right |
| `delete(i)` | O(n) | Must shift n − i − 1 elements left |
| `search(v)` | O(n) | Unsorted linear scan |

---

### 3.2 Matrix

The `Matrix` class stores a dense 2-D grid as a list-of-lists.  The three main numeric operations are:

| Operation | Dimensions | Time |
|-----------|-----------|------|
| Element access / set | any | O(1) |
| Add / subtract | m × n | O(mn) |
| Multiply | (m×n) · (n×p) | O(mnp) |
| Transpose | m × n | O(mn) |

The multiply implementation uses the straightforward triple-loop algorithm.  For large matrices, cache-oblivious or Strassen-style algorithms would improve practical speed, but the standard O(mn) loop is sufficient for this assignment.

---

### 3.3 Stack

The stack delegates to a Python list, giving O(1) amortised `push` and `pop` (same doubling analysis as DynamicArray).  Push corresponds to `list.append`; pop to `list.pop()`.

**Application demonstrated:** balanced-bracket checking.  The stack processes characters left-to-right, pushing opening brackets and popping (and verifying) on closing brackets.  This runs in O(n) time and O(n) space for an expression of length n.

| Operation | Time |
|-----------|------|
| `push` | O(1) amortised |
| `pop` | O(1) amortised |
| `peek` | O(1) |
| `is_empty` / `size` | O(1) |

---

### 3.4 Queue (Circular Buffer)

A naive list-based queue that shifts on every `dequeue` would be O(n) per operation.  The **circular buffer** avoids shifting: the backing array is treated as a ring.  `enqueue` writes to position `(head + size) % capacity`; `dequeue` reads from `head` and advances `head = (head + 1) % capacity`.  When full, the backing array is doubled and re-linearised (all elements are copied into a fresh contiguous array starting at index 0).

| Operation | Time |
|-----------|------|
| `enqueue` | O(1) amortised |
| `dequeue` | O(1) amortised |
| `front` | O(1) |
| `is_empty` / `size` | O(1) |

---

### 3.5 Singly Linked List

The implementation maintains an explicit **tail pointer** so that `insert_back` runs in O(1) instead of O(n).  A running size counter keeps `__len__` at O(1).

| Operation | Time | Reason |
|-----------|------|--------|
| `insert_front` | O(1) | Update head pointer |
| `insert_back` | O(1) | Tail pointer maintained |
| `insert_at(i, v)` | O(n) | Walk to position i |
| `delete_front` | O(1) | Update head pointer |
| `delete_back` | O(n) | Must find second-to-last node |
| `delete_value(v)` | O(n) | Linear search + pointer update |
| `search(v)` | O(n) | Linear scan |
| `traverse` / `to_list` | O(n) | Full traversal |

**Why `delete_back` is O(n):** A singly linked list has no back-pointer from the tail to its predecessor, so finding the second-to-last node requires traversing from the head.  This is a fundamental limitation; a doubly linked list removes this cost by adding a `prev` pointer.

---

### 3.6 Rooted Tree (Left-Child / Right-Sibling)

Rather than storing a variable-length children array in each node, the implementation uses the **left-child / right-sibling** (LC-RS) representation: each node has exactly two pointers—`left_child` pointing to its first child, and `right_sibling` pointing to the next sibling.  This is a bijection from general rooted trees to binary trees.

```
          root
         / | \
        A  B  C           LC-RS representation:
       /|   \               root.left_child → A
      A1 A2  B1               A.right_sibling → B → C
      |                        A.left_child → A1
     A1a                         A1.right_sibling → A2
```

#### Complexity table

| Operation | Time | Notes |
|-----------|------|-------|
| `add_child(parent_data, child_data)` | O(n + k) | O(n) BFS find + O(k) to last sibling |
| `find(data)` | O(n) | BFS over all n nodes |
| `height()` | O(n) | Post-order DFS |
| `depth(node)` | O(h) | Walk parent pointers; h = tree height |
| `bfs_traversal()` | O(n) | Standard BFS |
| `dfs_traversal()` | O(n) | Pre-order DFS |
| `print_tree()` | O(n) | One visit per node |

---

### 3.7 Complexity Summary & Trade-offs

#### Operation-complexity comparison table

| Operation | Array | Linked List | Stack (array) | Queue (circ.) |
|-----------|-------|-------------|---------------|---------------|
| Random access | **O(1)** | O(n) | – | – |
| Insert front | O(n) | **O(1)** | – | – |
| Insert back | **O(1)** amort. | **O(1)** | O(1) amort. | O(1) amort. |
| Delete front | O(n) | **O(1)** | – | O(1) amort. |
| Delete back | **O(1)** amort. | O(n) | O(1) amort. | – |
| Search | O(n) | O(n) | – | – |

#### Arrays vs. Linked Lists for Stacks and Queues

**Array-backed Stack:** Very cache-friendly (all elements are contiguous in memory); resizing is O(n) but amortised O(1). Recommended almost universally.

**Linked-list-backed Stack:** Each push allocates a new node, increasing allocator overhead and cache pressure. The only advantage is worst-case O(1) per operation with no amortisation caveat.

**Array-backed Queue (circular buffer):** Same cache advantages as the array stack. The circular buffer eliminates the O(n) shifting cost of a naive array queue. This is the implementation used in Python's `collections.deque` and Java's `ArrayDeque`.

**Linked-list-backed Queue:** Eliminates resizing entirely—useful in embedded or real-time systems where unpredictable O(n) resize pauses are unacceptable. Individual operations are worst-case O(1).

#### Memory usage

- **Array:** O(n) elements, allocated as one contiguous block. Overhead ≤ 4× per element (doubling strategy). No per-element pointer overhead.  
- **Linked List:** O(n) nodes, each with one (singly) or two (doubly) extra pointer fields of 8 bytes each on a 64-bit system. Can be 2–3× more memory per element than an array.

---

### 3.8 Practical Applications

#### Dynamic Array

- **Language runtimes:** Python's `list`, Java's `ArrayList`, C++'s `std::vector` all use dynamic arrays with doubling. The O(1) amortised append makes them ideal for unknown-length sequences.
- **Buffers:** I/O buffers, log ring-buffers, rolling windows in stream processing.

#### Matrix

- **Machine learning:** Neural network weight matrices; forward/backward pass is a cascade of matrix multiplications.
- **Computer graphics:** 4×4 transformation matrices for translation, rotation, projection.
- **Scientific computing:** Linear systems (via Gaussian elimination), PCA (eigendecomposition of a covariance matrix).

#### Stack

- **Expression evaluation:** Converting infix to postfix (Shunting-yard), evaluating RPN expressions.
- **Call stack:** Every function call pushes a stack frame; every return pops one.
- **Undo/redo:** Text editors maintain an operation stack for undo.
- **DFS:** Iterative depth-first search replaces the implicit call stack with an explicit one.
- **Bracket matching:** Input validators, compilers' lexer/parser stages.

#### Queue

- **BFS:** Graph breadth-first search processes neighbours level by level.
- **Task scheduling:** OS process queues, CPU ready queues (FIFO scheduling).
- **Message buffers:** Kafka/RabbitMQ topics; request queues in web servers.
- **Sliding-window algorithms:** Monotonic queue for maximum/minimum in a window (deque variant).

#### Singly Linked List

- **Memory allocator free-lists:** The OS free-block lists are often maintained as linked lists.
- **Hash-table chaining:** Each hash-table bucket is a linked list of key-value pairs.
- **LRU cache:** The access-order list inside a Least-Recently-Used cache is typically a doubly linked list (O(1) delete anywhere), but a singly linked list illustrates the concept.
- **Polynomial arithmetic:** Sparse polynomials stored as linked lists of (coefficient, exponent) pairs avoid wasted space for high-degree sparse polynomials.

#### Rooted Tree

- **File systems:** A directory tree is a rooted tree where each node is a directory, with files and subdirectories as children.
- **XML/HTML DOM:** The document object model is a general rooted tree traversed with DFS.
- **Decision trees:** Machine learning classifiers; each internal node is a split condition, each leaf is a class label.
- **Organisation charts:** The org-chart example in our implementation directly models company hierarchy.
- **Syntax trees (AST):** Compilers build abstract syntax trees representing program structure.

---

## 4. Conclusion

This assignment explored two cornerstone areas of algorithms and data structures:

**Part 1 – Selection algorithms:**  
Both MoM and RQS achieve the theoretically optimal O(n) selection, outperforming the O(n log n) baseline of fully sorting the array.  Empirically, RQS outperforms MoM by 3–7× uniformly across all tested distributions, confirming the much smaller constant factor of the randomised approach.  MoM remains the algorithm of choice when provable worst-case guarantees are required (e.g., real-time or adversarial systems), while RQS is preferable for general practice.

**Part 2 – Elementary data structures:**  
Each structure occupies a distinct niche:  
- Use a **dynamic array** when random access and fast appends are needed.  
- Use a **linked list** when O(1) front insertions/deletions matter and random access is not required.  
- Use an **array-backed stack or circular-buffer queue** for their cache friendliness and simplicity.  
- Use a **rooted tree** (LC-RS representation) for hierarchical data with variable-branching factors.

Understanding the trade-offs between these structures—memory layout, pointer overhead, amortisation, and cache behaviour—is essential for designing efficient data pipelines, databases, compilers, and large-scale systems.

---

## 5. References

1. T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein. *Introduction to Algorithms*, 4th ed. MIT Press, 2022.  
   Chapters 9 (Medians and Order Statistics) and 10 (Elementary Data Structures).

2. M. Blum, R. W. Floyd, V. Pratt, R. L. Rivest, R. E. Tarjan. "Time bounds for selection." *J. Comput. System Sci.* 7(4): 448–461, 1973.  
   *(Original Median of Medians paper.)*

3. R. W. Floyd, R. L. Rivest. "Expected time bounds for selection." *Commun. ACM* 18(3): 165–172, 1975.  
   *(Expected O(n) proof for Randomized Quickselect.)*

4. J. L. Bentley, M. D. McIlroy. "Engineering a sort function." *Software: Practice and Experience* 23(11): 1249–1265, 1993.  
   *(Practical analysis of partition strategies.)*
