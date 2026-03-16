"""
Assignment 6 – Part 2: Elementary Data Structures
==================================================
Implements five fundamental data structures entirely from scratch in
Python (no standard-library containers used for the core logic):

  1. DynamicArray     – resizable random-access array
  2. Matrix           – 2-D matrix with basic linear-algebra ops
  3. Stack            – array-backed LIFO
  4. Queue            – circular-buffer array FIFO
  5. SinglyLinkedList – linked list with head/tail pointers
  6. RootedTree       – general rooted tree (left-child / right-sibling)

Each class documents its time complexity per operation.

Author : (your name)
Course : MSCS-634 Advanced Big Data and Data Mining
Date   : Spring 2026
"""


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Dynamic Array  (resizable array)
# ═══════════════════════════════════════════════════════════════════════════

class DynamicArray:
    """
    A resizable random-access array backed by a fixed-size Python list.

    Strategy: when full, allocate a new array with double the capacity
    and copy all elements.  This gives O(1) *amortised* appends because
    the total copy work over all appends is proportional to ∑ 1 + 2 + 4
    + … + n = O(n).  Similarly, when the array falls below 25 % capacity
    after a deletion the backing store is halved, keeping wasted space
    at most O(n).

    Time Complexities
    -----------------
    __len__           O(1)
    __getitem__       O(1)
    __setitem__       O(1)
    append            O(1) amortised
    insert(i, v)      O(n) – must shift elements right
    delete(i)         O(n) – must shift elements left
    search(v)         O(n) – unsorted linear scan

    Space Complexity  O(n)  (≤ 4·n backing slots at any time)
    """

    _INITIAL_CAPACITY = 4

    def __init__(self):
        self._cap  = self._INITIAL_CAPACITY
        self._size = 0
        self._data = [None] * self._cap

    # ── container protocol ──────────────────────────────────────────
    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int):
        self._check_index(index)
        return self._data[index]

    def __setitem__(self, index: int, value) -> None:
        self._check_index(index)
        self._data[index] = value

    def __repr__(self) -> str:
        elems = ", ".join(repr(self._data[i]) for i in range(self._size))
        return f"DynamicArray([{elems}])"

    # ── internal helpers ────────────────────────────────────────────
    def _check_index(self, index: int) -> None:
        if not (0 <= index < self._size):
            raise IndexError(
                f"Index {index} out of bounds for array of size {self._size}."
            )

    def _resize(self, new_cap: int) -> None:
        new_data = [None] * new_cap
        for i in range(self._size):
            new_data[i] = self._data[i]
        self._data = new_data
        self._cap  = new_cap

    # ── public operations ───────────────────────────────────────────
    def append(self, value) -> None:
        """Append *value* to the end.  Amortised O(1)."""
        if self._size == self._cap:
            self._resize(2 * self._cap)
        self._data[self._size] = value
        self._size += 1

    def insert(self, index: int, value) -> None:
        """Insert *value* before position *index*.  O(n)."""
        if not (0 <= index <= self._size):
            raise IndexError(
                f"Insert index {index} out of bounds for size {self._size}."
            )
        if self._size == self._cap:
            self._resize(2 * self._cap)
        # shift right
        for i in range(self._size, index, -1):
            self._data[i] = self._data[i - 1]
        self._data[index] = value
        self._size += 1

    def delete(self, index: int):
        """Remove and return element at *index*.  O(n)."""
        self._check_index(index)
        value = self._data[index]
        # shift left
        for i in range(index, self._size - 1):
            self._data[i] = self._data[i + 1]
        self._data[self._size - 1] = None
        self._size -= 1
        # shrink if ≤ 25 % full
        if self._size > 0 and self._size == self._cap // 4:
            self._resize(self._cap // 2)
        return value

    def search(self, value) -> int:
        """Return the index of the first occurrence of *value*, or -1.  O(n)."""
        for i in range(self._size):
            if self._data[i] == value:
                return i
        return -1


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Matrix
# ═══════════════════════════════════════════════════════════════════════════

class Matrix:
    """
    A dense 2-D matrix of numbers stored as a list-of-lists.

    Time Complexities
    -----------------
    __getitem__ / __setitem__   O(1)
    add / subtract              O(m·n)
    multiply (m×n) · (n×p)     O(m·n·p)
    transpose                   O(m·n)

    Space Complexity  O(m·n)
    """

    def __init__(self, rows: int, cols: int, default=0):
        self._rows = rows
        self._cols = cols
        self._data = [[default] * cols for _ in range(rows)]

    @classmethod
    def from_list(cls, data: list) -> "Matrix":
        """Build a Matrix from a 2-D Python list."""
        rows, cols = len(data), len(data[0]) if data else 0
        mat = cls(rows, cols)
        for r in range(rows):
            for c in range(cols):
                mat._data[r][c] = data[r][c]
        return mat

    # ── container protocol ──────────────────────────────────────────
    def __getitem__(self, pos):
        r, c = pos
        self._check_pos(r, c)
        return self._data[r][c]

    def __setitem__(self, pos, value) -> None:
        r, c = pos
        self._check_pos(r, c)
        self._data[r][c] = value

    def __repr__(self) -> str:
        lines = [
            "  [" + "  ".join(f"{v:6}" for v in row) + "]"
            for row in self._data
        ]
        return "Matrix(\n" + "\n".join(lines) + "\n)"

    # ── helpers ─────────────────────────────────────────────────────
    def _check_pos(self, r: int, c: int) -> None:
        if not (0 <= r < self._rows and 0 <= c < self._cols):
            raise IndexError(
                f"Position ({r},{c}) out of bounds "
                f"for {self._rows}×{self._cols} matrix."
            )

    def shape(self) -> tuple:
        return (self._rows, self._cols)

    # ── arithmetic operations ───────────────────────────────────────
    def add(self, other: "Matrix") -> "Matrix":
        """Element-wise addition.  Shapes must match.  O(m·n)."""
        if self.shape() != other.shape():
            raise ValueError(
                f"Shape mismatch: {self.shape()} vs {other.shape()}."
            )
        result = Matrix(self._rows, self._cols)
        for r in range(self._rows):
            for c in range(self._cols):
                result._data[r][c] = self._data[r][c] + other._data[r][c]
        return result

    def multiply(self, other: "Matrix") -> "Matrix":
        """Standard matrix multiplication (m×n)·(n×p) → m×p.  O(m·n·p)."""
        if self._cols != other._rows:
            raise ValueError(
                f"Inner dimensions must match: {self.shape()} · {other.shape()}."
            )
        result = Matrix(self._rows, other._cols)
        for r in range(self._rows):
            for k in range(self._cols):
                for c in range(other._cols):
                    result._data[r][c] += self._data[r][k] * other._data[k][c]
        return result

    def transpose(self) -> "Matrix":
        """Return the transpose (n×m).  O(m·n)."""
        result = Matrix(self._cols, self._rows)
        for r in range(self._rows):
            for c in range(self._cols):
                result._data[c][r] = self._data[r][c]
        return result


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Stack  (array-backed LIFO)
# ═══════════════════════════════════════════════════════════════════════════

class Stack:
    """
    Last-In-First-Out (LIFO) stack backed by a Python list.

    Push and pop both run in O(1) amortised time because the underlying
    list uses the same doubling strategy as DynamicArray.

    Time Complexities
    -----------------
    push      O(1) amortised
    pop       O(1) amortised
    peek      O(1)
    is_empty  O(1)
    size      O(1)

    Space Complexity  O(n)
    """

    def __init__(self):
        self._data: list = []

    def push(self, value) -> None:
        """Push *value* onto the top of the stack.  O(1) amortised."""
        self._data.append(value)

    def pop(self):
        """Remove and return the top element.  O(1) amortised."""
        if self.is_empty():
            raise IndexError("Pop from empty stack.")
        return self._data.pop()

    def peek(self):
        """Return the top element without removing it.  O(1)."""
        if self.is_empty():
            raise IndexError("Peek at empty stack.")
        return self._data[-1]

    def is_empty(self) -> bool:
        """Return True iff the stack has no elements.  O(1)."""
        return len(self._data) == 0

    def size(self) -> int:
        """Return the number of elements.  O(1)."""
        return len(self._data)

    def __repr__(self) -> str:
        top = self._data[-1] if self._data else "∅"
        return f"Stack(bottom→top: {self._data!r}, top={top})"


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Queue  (circular-buffer FIFO)
# ═══════════════════════════════════════════════════════════════════════════

class Queue:
    """
    First-In-First-Out (FIFO) queue using a *circular buffer*.

    A circular buffer avoids the O(n) shifting cost of a naive list-based
    queue: instead of actually moving elements, we advance a head pointer
    modulo the capacity whenever an element is dequeued.  This yields
    O(1) amortised enqueue *and* dequeue.

    Time Complexities
    -----------------
    enqueue   O(1) amortised
    dequeue   O(1) amortised
    front     O(1)
    is_empty  O(1)
    size      O(1)

    Space Complexity  O(n)
    """

    _INITIAL_CAPACITY = 8

    def __init__(self):
        self._cap  = self._INITIAL_CAPACITY
        self._data = [None] * self._cap
        self._head = 0       # index of the front element
        self._size = 0

    # ── internal helpers ────────────────────────────────────────────
    def _resize(self, new_cap: int) -> None:
        """Re-linearise the circular buffer into a fresh array."""
        new_data = [None] * new_cap
        for i in range(self._size):
            new_data[i] = self._data[(self._head + i) % self._cap]
        self._data = new_data
        self._head = 0
        self._cap  = new_cap

    # ── public operations ───────────────────────────────────────────
    def enqueue(self, value) -> None:
        """Add *value* to the rear.  O(1) amortised."""
        if self._size == self._cap:
            self._resize(2 * self._cap)
        tail = (self._head + self._size) % self._cap
        self._data[tail] = value
        self._size += 1

    def dequeue(self):
        """Remove and return the front element.  O(1) amortised."""
        if self.is_empty():
            raise IndexError("Dequeue from empty queue.")
        value = self._data[self._head]
        self._data[self._head] = None
        self._head = (self._head + 1) % self._cap
        self._size -= 1
        if self._size > 0 and self._size == self._cap // 4:
            self._resize(self._cap // 2)
        return value

    def front(self):
        """Return the front element without removing.  O(1)."""
        if self.is_empty():
            raise IndexError("Front of empty queue.")
        return self._data[self._head]

    def is_empty(self) -> bool:
        return self._size == 0

    def size(self) -> int:
        return self._size

    def __repr__(self) -> str:
        elems = [self._data[(self._head + i) % self._cap] for i in range(self._size)]
        return f"Queue(front→rear: {elems!r})"


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Singly Linked List
# ═══════════════════════════════════════════════════════════════════════════

class _ListNode:
    """Internal node for SinglyLinkedList."""
    __slots__ = ("data", "next")

    def __init__(self, data):
        self.data = data
        self.next: "_ListNode | None" = None

    def __repr__(self) -> str:
        return f"Node({self.data!r})"


class SinglyLinkedList:
    """
    Singly linked list with explicit head *and* tail pointers to keep
    insert_back() at O(1).

    Time Complexities
    -----------------
    insert_front     O(1)
    insert_back      O(1)     – tail pointer
    insert_at(i, v)  O(n)     – must walk to position i
    delete_front     O(1)
    delete_back      O(n)     – must find second-to-last node
    delete_value(v)  O(n)     – linear search
    search(v)        O(n)
    traverse / to_list  O(n)
    __len__          O(1)     – maintained counter

    Space Complexity  O(n)
    """

    def __init__(self):
        self._head: "_ListNode | None" = None
        self._tail: "_ListNode | None" = None
        self._size: int = 0

    # ── container protocol ──────────────────────────────────────────
    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        return " → ".join(str(n) for n in self._as_iter()) + " → None"

    def _as_iter(self):
        cur = self._head
        while cur:
            yield cur.data
            cur = cur.next

    # ── insertion ───────────────────────────────────────────────────
    def insert_front(self, data) -> None:
        """Insert a new node at the head.  O(1)."""
        node = _ListNode(data)
        node.next = self._head
        self._head = node
        if self._tail is None:
            self._tail = node
        self._size += 1

    def insert_back(self, data) -> None:
        """Insert a new node at the tail.  O(1)."""
        node = _ListNode(data)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1

    def insert_at(self, index: int, data) -> None:
        """Insert before position *index* (0-based).  O(n)."""
        if not (0 <= index <= self._size):
            raise IndexError(
                f"Insert index {index} out of bounds for list of size {self._size}."
            )
        if index == 0:
            self.insert_front(data)
            return
        if index == self._size:
            self.insert_back(data)
            return

        node = _ListNode(data)
        cur  = self._head
        for _ in range(index - 1):
            cur = cur.next
        node.next = cur.next
        cur.next  = node
        self._size += 1

    # ── deletion ────────────────────────────────────────────────────
    def delete_front(self):
        """Remove and return the head element.  O(1)."""
        if self._size == 0:
            raise IndexError("Delete from empty list.")
        value      = self._head.data
        self._head = self._head.next
        if self._head is None:
            self._tail = None
        self._size -= 1
        return value

    def delete_back(self):
        """Remove and return the tail element.  O(n)."""
        if self._size == 0:
            raise IndexError("Delete from empty list.")
        if self._size == 1:
            return self.delete_front()

        cur = self._head
        while cur.next is not self._tail:
            cur = cur.next
        value      = self._tail.data
        cur.next   = None
        self._tail = cur
        self._size -= 1
        return value

    def delete_value(self, data):
        """Remove the first node whose data equals *data*.  O(n)."""
        if self._size == 0:
            raise ValueError(f"Value {data!r} not found in empty list.")
        if self._head.data == data:
            return self.delete_front()

        cur = self._head
        while cur.next is not None:
            if cur.next.data == data:
                removed = cur.next.data
                if cur.next is self._tail:
                    self._tail = cur
                cur.next = cur.next.next
                self._size -= 1
                return removed
            cur = cur.next
        raise ValueError(f"Value {data!r} not found in list.")

    # ── search / traversal ──────────────────────────────────────────
    def search(self, data) -> int:
        """Return the 0-based index of the first occurrence of *data*, or -1.  O(n)."""
        cur, idx = self._head, 0
        while cur is not None:
            if cur.data == data:
                return idx
            cur  = cur.next
            idx += 1
        return -1

    def to_list(self) -> list:
        """Return all elements as a plain Python list.  O(n)."""
        return list(self._as_iter())

    def traverse(self) -> None:
        """Print the list contents.  O(n)."""
        print(repr(self))


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Rooted Tree  (left-child / right-sibling representation)
# ═══════════════════════════════════════════════════════════════════════════

class _TreeNode:
    """Internal node for RootedTree."""
    __slots__ = ("data", "parent", "left_child", "right_sibling")

    def __init__(self, data):
        self.data           = data
        self.parent         = None
        self.left_child     = None    # first (leftmost) child
        self.right_sibling  = None    # next sibling

    def __repr__(self) -> str:
        return f"TreeNode({self.data!r})"


class RootedTree:
    """
    General-purpose rooted tree using the *left-child / right-sibling*
    (also called first-child / next-sibling) representation.

    Each node stores only two pointers—left_child and right_sibling—while
    still supporting an *arbitrary* number of children per node.  This
    eliminates the need for variable-length child arrays and keeps every
    node the same size.

    Relationship with binary trees: the left-child / right-sibling layout
    is a bijection to binary trees where left child = first child and right
    child = next sibling.

    Time Complexities
    -----------------
    add_child(parent, data)   O(n) find + O(d) last-sibling walk
                              where d = number of children of parent
    find(data)                O(n) BFS
    height()                  O(n) post-order DFS
    depth(node)               O(h) parent-pointer walk, h = tree height
    bfs_traversal()           O(n)
    dfs_traversal()           O(n)
    get_children(data)        O(n + d)
    print_tree()              O(n)

    Space Complexity  O(n)
    """

    def __init__(self, root_data):
        self.root   = _TreeNode(root_data)
        self._size  = 1

    # ── mutation ────────────────────────────────────────────────────
    def add_child(self, parent_data, child_data) -> "_TreeNode":
        """
        Add a new node with *child_data* as a child of the node
        containing *parent_data*.  Returns the new TreeNode.
        """
        parent = self.find(parent_data)
        if parent is None:
            raise ValueError(f"No node with data {parent_data!r}.")

        node        = _TreeNode(child_data)
        node.parent = parent

        if parent.left_child is None:
            parent.left_child = node
        else:
            sib = parent.left_child
            while sib.right_sibling is not None:
                sib = sib.right_sibling
            sib.right_sibling = node

        self._size += 1
        return node

    # ── search ──────────────────────────────────────────────────────
    def find(self, data) -> "_TreeNode | None":
        """Return the first node with *data* found by BFS, or None.  O(n)."""
        if self.root is None:
            return None
        queue = [self.root]
        while queue:
            node  = queue.pop(0)
            if node.data == data:
                return node
            child = node.left_child
            while child:
                queue.append(child)
                child = child.right_sibling
        return None

    # ── structural queries ──────────────────────────────────────────
    def height(self, node: "_TreeNode | None" = None) -> int:
        """
        Return the height of the subtree rooted at *node*
        (height of a single-node tree = 0).
        Defaults to the root.  O(n).
        """
        if node is None:
            node = self.root
        if node is None:
            return -1
        max_ch_h = -1
        child = node.left_child
        while child:
            h = self.height(child)
            if h > max_ch_h:
                max_ch_h = h
            child = child.right_sibling
        return max_ch_h + 1

    def depth(self, node: "_TreeNode") -> int:
        """Return the depth of *node* (root has depth 0).  O(depth)."""
        d, cur = 0, node
        while cur.parent is not None:
            d  += 1
            cur = cur.parent
        return d

    def get_children(self, data) -> list:
        """Return a list of children's data for node *data*.  O(n + d)."""
        node = self.find(data)
        if node is None:
            raise ValueError(f"No node with data {data!r}.")
        children: list = []
        child = node.left_child
        while child:
            children.append(child.data)
            child = child.right_sibling
        return children

    # ── traversals ──────────────────────────────────────────────────
    def bfs_traversal(self) -> list:
        """Level-order (BFS) traversal.  Returns list of node data.  O(n)."""
        if not self.root:
            return []
        result, queue = [], [self.root]
        while queue:
            node = queue.pop(0)
            result.append(node.data)
            child = node.left_child
            while child:
                queue.append(child)
                child = child.right_sibling
        return result

    def dfs_traversal(self, node: "_TreeNode | None" = None, result: list | None = None) -> list:
        """Pre-order (DFS) traversal.  Returns list of node data.  O(n)."""
        if node is None:
            node = self.root
        if result is None:
            result = []
        if node is None:
            return result
        result.append(node.data)
        child = node.left_child
        while child:
            self.dfs_traversal(child, result)
            child = child.right_sibling
        return result

    # ── pretty printing ─────────────────────────────────────────────
    def print_tree(self, node: "_TreeNode | None" = None, prefix: str = "", is_last: bool = True) -> None:
        """Pretty-print the tree with ASCII box-drawing connectors.  O(n)."""
        if node is None:
            node = self.root
        if node is None:
            print("(empty tree)")
            return
        connector = "└── " if is_last else "├── "
        print(prefix + connector + str(node.data))

        children: list = []
        child = node.left_child
        while child:
            children.append(child)
            child = child.right_sibling

        child_prefix = prefix + ("    " if is_last else "│   ")
        for i, ch in enumerate(children):
            self.print_tree(ch, child_prefix, i == len(children) - 1)


# ═══════════════════════════════════════════════════════════════════════════
# Self-contained test suite
# ═══════════════════════════════════════════════════════════════════════════

def _sep(title: str) -> None:
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _test_dynamic_array() -> None:
    _sep("DynamicArray")
    arr = DynamicArray()
    for i in range(8):
        arr.append(i * 10)
    print(f"After 8 appends       : {arr}")
    arr.insert(0, -10)
    print(f"insert(0, -10)        : {arr}")
    arr.insert(5,  99)
    print(f"insert(5,  99)        : {arr}")
    removed = arr.delete(5)
    print(f"delete(5) → removed {removed:>3} : {arr}")
    arr[0] = 777
    print(f"set [0] = 777         : {arr}")
    print(f"search(50) → index    : {arr.search(50)}")
    print(f"search(999) → index   : {arr.search(999)}")


def _test_matrix() -> None:
    _sep("Matrix")
    A = Matrix.from_list([[1, 2, 3], [4, 5, 6]])
    B = Matrix.from_list([[7, 8, 9], [10, 11, 12]])
    print(f"A {A.shape()}:\n{A}")
    print(f"B {B.shape()}:\n{B}")
    print(f"A + B:\n{A.add(B)}")
    C = Matrix.from_list([[1, 0], [0, 1], [2, 3]])
    print(f"C {C.shape()}:\n{C}")
    print(f"A × C {A.multiply(C).shape()}:\n{A.multiply(C)}")
    print(f"Aᵀ {A.transpose().shape()}:\n{A.transpose()}")


def _test_stack() -> None:
    _sep("Stack")
    s = Stack()
    print(f"Empty stack: is_empty={s.is_empty()}")
    for v in [5, 10, 15, 20]:
        s.push(v)
        print(f"  push({v:>2}) → {s}")
    print(f"peek     = {s.peek()}")
    while not s.is_empty():
        print(f"  pop  → {s.pop()}")
    print(f"Empty after all pops: {s.is_empty()}")

    # Application: balanced-brackets checker
    def is_balanced(expr: str) -> bool:
        stk    = Stack()
        match  = {')': '(', ']': '[', '}': '{'}
        for ch in expr:
            if ch in "([{":
                stk.push(ch)
            elif ch in ")]}":
                if stk.is_empty() or stk.peek() != match[ch]:
                    return False
                stk.pop()
        return stk.is_empty()

    print("\nBalanced-bracket check:")
    for expr in ["([]{})", "([)]", "((()))", "{[}"]:
        print(f"  {expr!r:<12} → {'balanced' if is_balanced(expr) else 'NOT balanced'}")


def _test_queue() -> None:
    _sep("Queue (circular buffer)")
    q = Queue()
    for v in [10, 20, 30, 40, 50]:
        q.enqueue(v)
        print(f"  enqueue({v}) → {q}")
    print(f"front = {q.front()}")
    while not q.is_empty():
        print(f"  dequeue → {q.dequeue()}")
    print(f"Empty after all dequeues: {q.is_empty()}")


def _test_linked_list() -> None:
    _sep("SinglyLinkedList")
    ll = SinglyLinkedList()
    for v in [10, 20, 30]:
        ll.insert_back(v)
    ll.insert_front(5)
    ll.insert_at(2, 15)
    print(f"After inserts [5, 10, 15, 20, 30]:")
    ll.traverse()

    print(f"\nsearch(15) → {ll.search(15)}")
    print(f"search(99) → {ll.search(99)}")

    print(f"\ndelete_front → {ll.delete_front()}")
    ll.traverse()

    print(f"\ndelete_back  → {ll.delete_back()}")
    ll.traverse()

    print(f"\ndelete_value(15):")
    ll.delete_value(15)
    ll.traverse()

    print(f"\nlen={len(ll)},  to_list={ll.to_list()}")


def _test_rooted_tree() -> None:
    _sep("RootedTree (left-child / right-sibling)")
    tree = RootedTree("Company")
    for dept in ["Engineering", "Marketing", "HR"]:
        tree.add_child("Company", dept)
    for eng in ["Backend", "Frontend", "DevOps"]:
        tree.add_child("Engineering", eng)
    tree.add_child("Backend",   "Alice")
    tree.add_child("Backend",   "Bob")
    tree.add_child("Frontend",  "Carol")
    tree.add_child("Marketing", "Dave")

    print("Tree structure:")
    tree.print_tree()

    print(f"\nBFS : {tree.bfs_traversal()}")
    print(f"DFS : {tree.dfs_traversal()}")
    print(f"Height: {tree.height()}")

    alice = tree.find("Alice")
    print(f"Depth of 'Alice': {tree.depth(alice)}")
    print(f"Children of 'Engineering': {tree.get_children('Engineering')}")
    print(f"Children of 'Backend'    : {tree.get_children('Backend')}")


def run_all_tests() -> None:
    print("=" * 60)
    print("  PART 2 – ELEMENTARY DATA STRUCTURES: ALL TESTS")
    print("=" * 60)
    _test_dynamic_array()
    _test_matrix()
    _test_stack()
    _test_queue()
    _test_linked_list()
    _test_rooted_tree()
    print()
    print("=" * 60)
    print("  ALL TESTS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
