# Graph Data Structure for Spatial Queries: KD-Tree

## 📌 Overview

This project implements a **KD-Tree (k-Dimensional Tree)** from scratch in **Python** to perform efficient spatial queries on **2D point data**. The core logic avoids high-level libraries such as `scikit-learn` and relies only on **NumPy** for numerical operations.

The implementation supports:

* **Tree Construction:** Balanced KD-Tree creation using median splitting.
* **k-Nearest Neighbors (k-NN) Search:** Efficiently finds the `k` closest points to a query.
* **Radius Search:** Retrieves all points within a given distance `r` from a query point.

---

## 🧰 Technologies Used

* **Python 3**
* **NumPy** – Efficient array and distance computations
* **Timeit** – Benchmarking KD-Tree vs. brute-force search

---

## 🛠️ Installation

Ensure `numpy` is installed:

```bash
pip install numpy
```

---

## 📂 File Structure

```
.
├── kdtree.py        # Core KDTree implementation
├── benchmark.py    # Performance comparison with brute-force search
├── test_kdtree.py  # Unit tests for correctness
```

---

## ▶️ Usage Example

```python
import numpy as np
from kdtree import KDTree

# 1. Prepare data
points = np.array([
    [2, 3], [5, 4], [9, 6],
    [4, 7], [8, 1], [7, 2]
])

# 2. Build KD-Tree
tree = KDTree(points)

# 3. Find 2 Nearest Neighbors
# Returns list of (distance, point)
neighbors = tree.knn_search([9, 6], k=2)
print(f"Nearest neighbors: {neighbors}")

# 4. Find points within radius 2.0
# Returns list of points
in_range = tree.radius_search([6, 3], radius=2.0)
print(f"Points in radius: {in_range}")
```

---

## 🧪 Testing

Run the unit test suite to verify correctness:

```bash
python test_kdtree.py
```

---

## ⚡ Performance Benchmarks

We compared the **KD-Tree** against a **Brute Force linear scan** on a dataset of **10,000 random 2D points**.

| Operation        | Query Type | KD-Tree Time (avg) | Brute Force Time (avg) | Speedup |
| ---------------- | ---------- | ------------------ | ---------------------- | ------- |
| Nearest Neighbor | k = 5      | 0.000046 s         | 0.025270 s             | 551.42× |
| Radius Search    | r = 0.1    | 0.000278 s         | 0.022472 s             | 80.70×  |

---

## 📈 Conclusion

The KD-Tree provides **orders-of-magnitude speedups** for spatial queries compared to brute-force methods, making it well-suited for applications such as:

* Nearest-neighbor search
* Spatial indexing
* Geometric and GIS-based queries

This implementation demonstrates how efficient spatial data structures can be built **from scratch** using classical algorithms.
