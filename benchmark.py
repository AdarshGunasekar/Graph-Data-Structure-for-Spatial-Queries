import timeit
import numpy as np
from kdtree import KDTree

# --- Brute Force Implementation ---
def brute_force_knn(points, query_point, k):
    distances = []
    for p in points:
        dist = np.sqrt(np.sum((p - query_point)**2))
        distances.append((dist, p))
    distances.sort(key=lambda x: x[0])
    return distances[:k]

def brute_force_radius(points, query_point, radius):
    results = []
    for p in points:
        dist = np.sqrt(np.sum((p - query_point)**2))
        if dist <= radius:
            results.append(p)
    return results

# --- Benchmarking Script ---
def run_benchmark():
    N_POINTS = 10000
    K_NEIGHBORS = 5
    RADIUS = 0.1
    
    print(f"Generating {N_POINTS} random 2D points...")
    data = np.random.rand(N_POINTS, 2)
    query = np.random.rand(2)
    
    # 1. Build Time
    print("\n--- Construction Time ---")
    start = timeit.default_timer()
    tree = KDTree(data)
    print(f"KD-Tree Build: {timeit.default_timer() - start:.5f} sec")

    # 2. k-NN Query Time
    print(f"\n--- k-NN Query (k={K_NEIGHBORS}) ---")
    
    t_tree_knn = timeit.timeit(lambda: tree.knn_search(query, K_NEIGHBORS), number=100)
    print(f"KD-Tree (avg over 100 runs): {t_tree_knn/100:.6f} sec")
    
    t_brute_knn = timeit.timeit(lambda: brute_force_knn(data, query, K_NEIGHBORS), number=100)
    print(f"Brute Force (avg over 100 runs): {t_brute_knn/100:.6f} sec")
    
    print(f"Speedup: {t_brute_knn / t_tree_knn:.2f}x")

    # 3. Radius Query Time
    print(f"\n--- Radius Query (r={RADIUS}) ---")
    
    t_tree_rad = timeit.timeit(lambda: tree.radius_search(query, RADIUS), number=100)
    print(f"KD-Tree (avg over 100 runs): {t_tree_rad/100:.6f} sec")
    
    t_brute_rad = timeit.timeit(lambda: brute_force_radius(data, query, RADIUS), number=100)
    print(f"Brute Force (avg over 100 runs): {t_brute_rad/100:.6f} sec")
    
    print(f"Speedup: {t_brute_rad / t_tree_rad:.2f}x")

if __name__ == "__main__":
    run_benchmark()