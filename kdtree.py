import numpy as np
import heapq

class Node:
    def __init__(self, point, left=None, right=None, axis=0):
        self.point = point
        self.left = left
        self.right = right
        self.axis = axis

class KDTree:
    def __init__(self, points):
        """
        Initialize the KD-Tree with a list of 2D points.
        points: List or NumPy array of [x, y] coordinates.
        """
        self.k = 2  # 2 dimensions (x, y)
        self.root = self._build_tree(points, depth=0)

    def _build_tree(self, points, depth):
        if len(points) == 0:
            return None

        # Select axis based on depth (0 for x, 1 for y)
        axis = depth % self.k

        # Sort point list and choose median as pivot element
        points = sorted(points, key=lambda x: x[axis])
        mid = len(points) // 2

        # Create node and construct subtrees recursively
        return Node(
            point=points[mid],
            left=self._build_tree(points[:mid], depth + 1),
            right=self._build_tree(points[mid + 1:], depth + 1),
            axis=axis
        )

    def _distance(self, p1, p2):
        # Squared Euclidean distance (avoid sqrt for efficiency during comparison)
        return (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2

    def knn_search(self, query_point, k=1):
        """
        Find k-Nearest Neighbors.
        Returns list of (distance, point).
        """
        heap = [] 

        def _search(node):
            if node is None:
                return

            dist_sq = self._distance(query_point, node.point)
            
            # Maintain heap of size k
            # Store (-dist, id(node), point) to avoid comparing arrays in the heap
            if len(heap) < k:
                heapq.heappush(heap, (-dist_sq, id(node), node.point))
            elif dist_sq < -heap[0][0]:
                heapq.heappushpop(heap, (-dist_sq, id(node), node.point))

            # Determine which side to search first
            axis = node.axis
            diff = query_point[axis] - node.point[axis]
            
            near_node = node.left if diff < 0 else node.right
            far_node = node.right if diff < 0 else node.left

            _search(near_node)

            # Pruning logic
            if len(heap) < k or (diff**2 < -heap[0][0]):
                _search(far_node)

        _search(self.root)
        
        # Convert back to positive distances and sort.
        # KEY FIX: key=lambda x: x[0] ensures we only sort by distance.
        return sorted([(np.sqrt(-d), p) for d, _, p in heap], key=lambda x: x[0])

    def radius_search(self, query_point, radius):
        """
        Find all points within a specific radius.
        """
        results = []
        r_sq = radius ** 2

        def _search(node):
            if node is None:
                return

            dist_sq = self._distance(query_point, node.point)
            if dist_sq <= r_sq:
                results.append(node.point)

            axis = node.axis
            diff = query_point[axis] - node.point[axis]

            near_node = node.left if diff < 0 else node.right
            far_node = node.right if diff < 0 else node.left

            _search(near_node)

            # Check if the circle overlaps the splitting plane
            if diff**2 <= r_sq:
                _search(far_node)

        _search(self.root)
        return results