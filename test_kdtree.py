import unittest
import numpy as np
from kdtree import KDTree

class TestKDTree(unittest.TestCase):
    def setUp(self):
        # Simple dataset for verification
        self.points = np.array([[2, 3], [5, 4], [9, 6], [4, 7], [8, 1], [7, 2]])
        self.tree = KDTree(self.points)

    def test_knn_exact_match(self):
        # Querying a point that exists in the tree should return distance 0
        query = [9, 6]
        result = self.tree.knn_search(query, k=1)
        self.assertEqual(result[0][0], 0.0)
        np.testing.assert_array_equal(result[0][1], query)

    def test_knn_logic(self):
        # Query [8, 2]. Closest should be [8, 1] (dist 1.0) and [7, 2] (dist 1.0)
        query = [8, 2]
        result = self.tree.knn_search(query, k=2)
        distances = [r[0] for r in result]
        self.assertAlmostEqual(distances[0], 1.0)
        self.assertEqual(len(result), 2)

    def test_radius_search(self):
        # Center at [6, 3]. Radius 2.5.
        # Points [5, 4] (dist 1.41) and [7, 2] (dist 1.41) should be inside.
        query = [6, 3]
        radius = 2.0
        result = self.tree.radius_search(query, radius)
        self.assertEqual(len(result), 2)

if __name__ == '__main__':
    unittest.main()