import unittest
import numpy as np
from smart_dispatch.models.graph.spatial_optimizer import SpatialOptimizer

class TestSpatialOptimizer(unittest.TestCase):
    def setUp(self):
        self.optimizer = SpatialOptimizer()

    def test_add_location(self):
        loc_id = self.optimizer.add_location((10.0, 20.0), "restaurant")
        self.assertEqual(loc_id, 0)
        self.assertEqual(len(self.optimizer.locations), 1)
        self.assertEqual(self.optimizer.locations[0].coordinates, (10.0, 20.0))
        self.assertEqual(self.optimizer.locations[0].type, "restaurant")
        self.assertEqual(self.optimizer.locations[0].status, "available")

    def test_update_location(self):
        loc_id = self.optimizer.add_location((10.0, 20.0), "driver", "available")
        self.optimizer.update_location(loc_id, new_coordinates=(15.0, 25.0), new_status="busy")

        self.assertEqual(self.optimizer.locations[loc_id].coordinates, (15.0, 25.0))
        self.assertEqual(self.optimizer.locations[loc_id].status, "busy")

        # Verify graph node is also updated
        node_attrs = self.optimizer.graph.nodes[loc_id]
        self.assertEqual(node_attrs['coordinates'], (15.0, 25.0))
        self.assertEqual(node_attrs['status'], "busy")

    def test_find_nearest_driver(self):
        # Add target location (restaurant)
        target_id = self.optimizer.add_location((0.0, 0.0), "restaurant")

        # Add drivers at various distances
        driver1_id = self.optimizer.add_location((1.0, 0.0), "driver", "available")  # Dist 1
        driver2_id = self.optimizer.add_location((5.0, 0.0), "driver", "available")  # Dist 5
        driver3_id = self.optimizer.add_location((0.5, 0.0), "driver", "busy")       # Dist 0.5 but busy

        # Test finding nearest available driver
        nearest = self.optimizer.find_nearest_driver(target_id, max_distance=10.0)
        self.assertEqual(nearest, driver1_id)

        # Test max distance constraint
        nearest_limited = self.optimizer.find_nearest_driver(target_id, max_distance=0.5)
        self.assertIsNone(nearest_limited)

    def test_optimize_routes_empty(self):
        route = self.optimizer.optimize_routes([])
        self.assertEqual(route, [])

    def test_optimize_routes_single(self):
        loc_id = self.optimizer.add_location((0.0, 0.0), "restaurant")
        route = self.optimizer.optimize_routes([loc_id])
        # With the fix, we return empty list for < 2 nodes
        self.assertEqual(route, [])

    def test_optimize_routes_two_points(self):
        loc1 = self.optimizer.add_location((0.0, 0.0), "restaurant")
        loc2 = self.optimizer.add_location((3.0, 4.0), "customer")

        route = self.optimizer.optimize_routes([loc1, loc2])
        # Should be a cycle visiting both nodes, e.g., (0, 1), (1, 0)
        self.assertEqual(len(route), 2)
        # Check that edges connect 0 and 1
        self.assertTrue((0, 1) in route or (1, 0) in route)

    def test_optimize_routes_three_points(self):
        # Triangle (0,0), (4,0), (0,3)
        loc1 = self.optimizer.add_location((0.0, 0.0), "A")
        loc2 = self.optimizer.add_location((4.0, 0.0), "B")
        loc3 = self.optimizer.add_location((0.0, 3.0), "C")

        route = self.optimizer.optimize_routes([loc1, loc2, loc3])
        self.assertEqual(len(route), 3) # Should be a cycle of 3 edges

    def test_find_optimal_clusters(self):
        # Cluster 1: (0,0), (0.1, 0.1), (0, 0.1)
        self.optimizer.add_location((0.0, 0.0), "A")
        self.optimizer.add_location((0.1, 0.1), "A")
        self.optimizer.add_location((0.0, 0.1), "A")

        # Cluster 2: (10, 10), (10.1, 10.1), (10, 10.1)
        self.optimizer.add_location((10.0, 10.0), "B")
        self.optimizer.add_location((10.1, 10.1), "B")
        self.optimizer.add_location((10.0, 10.1), "B")

        # Outlier
        self.optimizer.add_location((50.0, 50.0), "C")

        # DBSCAN treats noise as label -1
        # The implementation of find_optimal_clusters includes noise as a cluster if it aggregates them by label
        # Let's check if the outlier is included in the returned clusters

        clusters = self.optimizer.find_optimal_clusters(eps=1.0, min_samples=3)

        # Filter out clusters with fewer than min_samples if the implementation returns noise
        # Or check how many clusters are returned.
        # If noise is included, it might be 3 clusters (2 valid + 1 noise)
        # In DBSCAN, label -1 is noise.
        # The implementation:
        # for idx, label in enumerate(clustering.labels_):
        #     if label not in clusters:
        #         clusters[label] = []
        #     clusters[label].append(list(self.locations.keys())[idx])
        # This means label -1 (noise) is also returned as a cluster.

        valid_clusters = [c for c in clusters if len(c) >= 3]
        self.assertEqual(len(valid_clusters), 2)

    def test_calculate_metrics(self):
        self.optimizer.add_location((0.0, 0.0), "driver", "available")
        self.optimizer.add_location((1.0, 1.0), "driver", "busy")
        self.optimizer.add_location((2.0, 2.0), "customer", "pending")

        metrics = self.optimizer.calculate_metrics()
        self.assertEqual(metrics['total_locations'], 3)
        self.assertEqual(metrics['available_drivers'], 1)
        self.assertEqual(metrics['pending_orders'], 1)

if __name__ == '__main__':
    unittest.main()
