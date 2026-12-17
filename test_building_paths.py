import math
import unittest

import building_paths
import crowd


class BuildingPathTests(unittest.TestCase):
    def test_detects_crossing_and_boundary_touch(self):
        rectangle = (0, 0, 2, 2)
        self.assertTrue(building_paths.segment_intersects_rectangle(
            (-1, 1), (3, 1), rectangle))
        self.assertTrue(building_paths.segment_intersects_rectangle(
            (-1, 0), (3, 0), rectangle))
        self.assertFalse(building_paths.segment_intersects_rectangle(
            (-1, -1), (3, -1), rectangle))

    def test_route_cannot_cut_outside_connected_walkable_rectangles(self):
        regions = ((0, 0, 1, 3), (0, 2, 3, 3))
        self.assertTrue(building_paths.route_within_regions(
            ((.5, .5), (.5, 2.5), (2.5, 2.5)), regions))
        self.assertFalse(building_paths.route_within_regions(
            ((.5, .5), (2.5, 2.5)), regions))
        self.assertFalse(building_paths.route_within_regions(
            ((-1, -1),), regions))

    def test_detour_avoids_multiple_and_overlapping_rectangles(self):
        rectangles = ((0, -2, 2, 2), (1, 1, 4, 3), (5, -2, 7, 2))
        route = building_paths.detour((-2, 0), (9, 0), rectangles)
        self.assertGreater(len(route), 2)
        self.assertEqual(route, building_paths.detour((-2, 0), (9, 0), rectangles))
        self.assertTrue(building_paths.route_clear(route, rectangles))

    def test_rotated_crossing_joins_sidewalk_without_allowing_gaps(self):
        crossing = ((-math.sqrt(2), -.1, math.sqrt(2), .1),)
        sidewalk = ((1, -2, 2, -1),)
        route = ((0, 0), (1.5, -1.5))
        self.assertTrue(building_paths.route_within_regions(
            route, sidewalk, rotated_rectangles=crossing, rotation=math.pi / 4))
        self.assertFalse(building_paths.route_within_regions(
            route, ((1.1, -2, 2, -1.1),),
            rotated_rectangles=crossing, rotation=math.pi / 4))
        self.assertFalse(building_paths.route_within_regions(
            ((0, 0), (1.5, -1)), sidewalk,
            rotated_rectangles=crossing, rotation=math.pi / 4))

    def test_rejects_blocked_endpoint(self):
        with self.assertRaisesRegex(ValueError, "inside"):
            building_paths.detour((0, 0), (5, 0), ((-1, -1, 1, 1),))

    def test_pedestrian_follows_complete_detour(self):
        person = crowd.Person(
            route=crowd.WalkRoute(True, -5, 5, 1), lane=0, offset=0,
            dir_sign=1, rate=1, phase=0, height=2, frames=(), anchor=(0, 0),
            entry=0, exit=0, right=(1, 0))
        obstacle = ((-1, -1, 1, 1),)
        route = building_paths.detour((-5, 0), (5, 0), ((-1.5, -1.5, 1.5, 1.5),))
        person.set_detour(route)
        poses = [person.ground_pose(frame) for frame in range(60)]
        self.assertTrue(building_paths.route_clear(poses, obstacle))


if __name__ == "__main__":
    unittest.main()
