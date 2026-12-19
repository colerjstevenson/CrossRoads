import math
import json
import threading
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
from PIL import Image

import building_paths
import crowd
import crowd_simulation
import crosswalk_generator as app


class CrowdSimulationTests(unittest.TestCase):
    def setUp(self):
        self.sprite = Image.new("RGBA", (20, 40), "black")
        self.frames = patch.object(crowd, "_build_frames",
                                   return_value=([self.sprite] * 12, (10, 40)))
        self.frames.start()
        self.addCleanup(self.frames.stop)
        self.params = app.Params(width=320, height=427, depth=7, zoom=10,
                                 dog_enabled=False)

    def person(self, offset=3, sign=1, lane=0, axis=True):
        return crowd.Person(crowd.WalkRoute(axis, -8, 8, 3), lane, offset,
                            sign, 1, 0, 1.75, [self.sprite] * 12,
                            (10, 40), 0, 0, (1, 0))

    def test_head_on_passing_preserves_progress_and_side(self):
        first, second = self.person(6), self.person(10, -1)
        simulation = crowd_simulation.CrowdSimulation(self.params, [first, second])
        simulation.advance(40)
        poses = [(first.ground_pose(t), second.ground_pose(t)) for t in range(41)]
        self.assertGreater(min(math.dist(a, b) for a, b in poses), .5)
        self.assertTrue(all(a[1] <= 0 <= b[1] for a, b in poses))
        self.assertGreater(simulation.clock_at(0, 40), 32)
        self.assertLess(max(math.dist(poses[t][0], poses[t - 1][0])
                            for t in range(1, 41)), .25)

    def test_avoidance_at_a_corner_does_not_cause_backtracking_or_jumps(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                walker = self.person(offset=0)
                walker.set_detour(((-3, 0), (0, 0), (0, side * 3)))
                fixed = crowd.CustomWalker(
                    crowd.CustomPedestrian("fixed", ((-.5, 0),)), 1.75, 12)
                simulation = crowd_simulation.CrowdSimulation(
                    self.params, [walker], [fixed])
                positions = np.array([walker.ground_pose(frame) for frame in range(46)])
                movement = np.diff(positions, axis=0)
                step = walker.rate / crowd.FRAME_COUNT * crowd.STRIDE_FACTOR * walker.height
                self.assertGreaterEqual(
                    np.min(np.sum(movement[:-1] * movement[1:], axis=1)), -1e-8)
                self.assertLess(np.max(np.linalg.norm(movement, axis=1)), step * 1.5)
                self.assertLess(
                    np.max(np.linalg.norm(np.diff(movement, axis=0), axis=1)), step * .6)
                self.assertGreater(positions[-1, 1] * side, 1)
                simulation.advance(320)
                np.testing.assert_array_equal(
                    [walker.ground_pose(frame) for frame in (20, 30, 40)],
                    positions[[20, 30, 40]])

    def test_crowd_facing_does_not_flicker_during_steering(self):
        renderer = app.ShotRenderer(replace(
            self.params, width=320, height=427, depth=app.Params().depth,
            zoom=app.Params().zoom, crowd_count=12), supersample=1)
        simulation = renderer.simulation
        simulation.advance(180)
        changes = 0
        for index in range(len(renderer.people)):
            facings = []
            for frame in range(181):
                dx, dy = simulation.drawing_direction(index, frame)
                facings.append((dx * renderer.cam.sa + dy * renderer.cam.ca < 0,
                                dx * renderer.cam.ca - dy * renderer.cam.sa > 0))
            changes += sum(a != b for a, b in zip(facings, facings[1:]))
        self.assertLessEqual(changes, 40)
        expected = simulation.drawing_direction(2, 20)
        simulation.advance(400)
        self.assertEqual(simulation.drawing_direction(2, 20), expected)

    def test_facing_eventually_follows_a_real_turn(self):
        spec = crowd.CustomPedestrian(
            "turn", ((-2, 0), (2, 0), (-2, 0)), walk_duration=81)
        walker = crowd.CustomWalker(spec, 1.75, 12)
        simulation = crowd_simulation.CrowdSimulation(self.params, [], [walker])
        self.assertGreater(walker.drawing_pose(30)[2], 0)
        self.assertLess(walker.drawing_pose(50)[2], 0)
        self.assertEqual(walker.pose(40)[:2], (2, 0))
        self.assertEqual(walker.pose(80)[:2], (-2, 0))

    def test_coincident_and_crossing_walkers_reduce_overlap(self):
        first, second = self.person(8), self.person(8, -1)
        simulation = crowd_simulation.CrowdSimulation(self.params, [first, second])
        simulation.advance(12)
        self.assertGreater(math.dist(first.ground_pose(12), second.ground_pose(12)), .5)
        first, second = self.person(6), self.person(6, axis=False)
        simulation = crowd_simulation.CrowdSimulation(self.params, [first, second])
        simulation.advance(40)
        baseline = sum(math.dist(first.guide_pose(t), second.guide_pose(t)) < .35
                       for t in range(41))
        actual = sum(math.dist(first.ground_pose(t), second.ground_pose(t)) < .35
                     for t in range(41))
        self.assertGreater(baseline, 0)
        self.assertLessEqual(actual, baseline * .5)

    def test_dog_maneuver_is_local_and_clears_circle(self):
        for sign in (-1, 1):
            walker = self.person(4 if sign > 0 else 12, sign)
            dog = app.make_dog(replace(self.params, dog_enabled=True, dog_clearance=.7))
            simulation = crowd_simulation.CrowdSimulation(self.params, [walker], dog=dog)
            simulation.advance(90)
            self.assertEqual(walker.ground_pose(0), walker.guide_pose(0))
            self.assertGreaterEqual(min(math.hypot(*walker.ground_pose(t))
                                        for t in range(91)), .7 - 1e-8)
            for frame in (0, 5, 10):
                self.assertEqual(walker.ground_pose(frame), walker.guide_pose(frame))
            self.assertLess(math.dist(walker.ground_pose(90), walker.guide_pose(
                simulation.clock_at(0, 90))), .1)

    def test_zero_dog_radius_matches_hidden_dog(self):
        p = replace(self.params, dog_enabled=True, dog_clearance=0, crowd_count=16)
        shown, hidden = app.ShotRenderer(p), app.ShotRenderer(replace(p, dog_enabled=False))
        for frame in (0, 10, 40):
            for first, second in zip(shown.people, hidden.people):
                self.assertEqual(first.ground_pose(frame), second.ground_pose(frame))

    def test_authored_walkers_steer_without_changing_timing_or_endpoints(self):
        specs = (crowd.CustomPedestrian("a", ((-2, 0), (2, 0)), walk_duration=41),
                 crowd.CustomPedestrian("b", ((2, 0), (-2, 0)), walk_duration=41))
        walkers = [crowd.CustomWalker(spec, 1.75, 12) for spec in specs]
        simulation = crowd_simulation.CrowdSimulation(self.params, [], walkers)
        simulation.advance(50)
        for walker in walkers:
            self.assertEqual(walker.pose(0)[:2], walker.spec.route[0])
            self.assertEqual(walker.pose(40)[:2], walker.spec.route[-1])
            self.assertEqual(walker.pose(50)[:2], walker.spec.route[-1])
            self.assertGreater(max(abs(walker.pose(t)[1]) for t in range(1, 40)), .1)
        self.assertGreater(math.dist(walkers[0].pose(20)[:2], walkers[1].pose(20)[:2]), .35)

    def test_stationary_placement_and_choreography_remain_fixed(self):
        spec = crowd.CustomPedestrian("fixed", ((0, 0),), side_walk_folder="unused")
        fixed = crowd.CustomWalker(spec, 1.75, 12)
        walker = self.person(6)
        simulation = crowd_simulation.CrowdSimulation(self.params, [walker], [fixed])
        for frame in (0, 10, 20, 40):
            self.assertEqual(fixed.pose(frame), fixed.guide_pose(frame))
        self.assertGreater(abs(walker.ground_pose(20)[1]), .1)

    def test_walkable_boundaries_and_buildings_constrain_actual_motion(self):
        first, second = self.person(6, lane=2.6), self.person(10, -1, lane=2.6)
        rectangle = (-1, -3, 1, 1.5)
        simulation = crowd_simulation.CrowdSimulation(
            self.params, [first, second], rectangles=(rectangle,))
        simulation.advance(40)
        for walker in (first, second):
            poses = [walker.ground_pose(t) for t in range(41)]
            self.assertTrue(all(abs(y) <= 3 - walker.height * .15 + 1e-8 for _, y in poses))
            self.assertTrue(building_paths.route_clear(poses, (rectangle,)))

    def test_crossing_boundary_matches_painted_depth_not_sidewalk_width(self):
        params = replace(self.params, mode="cross", sidewalks_enabled=True,
                         sidewalk_width=3, depth=.8)
        walker = self.person(lane=params.road_width / 2 + .4)
        walker.set_detour(tuple(crowd.scene_point(params, *point) for point in
                                ((-8, walker.lane), (8, walker.lane), (-8, walker.lane))))
        walker.offset = 8
        simulation = crowd_simulation.CrowdSimulation(params, [walker])
        start = np.array(crowd.scene_point(params, 0, walker.lane))
        off_crossing = np.array(crowd.scene_point(params, 0, params.road_width / 2 + 1))
        self.assertFalse(simulation._allowed(0, start, off_crossing, start))

    def test_central_crossing_allows_corner_routes_but_not_unpainted_road(self):
        params = replace(self.params, mode="cross", sidewalks_enabled=True, depth=.8)
        walker = self.person(lane=params.road_width / 2 + .5)
        walker.set_detour(tuple(crowd.scene_point(params, *point) for point in
                                ((-8, walker.lane), (8, walker.lane), (-8, walker.lane))))
        simulation = crowd_simulation.CrowdSimulation(params, [walker])
        central = np.array((0.0, 0.0))
        self.assertTrue(simulation._allowed(0, central, central, central))
        along_central = np.array((2.0, 0.0))
        self.assertTrue(simulation._allowed(0, central, along_central, along_central))
        unpainted = np.array((1.0, 1.0))
        self.assertFalse(simulation._allowed(0, unpainted, unpainted, unpainted))

    def test_corner_layout_uses_central_and_outer_routes(self):
        for stripe_count in (0, 16, 1):
            for width in (.2, 1.2):
                with self.subTest(stripe_count=stripe_count, sidewalk_width=width):
                    params = replace(self.params, mode="cross", sidewalks_enabled=True,
                                     stripe_count=stripe_count, sidewalk_width=width,
                                     depth=.8, tilt=0, zoom=14, crowd_count=16, crowd_seed=7)
                    renderer = app.ShotRenderer(params, supersample=1)
                    central, outer = False, False
                    for person in renderer.people:
                        for start, end in zip(person.detour, person.detour[1:]):
                            if start[0] * end[0] < 0 and abs(start[1]) < 1e-8 and abs(end[1]) < 1e-8:
                                central = True
                            if start[1] * end[1] < 0 and abs(start[0]) < 1e-8 and abs(end[0]) < 1e-8:
                                central = True
                            a, b = crowd.road_point(params, *start), crowd.road_point(params, *end)
                            half = params.road_width / 2
                            if a[0] * b[0] < 0 and abs(a[1] - b[1]) < 1e-8 and abs(a[1]) >= half:
                                outer = True
                            if a[1] * b[1] < 0 and abs(a[0] - b[0]) < 1e-8 and abs(a[0]) >= half:
                                outer = True
                    self.assertEqual(central, stripe_count != 1)
                    self.assertTrue(outer)
                    positions = [person.ground_pose(40) for person in renderer.people]
                    for position in positions:
                        local = crowd.road_point(params, *position)
                        self.assertTrue(crowd.route_walkable(params, (local,)))
                    renderer.simulation.advance(0)
                    self.assertEqual([person.ground_pose(40) for person in renderer.people], positions)

    def test_corner_crossing_with_default_dog_keeps_clear_and_is_traversed(self):
        params = replace(self.params, mode="cross", sidewalks_enabled=True,
                         depth=3, tilt=0, zoom=14, crowd_count=4,
                         dog_enabled=True, dog_clearance=.9)
        renderer = app.ShotRenderer(params, supersample=1)
        person = renderer.people[0]
        half = params.depth / 2
        route = person.detour[:len(person.detour) // 2 + 1]
        crossing_axis = next((axis for axis in (0, 1)
                              if any(point[axis] < -2 and abs(point[1 - axis]) < half
                                     for point in route)
                              and any(point[axis] > 2 and abs(point[1 - axis]) < half
                                      for point in route)), None)
        self.assertIsNotNone(crossing_axis, route)
        self.assertTrue(crowd.route_walkable(
            params, tuple(crowd.road_point(params, *point) for point in route)))

        person.simulation = None
        person.dir_sign = 1
        step = person.rate / crowd.FRAME_COUNT * crowd.STRIDE_FACTOR * person.height
        person.offset = person.detour_distances[1] + step
        simulation = crowd_simulation.CrowdSimulation(params, [person], dog=renderer.dog)
        simulation.advance(200)
        positions = [person.ground_pose(frame) for frame in range(201)]
        self.assertTrue(any(point[crossing_axis] < -2 for point in positions))
        self.assertTrue(any(point[crossing_axis] > 2 for point in positions))
        self.assertGreaterEqual(min(math.hypot(*point) for point in positions),
                                params.dog_clearance - 1e-8)

    def test_corner_crossing_falls_back_when_dog_clearance_blocks_it(self):
        params = replace(self.params, mode="cross", sidewalks_enabled=True,
                         depth=1, tilt=0, zoom=14, crowd_count=4,
                         dog_enabled=True, dog_clearance=.9)
        renderer = app.ShotRenderer(params, supersample=1)
        for person in renderer.people:
            for start, end in zip(person.detour, person.detour[1:]):
                for axis in (0, 1):
                    self.assertFalse(start[axis] * end[axis] < 0
                                     and abs(start[1 - axis]) <= params.depth / 2
                                     and abs(end[1 - axis]) <= params.depth / 2)
        renderer.simulation.advance(60)
        for person in renderer.people:
            for frame in range(61):
                self.assertGreaterEqual(math.hypot(*person.ground_pose(frame)),
                                        params.dog_clearance - 1e-8)

    def test_dog_routes_without_sidewalks_stay_in_the_crossing_band(self):
        renderer = app.ShotRenderer(replace(
            self.params, dog_enabled=True, crowd_count=6))
        for person in renderer.people:
            self.assertTrue(all(abs(y) <= self.params.depth / 2 + 1e-8
                                for _, y in person.detour))
            for frame in range(91):
                self.assertLessEqual(abs(person.ground_pose(frame)[1]),
                                     self.params.depth / 2 + 1e-8)

    def test_shot_31_crowd_fills_crossing_away_from_dog(self):
        params = replace(
            self.params, width=1080, height=1440, mode="single",
            angle=255.14563106796118, zoom=5.796116504854369,
            tilt=39.07766990291262, stripe_count=0, depth=4.371359223300971,
            sidewalks_enabled=True, grass_enabled=True,
            road_width=18.7378640776699, sidewalk_width=1.6019417475728155,
            crowd_count=71, crowd_seed=127482, crowd_speed=.6237864077669903,
            crowd_personal_space=.0970873786407767,
            crowd_steering_strength=1.2135922330097086,
            dog_enabled=True, dog_clearance=.8446601941747572)
        renderer = app.ShotRenderer(params, supersample=1)
        renderer.simulation.advance(119)
        samples = [person.ground_pose(frame)
                   for frame in (0, 30, 60, 90, 119) for person in renderer.people]
        crossing = [(x, y) for x, y in samples
                    if 2.5 < abs(x) < params.road_width / 2 - 1]
        bins = {min(3, max(0, int((y + params.depth / 2) / (params.depth / 4))))
                for _, y in crossing}
        self.assertEqual(bins, {0, 1, 2, 3})
        self.assertGreaterEqual(sum(abs(y) < .5 for _, y in crossing), 5)
        near_dog = [person.ground_pose(frame)
                    for frame in range(120) for person in renderer.people
                    if abs(person.ground_pose(frame)[0]) < .3]
        self.assertTrue(any(math.hypot(*position) < params.dog_clearance + .3
                            for position in near_dog))
        for person in renderer.people:
            for frame in range(120):
                position = person.ground_pose(frame)
                self.assertGreaterEqual(math.hypot(*position), params.dog_clearance - 1e-8)
                if frame and person.appearance_generation(frame, renderer.route_cam) == (
                        person.appearance_generation(frame - 1, renderer.route_cam)):
                    start = np.array(person.ground_pose(frame - 1))
                    delta = np.array(position) - start
                    fraction = np.clip(-np.dot(start, delta) / max(np.dot(delta, delta), 1e-12), 0, 1)
                    self.assertGreaterEqual(np.linalg.norm(start + fraction * delta),
                                            params.dog_clearance - 1e-8)

    def test_actual_frame_segments_stay_on_sidewalks_and_crossings(self):
        for mode, depth, width in (("single", 5, 1.2),
                                   ("cross", .8, 3), ("cross", 7, 1.2)):
            for angle in (0, 45):
                with self.subTest(mode=mode, depth=depth, width=width, angle=angle):
                    params = replace(
                        self.params, mode=mode, depth=depth, sidewalk_width=width,
                        sidewalks_enabled=True, crowd_count=12, crowd_seed=7,
                        dog_enabled=True, angle=angle)
                    renderer = app.ShotRenderer(params)
                    half, outer = params.road_width / 2, params.road_width / 2 + width
                    for person in renderer.people:
                        previous = person.ground_pose(0)
                        generation = person.appearance_generation(0)
                        for frame in range(1, 91):
                            current = person.ground_pose(frame)
                            current_generation = person.appearance_generation(frame)
                            if current_generation != generation:
                                self.assertTrue(crowd.person_fully_hidden(
                                    person, renderer.route_cam, previous, generation=generation))
                                self.assertTrue(crowd.person_fully_hidden(
                                    person, renderer.route_cam, current,
                                    generation=current_generation))
                                previous, generation = current, current_generation
                                continue
                            for fraction in (.25, .5, .75, 1):
                                scene_x, scene_y = (a + (b - a) * fraction
                                                    for a, b in zip(previous, current))
                                x, y = map(abs, crowd.road_point(params, scene_x, scene_y))
                                if mode == "single":
                                    valid = (half <= x <= outer
                                             or x <= half and y <= depth / 2)
                                else:
                                    valid = (
                                        x >= half and y >= half and min(x, y) <= outer
                                        or x <= half and half <= y <= half + depth
                                        or y <= half and half <= x <= half + depth
                                        or (abs(scene_x) <= half * math.sqrt(2)
                                            and abs(scene_y) <= depth / 2)
                                        or (abs(scene_y) <= half * math.sqrt(2)
                                            and abs(scene_x) <= depth / 2))
                                self.assertTrue(valid, (frame, x, y))
                            previous = current

    def test_horizon_routes_use_valid_hidden_corner_exits(self):
        params = replace(self.params, width=320, height=240, mode="cross",
                         sidewalks_enabled=True, crowd_count=4, angle=0, tilt=60)
        renderer = app.ShotRenderer(params)
        for person in renderer.people:
            self.assertEqual(person._detour_hidden_endpoints(renderer.route_cam),
                             (True, True))

    def test_seeded_coverage_uses_center_and_all_width_bands(self):
        for sidewalks in (False, True):
            renderer = app.ShotRenderer(replace(self.params, sidewalks_enabled=sidewalks,
                                                crowd_count=60))
            crossing = [person.ground_pose(frame)
                        for frame in range(0, 121, 12) for person in renderer.people
                        if abs(person.ground_pose(frame)[0]) < 4]
            self.assertGreater(sum(abs(y) < 1 for _, y in crossing), 5)
            bins = {min(3, max(0, int((y + 3.5) / 1.75))) for _, y in crossing}
            self.assertEqual(bins, {0, 1, 2, 3})

    def test_single_road_sidewalk_routes_fit_inside_the_crossing(self):
        params = replace(
            app.Params(width=1080, height=1440), mode="single", depth=5.427184466019417,
            road_width=9.446601941747572, sidewalk_width=1.6019417475728155,
            sidewalks_enabled=True, crowd_seed=191751, crowd_count=5,
            crowd_speed=.47694174757281554, dog_enabled=True, dog_clearance=.9,
            zoom=1.4611650485436893, angle=152.0388349514563, tilt=45.19417475728156)
        renderer = app.ShotRenderer(params, supersample=1)
        for person in renderer.people:
            lateral_limit = max(0, params.depth / 2 - person.height * .15)
            for x, y in person.detour:
                if abs(x) <= params.road_width / 2:
                    self.assertLessEqual(abs(y), lateral_limit + 1e-8)

    def test_seeded_single_and_cross_traffic_halves_severe_overlap(self):
        for mode in ("single", "cross"):
            for seed in (1, 7, 19):
                with self.subTest(mode=mode, seed=seed):
                    renderer = app.ShotRenderer(replace(
                        self.params, mode=mode, crowd_count=30, crowd_seed=seed))
                    renderer.simulation.advance(120)
                    baseline = actual = 0
                    for frame in range(121):
                        guides = [renderer.simulation.guide_pose(index, frame)
                                  for index in range(len(renderer.people))]
                        positions = [person.ground_pose(frame) for person in renderer.people]
                        for i, first in enumerate(renderer.people):
                            for j, second in enumerate(renderer.people[i + 1:], i + 1):
                                threshold = (first.height + second.height) * .1
                                baseline += math.dist(guides[i], guides[j]) < threshold
                                actual += math.dist(positions[i], positions[j]) < threshold
                    self.assertGreater(baseline, 0)
                    self.assertLessEqual(actual, baseline * .5)

    def test_automatic_count_is_a_maximum_in_the_reported_clearing_case(self):
        params = app.Params(width=320, height=240, zoom=10, depth=7,
                            crowd_count=3, crowd_speed=3, dog_enabled=False)
        renderer = app.ShotRenderer(params, supersample=1)
        population = renderer.people
        counts = [renderer.simulation.visible_count(frame, renderer.cam, target=3)
                  for frame in range(241)]
        self.assertEqual(len(population), 3)
        self.assertEqual(renderer.simulation.people, tuple(population))
        self.assertEqual(renderer.simulation.agents[:len(population)], tuple(population))
        self.assertLessEqual(max(counts), 3)
        self.assertIsNone(renderer.simulation.visibility_warning)

    def test_replacements_change_appearance_only_after_offscreen_handoff(self):
        renderer = app.ShotRenderer(replace(
            self.params, width=320, height=240, zoom=10, crowd_count=3,
            crowd_speed=3), supersample=1)
        for person in renderer.people:
            previous = person.appearance_generation(0, renderer.cam)
            changes = 0
            for frame in range(1, 241):
                generation = person.appearance_generation(frame, renderer.cam)
                if generation == previous:
                    continue
                changes += 1
                self.assertEqual(
                    crowd.projected_visible_count((person,), renderer.cam, frame), 0)
                previous = generation
            self.assertGreater(changes, 0)

    def test_route_wraps_only_after_steered_walkers_fully_leave_the_frame(self):
        # Steering moves walkers across the band, so a wrap must not happen
        # while any lateral position at the route end is still in frame.
        for mode in ("single", "cross"):
            with self.subTest(mode=mode):
                renderer = app.ShotRenderer(replace(
                    self.params, width=320, height=240, zoom=4, depth=5, mode=mode,
                    crowd_count=8, crowd_speed=2, crowd_seed=11, angle=0, tilt=45),
                    supersample=1)
                for index, person in enumerate(renderer.people):
                    previous = None
                    for frame in range(200):
                        pose = renderer.simulation.pose(index, frame)
                        visible = crowd.projected_person_visible(
                            person, renderer.cam, pose[:2], pose[2:4])
                        if previous is not None and (visible or previous[1]):
                            self.assertLessEqual(math.dist(previous[0], pose[:2]),
                                                 person.height, (index, frame))
                        previous = pose[:2], visible

    def test_partial_sprite_at_frame_edge_cannot_be_replaced(self):
        params = replace(self.params, width=320, height=240, angle=0)
        cam = app.Camera(params, params.width, params.height)
        walker = self.person()
        walker.camera = cam
        depth, _, _, _ = crowd._walker_projection(cam, 0, 0, walker.height)
        x = (cam.w / 2 + 1) * max(depth, cam.dist / 4) / cam.focal
        crowd.prepare_traversals(walker, cam, params.crowd_personal_space)
        walker.traversals = tuple(replace(route, exit_distance=0)
                                  for route in walker.traversals)
        simulation = crowd_simulation.CrowdSimulation(params, [walker])
        simulation.positions[0] = (x, 0)
        self.assertGreater(crowd._walker_projection(
            cam, *simulation.positions[0], walker.height)[1], cam.w)
        simulation._handoff(0, 0)
        self.assertTrue(crowd.projected_person_visible(
            walker, cam, simulation.positions[0]))
        self.assertEqual(simulation.appearance_generations[0], 0)
        _, _, _, pixel_h = crowd._walker_projection(cam, 0, 0, walker.height)
        simulation.positions[0, 0] = (
            cam.w / 2 + 15 * pixel_h / self.sprite.height) * depth / cam.focal
        wide_sprite = Image.new("RGBA", (60, 40), "black")
        with patch.object(walker, "motion_frames",
                          return_value=([wide_sprite] * 12, (30, 40))):
            simulation._handoff(0, 0)
            self.assertTrue(crowd.projected_person_visible(
                walker, cam, simulation.positions[0]))
            self.assertEqual(simulation.appearance_generations[0], 0)
        simulation.positions[0, 0] += 20
        simulation._handoff(0, 1)
        simulation._record(1)
        self.assertFalse(crowd.projected_person_visible(
            walker, cam, simulation.positions[0]))
        self.assertEqual(simulation.appearance_generations[0], 1)

    def test_visible_only_route_reports_missing_hidden_boundaries(self):
        renderer = app.ShotRenderer(replace(self.params, crowd_count=1))
        person = renderer.people[0]
        person.set_detour(((-2, -2), (2, -2), (2, 2), (-2, 2), (-2, -2)))
        with self.assertRaisesRegex(ValueError, "fully offscreen entrance and exit"):
            crowd.prepare_traversals(person, renderer.route_cam,
                                     renderer.p.crowd_personal_space)

    def test_detour_replacements_change_only_at_each_hidden_endpoint(self):
        renderer = app.ShotRenderer(replace(
            self.params, width=320, height=240, zoom=10, crowd_count=1))
        person = renderer.people[0]
        person.simulation = None
        cases = (((0, 0), (20, 0), (False, True)),
                 ((-20, 0), (0, 0), (True, False)))
        for start, far, expected_hidden in cases:
            person.detour = ()
            person.detour_distances = ()
            person.offset = 0
            person.set_detour((start, far, start))
            person.offset = 0
            self.assertEqual(person._detour_hidden_endpoints(renderer.cam),
                             expected_hidden)
            crowd.prepare_traversals(person, renderer.route_cam,
                                     renderer.p.crowd_personal_space)
            simulation = crowd_simulation.CrowdSimulation(renderer.p, [person])
            previous = person.appearance_generation(0, renderer.cam)
            changes = 0
            for frame in range(1, 601):
                generation = person.appearance_generation(frame, renderer.cam)
                if generation == previous:
                    continue
                changes += 1
                self.assertEqual(
                    crowd.projected_visible_count((person,), renderer.cam, frame), 0)
                previous = generation
            self.assertGreater(changes, 0)
            person.simulation = None

    def test_density_stays_high_in_every_shot_window(self):
        for mode, sidewalks in (("single", False), ("single", True),
                                 ("cross", False), ("cross", True)):
            with self.subTest(mode=mode, sidewalks=sidewalks):
                params = replace(self.params, width=320, height=240, crowd_count=12,
                                 mode=mode, sidewalks_enabled=sidewalks, crowd_seed=7)
                renderer = app.ShotRenderer(params, supersample=1)
                counts = [renderer.simulation.visible_count(frame, renderer.cam)
                          for frame in range(241)]
                self.assertLessEqual(max(counts), params.crowd_count)
                for start in range(0, 240, 48):
                    self.assertGreaterEqual(sum(counts[start:start + 48]) / 48,
                                            params.crowd_count * .8, (start, counts))
                self.assertGreater(sum(renderer.simulation.appearance_generations), 12)

    def test_small_crowd_replenishes_without_prolonged_empty_frames(self):
        renderer = app.ShotRenderer(replace(
            self.params, width=320, height=240, crowd_count=3, crowd_speed=3))
        empty_run = 0
        for frame in range(241):
            count = renderer.simulation.visible_count(frame, renderer.cam)
            empty_run = empty_run + 1 if count == 0 else 0
            self.assertLessEqual(empty_run, 4)
        self.assertTrue(np.all(renderer.simulation.appearance_generations > 3))

    def test_delayed_exit_recovers_after_the_finite_guide_finishes(self):
        params = replace(self.params, width=320, height=240, crowd_count=1,
                         crowd_steering_strength=0)
        walker = self.person()
        walker.camera = app.Camera(params, params.width, params.height)
        crowd.prepare_traversals(walker, walker.camera, params.crowd_personal_space)
        simulation = crowd_simulation.CrowdSimulation(params, [walker])
        traversal = walker.traversals[0]
        step = walker.rate / crowd.FRAME_COUNT * crowd.STRIDE_FACTOR * walker.height
        simulation.clock[0] = (traversal.distances[-1] - walker.offset) / step + 1
        simulation.offsets[0] = (-2, 0)
        simulation.positions[0] = np.array(traversal.route[-1]) + simulation.offsets[0]
        self.assertTrue(crowd.projected_person_visible(
            walker, walker.camera, simulation.positions[0]))
        simulation.advance(120)
        self.assertGreater(simulation.appearance_generations[0], 0)

    def test_crosswalk_sidewalk_handoffs_keep_the_count_maximum(self):
        params = app.Params(width=320, height=240, zoom=10, depth=7,
                            crowd_count=3, crowd_speed=3, dog_enabled=False,
                            crowd_seed=7, mode="cross", sidewalks_enabled=True)
        with patch.object(crowd, "_build_frames",
                          return_value=([self.sprite] * 12, (10, 40))):
            renderer = app.ShotRenderer(params, supersample=1)
        counts = [renderer.simulation.visible_count(frame, renderer.cam, 3)
                  for frame in range(181)]
        self.assertEqual(len(renderer.people), 3)
        self.assertLessEqual(max(counts), 3)
        self.assertIsNone(renderer.simulation.visibility_warning)

    def test_long_shot_keeps_the_count_maximum(self):
        params = app.Params(width=320, height=240, zoom=10, depth=7,
                            crowd_count=3, crowd_speed=3, dog_enabled=False,
                            crowd_seed=7, anim_duration=1001 / 12)
        renderer = app.ShotRenderer(params, supersample=1)
        counts = [renderer.simulation.visible_count(frame, renderer.cam, 3)
                  for frame in range(1001)]
        self.assertLessEqual(max(counts), 3)

    def test_blocked_automatic_walker_holds_without_teleporting(self):
        walker = self.person()
        simulation = crowd_simulation.CrowdSimulation(self.params, [walker])
        initial = walker.ground_pose(0)
        simulation._allowed = lambda *args: False
        simulation.advance(self.params.anim_fps - 1)
        self.assertIsNone(simulation.visibility_warning)
        snapshot = simulation._snapshot()
        simulation.advance(self.params.anim_fps)
        self.assertEqual(walker.ground_pose(self.params.anim_fps), initial)
        self.assertEqual(simulation.clock_at(0, self.params.anim_fps), 0)
        self.assertIn("could not follow its route", simulation.visibility_warning)
        simulation.motion_warning = None
        simulation._restore(snapshot)
        simulation.advance(self.params.anim_fps)
        self.assertIn("could not follow its route", simulation.visibility_warning)

    def test_visibility_summary_accepts_under_limit_counts_and_reports_excess(self):
        summary = crowd_simulation.VisibilitySummary()
        summary.observe(12, 1, 3)
        summary.observe(7, 2, 3)
        summary.observe(20, 3, 3)
        self.assertIsNone(summary.warning)
        summary.observe(21, 4, 3)
        self.assertEqual(summary.first_excess, (21, 4))
        self.assertEqual((summary.maximum_count, summary.maximum_frame), (4, 21))
        self.assertIn("maximum of 3 exceeded at frame 22", summary.warning)
        self.assertIn("maximum observed was 4 at frame 22", summary.warning)
        self.assertEqual(summary.frames_checked, 4)
        summary.observe(1, 1, 2)
        self.assertEqual(summary.target, 2)
        self.assertIsNone(summary.first_excess)

    def test_automatic_rate_preserves_world_speed_across_fps(self):
        twelve = app.ShotRenderer(replace(self.params, crowd_count=3, anim_fps=12))
        six = app.ShotRenderer(replace(self.params, crowd_count=3, anim_fps=6))
        self.assertAlmostEqual(twelve.people[0].rate * 12,
                               six.people[0].rate * 6)

    def test_count_caps_zero_single_and_dense_crowds_with_independent_custom_walkers(self):
        custom = (crowd.CustomPedestrian("fixed", ((0, 0),)),)
        for mode, sidewalks in (("single", False), ("single", True), ("cross", True)):
            for count in (0, 1, 3, 30):
                with self.subTest(mode=mode, sidewalks=sidewalks, count=count):
                    renderer = app.ShotRenderer(replace(
                        self.params, mode=mode, sidewalks_enabled=sidewalks,
                        crowd_count=count, custom_pedestrians=custom))
                    self.assertEqual(len(renderer.people), count)
                    self.assertEqual(len(renderer.custom), 1)
                    for frame in range(61):
                        self.assertLessEqual(renderer.simulation.visible_count(
                            frame, renderer.cam, count), count)

    def test_replacement_sprite_cache_is_bounded(self):
        person = app.ShotRenderer(replace(self.params, crowd_count=1)).people[0]
        for generation in range(1, 20):
            person.frames_for_generation(generation)
        self.assertLessEqual(len(person.replacement_frames), 4)

    def test_cached_random_access_and_render_resolution_agree(self):
        p = replace(self.params, crowd_count=6)
        first = app.ShotRenderer(p, supersample=1)
        second = app.ShotRenderer(p, 160, 214, supersample=1)
        first.simulation.advance(40)
        cached = first.simulation.history[20].copy()
        for frame in (40, 0, 20, 10, 40):
            for a, b in zip(first.people, second.people):
                np.testing.assert_allclose(a.ground_pose(frame), b.ground_pose(frame), atol=.05)
        np.testing.assert_array_equal(cached, first.simulation.history[20])
        self.assertEqual(first.frame(20).tobytes(), first.frame(20).tobytes())
        first.simulation.advance(300)
        self.assertLessEqual(len(first.simulation.history), 256)
        first.simulation.advance(20)
        np.testing.assert_array_equal(cached, first.simulation.history[20])
        self.assertEqual(first.simulation._latest, 300)

    def test_handoff_state_survives_checkpoint_eviction_and_resolution_changes(self):
        params = replace(self.params, width=320, height=240, crowd_count=2,
                         crowd_speed=3, sidewalks_enabled=True, mode="cross")
        renderer = app.ShotRenderer(params, supersample=1)
        preview = app.ShotRenderer(params, 160, 120, supersample=1)
        expected = {}
        for frame in (0, 20, 60, 130, 300):
            renderer.simulation.advance(frame)
            expected[frame] = renderer.simulation.history[frame].copy()
        self.assertGreater(sum(expected[300][:, 6]), 5)
        renderer.simulation.advance(4300)
        self.assertEqual(len(renderer.simulation.checkpoints), 32)
        self.assertNotIn(128, renderer.simulation.checkpoints)
        for frame in (130, 0, 300, 20, 60):
            renderer.simulation.advance(frame)
            preview.simulation.advance(frame)
            np.testing.assert_array_equal(renderer.simulation.history[frame], expected[frame])
            np.testing.assert_array_equal(preview.simulation.history[frame], expected[frame])
        self.assertEqual(renderer.simulation._latest, 4300)

    def test_settings_defaults_roundtrip_and_cancellation(self):
        values = json.loads(json.dumps(asdict(replace(
            self.params, crowd_personal_space=.6, crowd_steering_strength=1.4))))
        decoded = app.decode_params(values)
        self.assertEqual(decoded.crowd_personal_space, .6)
        self.assertEqual(decoded.crowd_steering_strength, 1.4)
        del values["crowd_personal_space"], values["crowd_steering_strength"]
        decoded = app.decode_params(values)
        self.assertEqual(decoded.crowd_personal_space, app.Params().crowd_personal_space)
        for name in ("crowd_personal_space", "crowd_steering_strength"):
            with self.assertRaises(ValueError):
                app.validate_project_params(replace(self.params, **{name: -1}))
        simulation = crowd_simulation.CrowdSimulation(self.params, [self.person()])
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            simulation.advance(100, cancelled)
        self.assertEqual(len(simulation.history), 1)


class CrowdArtworkTests(unittest.TestCase):
    def test_real_sprites_keep_camera_aware_crowd_populated(self):
        params = app.Params(width=320, height=240, zoom=10, depth=7, crowd_count=12,
                            crowd_seed=7, mode="cross", sidewalks_enabled=True,
                            dog_enabled=False)
        renderer = app.ShotRenderer(params, supersample=1)
        half = params.road_width / 2
        crossing = 0
        for person in renderer.people:
            for start, end in zip(person.detour, person.detour[1:]):
                middle = tuple((a + b) / 2 for a, b in zip(start, end))
                if min(map(abs, crowd.road_point(params, *middle))) < half:
                    crossing += 1
                    break
        self.assertGreater(crossing, len(renderer.people) / 2)
        self.assertLess(crossing, len(renderer.people))
        counts = [renderer.simulation.visible_count(frame, renderer.cam)
                  for frame in range(241)]
        self.assertLessEqual(max(counts), params.crowd_count)
        for start in range(0, 240, 48):
            self.assertGreaterEqual(sum(counts[start:start + 48]) / 48,
                                    params.crowd_count * .8)


class MotionPreviewTests(unittest.TestCase):
    def setUp(self):
        sprite = Image.new("RGBA", (20, 40), "black")
        frames = patch.object(crowd, "_build_frames",
                              return_value=([sprite] * 12, (10, 40)))
        frames.start()
        self.addCleanup(frames.stop)
        self.params = app.Params(width=320, height=427, depth=7, zoom=10,
                                 crowd_count=4, dog_enabled=False)

    def test_motion_matches_full_compositor_positions_and_walking_distance(self):
        custom = (crowd.CustomPedestrian("walking", ((-3, 2), (3, 2)), walk_duration=60),
                  crowd.CustomPedestrian("imported", ((3, 3), (3, -3)), walk_duration=80,
                                         side_walk_folder="missing"),
                  crowd.CustomPedestrian("fixed", ((-3, -2),), side_walk_folder="missing"))
        for mode, sidewalks in (("single", False), ("cross", True)):
            p = replace(self.params, mode=mode, sidewalks_enabled=sidewalks,
                        dog_enabled=True, custom_pedestrians=custom)
            full, motion = app.ShotRenderer(p), app.ShotRenderer(p)
            for frame in (0, 20, 50, 10):
                rendered = []

                def compose(image, cam, people, number, dog, **kwargs):
                    rendered.extend((*person.ground_pose(number),
                                     person.simulation.pose(person.simulation_index, number)[4])
                                    for person in people)
                    rendered.extend((pose[0], pose[1], pose[4])
                                    for pose in (walker.pose(number) for walker in kwargs["custom"]))

                drawn = []
                def draw(draw, cam, pose, height, phase, color, detail):
                    if color != "#f6a482":
                        drawn.append((pose[0], pose[1], pose[4]))

                with patch.object(crowd, "draw_frame", side_effect=compose), \
                        patch.object(app, "_draw_motion_person", side_effect=draw):
                    full.compose(Image.new("RGB", (320, 427)), frame)
                    motion.motion_frame(frame, "Simple bodies", True)
                np.testing.assert_allclose(sorted(drawn), sorted(rendered), atol=1e-10)

    def test_motion_bypasses_art_and_preserves_background_cache(self):
        with patch.object(app, "_PREVIEW_RENDERER", None):
            with patch.object(app, "render", side_effect=AssertionError("textured render")), \
                    patch.object(crowd, "draw_frame", side_effect=AssertionError("sprite drawing")), \
                    patch.object(app, "_building_fragments", side_effect=AssertionError("facades")):
                background, image = app._motion_preview_images(
                    self.params, 320, 427, 5, "Arrows", False)
                bodies = app._motion_preview_images(
                    self.params, 320, 427, 5, "Simple bodies", True)[1]
            self.assertIsNone(app._PREVIEW_RENDERER.background)
            self.assertNotEqual(image.tobytes(), bodies.tobytes())
            full_background = Image.new("RGB", (320, 427), "red")
            with patch.object(app, "render", return_value=full_background), \
                    patch.object(crowd, "draw_frame"):
                full = app._preview_images(self.params, 320, 427, 5)
            self.assertEqual(full[1].tobytes(), full_background.tobytes())
            self.assertEqual(background.tobytes(), app._PREVIEW_RENDERER.motion_background.tobytes())

    def test_trails_and_frames_survive_eviction_seeks_and_detail_switches(self):
        renderer = app.ShotRenderer(self.params)
        expected = renderer.motion_frame(30, "Simple bodies", True).tobytes()
        trails = renderer.motion_trails(30)
        renderer.motion_frame(310, "Arrows", False)
        self.assertEqual(expected, renderer.motion_frame(30, "Simple bodies", True).tobytes())
        self.assertEqual(trails, renderer.motion_trails(30))
        self.assertEqual(renderer.motion_trails(0), [[] for _ in renderer.people])
        reference = app.ShotRenderer(self.params)
        self.assertEqual(renderer.motion_trails(30), reference.motion_trails(30))
        self.assertEqual(renderer.motion_frame(0).tobytes(), reference.motion_frame(0).tobytes())

    def test_trails_break_at_respawn_and_near_plane(self):
        renderer = app.ShotRenderer(replace(self.params, crowd_count=1, anim_fps=6,
                                           ))
        person = renderer.people[0]
        with patch.object(renderer, "motion_poses", return_value=((0, 0, 1, 0, 0),)), \
                patch.object(person, "appearance_generation", side_effect=lambda frame: int(frame >= 6)):
            segments = renderer.motion_trails(12)[0]
        self.assertEqual(len(segments), 11)
        with patch.object(renderer, "motion_poses", return_value=((0, 0, 1, 0, 0),)), \
                patch.object(renderer.cam, "to_cam",
                             side_effect=lambda x, y: (0, 0, 0)), \
                patch.object(person, "appearance_generation", return_value=0):
            self.assertEqual(renderer.motion_trails(12)[0], [])

    def test_dog_follow_and_petting_use_actual_positions_without_fake_walking(self):
        spec = crowd.CustomPedestrian("petter", ((-2, 1), (-1, 1)),
                                      walk_duration=4, pet_dog=True, pet_seconds=.5)
        p = replace(self.params, crowd_enabled=False, dog_enabled=True,
                    custom_pedestrians=(spec,))
        renderer = app.ShotRenderer(p)
        interaction = renderer.interaction
        for frame in (interaction.pet_start + 1, interaction.return_start + 3):
            poses = {}
            with patch.object(app, "_draw_motion_person",
                              side_effect=lambda draw, cam, pose, h, phase, color, detail:
                              poses.update({color: pose})):
                renderer.motion_frame(frame, "Simple bodies", True)
            self.assertEqual(poses["#f6a482"][:2], interaction.dog_pose(frame)[:2])
            self.assertEqual(poses["#ffc56b"][:2], interaction.pose(frame)[:2])
            if interaction.petting(frame):
                self.assertEqual(poses["#ffc56b"][2:4], (0, 0))

    def test_dog_radius_ring_matches_simulation_obstacle(self):
        p = replace(self.params, crowd_enabled=False, dog_enabled=True, dog_clearance=1.5)
        renderer = app.ShotRenderer(p)
        (cx, cy), radius = renderer.simulation._obstacles(0)[0]
        lines = []
        with patch.object(app.ImageDraw.ImageDraw, "line",
                          side_effect=lambda xy, **kw: lines.append((xy, kw["fill"]))), \
                patch.object(app, "_draw_motion_person"):
            renderer.motion_frame(0)
        ring = [xy for xy, fill in lines if fill == "#f6a482"]
        self.assertGreater(len(ring), 40)
        edge = renderer.cam.project(renderer.cam.to_cam(cx + radius, cy))
        self.assertTrue(any(np.allclose(start, edge) for start, _ in ring))
        hidden = app.ShotRenderer(replace(p, dog_clearance=0))
        with patch.object(app.ImageDraw.ImageDraw, "line") as line, \
                patch.object(app, "_draw_motion_person"):
            hidden.motion_frame(0)
        self.assertFalse(any(c.kwargs.get("fill") == "#f6a482" for c in line.call_args_list))

    def test_flat_scene_and_body_rendering_handle_all_camera_extremes(self):
        for tilt in (0, 70):
            for angle in (0, 90, 180, 270):
                p = replace(self.params, tilt=tilt, angle=angle, mode="cross",
                            sidewalks_enabled=True, grass_enabled=True, sky_enabled=True,
                            camera_shift=75)
                renderer = app.ShotRenderer(p)
                for detail in ("Arrows", "Simple bodies"):
                    image = renderer.motion_frame(20, detail, True)
                    self.assertEqual(image.size, (320, 427))
                    self.assertIsNotNone(image.getbbox())

    def test_building_footprints_keep_the_same_blocking_routes_without_facades(self):
        settings = replace(self.params.building_settings, enabled=True, count=1,
                           min_upper_floors=0, max_upper_floors=0)
        p = replace(self.params, zoom=20, depth=3, sidewalks_enabled=True,
                    building_settings=settings)
        p.buildings = app.building_geometry.generate_buildings(app.building_layout_settings(p))
        full, motion = app.ShotRenderer(p), app.ShotRenderer(p)
        with patch.object(app, "_building_fragments", side_effect=AssertionError("facades")), \
                patch.object(app, "render", side_effect=AssertionError("artwork")):
            image = motion.motion_frame(40, "Simple bodies", True)
        np.testing.assert_allclose(
            [pose[:2] for pose in motion.motion_poses(40)],
            [person.ground_pose(40) for person in full.people])
        self.assertTrue(np.any(np.all(np.asarray(image) == (83, 89, 101), axis=2)))


if __name__ == "__main__":
    unittest.main()
