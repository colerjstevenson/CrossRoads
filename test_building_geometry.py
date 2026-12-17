import pickle
import unittest
from dataclasses import FrozenInstanceError, replace

from building_geometry import (
    BuildingInstance,
    BuildingSettings,
    align_to_sidewalk,
    building_facings,
    building_footprint,
    find_route_conflicts,
    generate_buildings,
    is_cutaway,
    validate_buildings,
    validate_route,
    visible_buildings,
)


class BuildingSettingsTests(unittest.TestCase):
    def test_frozen_picklable_and_serializable_records(self):
        settings = BuildingSettings(seed=19, road_mode="cross", count=2)
        buildings = generate_buildings(settings)
        self.assertEqual(pickle.loads(pickle.dumps(settings)), settings)
        self.assertEqual(pickle.loads(pickle.dumps(buildings[0])), buildings[0])
        self.assertEqual(BuildingSettings.from_dict(settings.to_dict()), settings)
        self.assertEqual(BuildingInstance.from_dict(buildings[0].to_dict()), buildings[0])
        with self.assertRaises(FrozenInstanceError):
            settings.seed = 20
        with self.assertRaises(FrozenInstanceError):
            buildings[0].x = 100
        self.assertEqual(set(settings.to_dict()), set(settings.__dataclass_fields__))
        self.assertEqual(set(buildings[0].to_dict()), set(buildings[0].__dataclass_fields__))

    def test_decode_uses_defaults_but_rejects_unknown_fields(self):
        self.assertEqual(BuildingSettings.from_dict({"seed": 3}).seed, 3)
        legacy = BuildingInstance.from_dict({
            "building_id": "old", "x": 8, "y": 8, "facing": "south",
            "road_axis": "x", "upper_floors": 1,
        })
        self.assertFalse(legacy.corner)
        with self.assertRaisesRegex(ValueError, "Unknown BuildingSettings"):
            BuildingSettings.from_dict({"mystery": 1})
        with self.assertRaisesRegex(ValueError, "Unknown BuildingInstance"):
            BuildingInstance.from_dict({
                "building_id": "id", "x": 0, "y": 0, "facing": "north",
                "road_axis": "x", "upper_floors": 1, "mystery": 1,
            })

    def test_invalid_settings_and_instances_are_rejected(self):
        for kwargs, message in (
            ({"count": 0}, "count"),
            ({"spacing": -1}, "spacing"),
            ({"spacing": float("nan")}, "spacing"),
            ({"min_upper_floors": 3, "max_upper_floors": 2}, "min_upper_floors"),
            ({"road_mode": "diagonal"}, "road_mode"),
            ({"enabled": 1}, "enabled"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                BuildingSettings(**kwargs)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            BuildingInstance("", 0, 0, "north", "x", 1)
        with self.assertRaisesRegex(ValueError, "requires north/south"):
            BuildingInstance("id", 0, 0, "north", "y", 1)


class BuildingGenerationTests(unittest.TestCase):
    def test_alignment_tracks_road_and_sidewalk_without_replacing_designs(self):
        for mode, axis in (("single", "x"), ("single", "y"), ("cross", "y")):
            with self.subTest(mode=mode, axis=axis):
                settings = BuildingSettings(road_mode=mode, road_axis=axis, count=2)
                buildings = generate_buildings(settings)
                buildings = (replace(buildings[0], window_style=2, wall_color="#123456",
                                     manually_edited=True),) + buildings[1:]
                wider = replace(settings, road_width=10, sidewalk_width=3)
                moved = align_to_sidewalk(buildings, settings, wider)
                validate_buildings(moved, wider)
                for original, updated in zip(buildings, moved):
                    self.assertEqual(replace(updated, x=original.x, y=original.y), original)
                    rect = building_footprint(updated, wider)
                    edge = wider.road_width / 2 + wider.sidewalk_width
                    if updated.road_axis == "y":
                        near = -rect[2] if updated.facing == "east" else rect[0]
                    else:
                        near = -rect[3] if updated.facing == "north" else rect[1]
                    self.assertAlmostEqual(near, edge + wider.road_clearance)
                restored = align_to_sidewalk(moved, wider, settings)
                for original, updated in zip(buildings, restored):
                    self.assertAlmostEqual(original.x, updated.x)
                    self.assertAlmostEqual(original.y, updated.y)
                    self.assertEqual(replace(updated, x=original.x, y=original.y), original)

    def test_cross_alignment_keeps_row_spacing_when_depth_changes(self):
        settings = BuildingSettings(road_mode="cross", count=3)
        buildings = generate_buildings(settings)
        deeper = replace(settings, depth=8)
        moved = align_to_sidewalk(buildings, settings, deeper)
        validate_buildings(moved, deeper)
        self.assertAlmostEqual(moved[1].x - moved[0].x, buildings[1].x - buildings[0].x)

    def test_alignment_of_touching_cross_rows_does_not_report_rounding_overlap(self):
        settings = BuildingSettings(road_mode="cross", road_width=1, sidewalk_width=0,
                                    spacing=0, count=3)
        buildings = generate_buildings(settings)
        wider = replace(settings, sidewalk_width=3.37)
        moved = align_to_sidewalk(buildings, settings, wider)
        validate_buildings(moved, wider)
        overlapping = (moved[0], replace(moved[1], x=moved[0].x - settings.front_width + .001))
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_buildings(overlapping, wider)

    def test_alignment_with_zero_clearance_does_not_report_rounding_intrusion(self):
        settings = BuildingSettings(road_axis="y", road_width=1, sidewalk_width=0,
                                    road_clearance=0, count=1)
        buildings = generate_buildings(settings)
        wider = replace(settings, sidewalk_width=.8)
        moved = align_to_sidewalk(buildings, settings, wider)
        validate_buildings(moved, wider)
        intruding = (replace(moved[0], x=moved[0].x + .001),)
        with self.assertRaisesRegex(ValueError, "road or sidewalk"):
            validate_buildings(intruding, wider)

    def test_single_road_generation_is_seeded_and_stays_outside_road(self):
        settings = BuildingSettings(seed=42, count=3, spacing=0.5)
        first = generate_buildings(settings)
        second = generate_buildings(settings)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertEqual(len({building.building_id for building in first}), 6)
        self.assertEqual(first, generate_buildings(BuildingSettings(seed=42, count=3,
                                                                     spacing=0.5)))
        self.assertNotEqual(
            {building.building_id for building in first},
            {building.building_id for building in generate_buildings(
                BuildingSettings(seed=43, count=3, spacing=0.5))},
        )
        self.assertTrue(all(settings.min_upper_floors <= building.upper_floors
                            <= settings.max_upper_floors for building in first))
        validate_buildings(first, settings)
        for building in first:
            left, bottom, right, top = building_footprint(building, settings)
            self.assertGreaterEqual(left, -1000)
            self.assertGreater(right, left)
            if building.facing == "north":
                self.assertLessEqual(top, -(settings.road_width / 2
                                            + settings.sidewalk_width))
            else:
                self.assertGreaterEqual(bottom, settings.road_width / 2
                                        + settings.sidewalk_width)

    def test_single_road_axis_y_uses_east_and_west_rows(self):
        settings = BuildingSettings(road_axis="y", count=2)
        buildings = generate_buildings(settings)
        self.assertEqual({building.road_axis for building in buildings}, {"y"})
        self.assertEqual({building.facing for building in buildings}, {"east", "west"})
        for building in buildings:
            left, _, right, _ = building_footprint(building, settings)
            if building.facing == "east":
                self.assertLess(right, 0)
            else:
                self.assertGreater(left, 0)

    def test_cross_mode_creates_eight_nonoverlapping_arms_and_four_corners(self):
        settings = BuildingSettings(seed=7, road_mode="cross", count=2)
        buildings = generate_buildings(settings)
        self.assertEqual(len(buildings), 20)
        self.assertEqual({building.road_axis for building in buildings}, {"x", "y"})
        self.assertEqual({building.facing for building in buildings},
                         {"north", "south", "east", "west"})
        validate_buildings(buildings, settings)
        for first_index, first in enumerate(buildings):
            a = building_footprint(first, settings)
            for second in buildings[first_index + 1:]:
                b = building_footprint(second, settings)
                self.assertFalse(a[0] < b[2] and a[2] > b[0]
                                 and a[1] < b[3] and a[3] > b[1])

    def test_corner_fronts_meet_at_both_street_edges(self):
        settings = BuildingSettings(road_mode="cross", count=1, depth=8, front_width=3)
        buildings = generate_buildings(settings)
        corners = tuple(b for b in buildings if b.corner)
        self.assertEqual(len(corners), 4)
        edge = settings.road_width / 2 + settings.sidewalk_width + settings.road_clearance
        for building in corners:
            rect = building_footprint(building, settings)
            self.assertAlmostEqual(rect[2] - rect[0], settings.depth)
            self.assertAlmostEqual(rect[3] - rect[1], settings.depth)
            self.assertAlmostEqual(min(abs(rect[0]), abs(rect[2])), edge)
            self.assertAlmostEqual(min(abs(rect[1]), abs(rect[3])), edge)
            self.assertEqual(set(building_facings(building)), {
                "north" if building.y < 0 else "south",
                "east" if building.x < 0 else "west",
            })
        validate_buildings(buildings, settings)

    def test_seeded_wall_and_facade_choices_are_stable(self):
        settings = BuildingSettings(seed=0, count=6)
        buildings = generate_buildings(settings)
        self.assertEqual(buildings, generate_buildings(settings))
        self.assertGreater(len({building.wall_phase for building in buildings}), 1)
        self.assertGreater(len({building.window_style for building in buildings}), 1)
        colors = {building.wall_color for building in buildings}
        self.assertGreater(len(colors), 1)
        self.assertTrue(all(color and color.startswith("#") for color in colors))

    def test_invalid_custom_placements_raise_instead_of_being_dropped(self):
        settings = BuildingSettings(count=1)
        on_road = BuildingInstance("on-road", 0, 0, "north", "x", 1)
        with self.assertRaisesRegex(ValueError, "road or sidewalk"):
            validate_buildings((on_road,), settings)

        one = BuildingInstance("one", 0, 7, "south", "x", 1)
        two = BuildingInstance("two", 0, 7, "south", "x", 2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_buildings((one, two), settings)


class BuildingCameraAndRouteTests(unittest.TestCase):
    def setUp(self):
        self.settings = BuildingSettings(road_mode="cross", count=1)
        self.buildings = generate_buildings(self.settings)

    def test_cutaway_uses_camera_to_world_and_each_axis_independently(self):
        north_row = next(b for b in self.buildings if b.facing == "north")
        south_row = next(b for b in self.buildings if b.facing == "south")
        east_row = next(b for b in self.buildings if b.facing == "east")
        west_row = next(b for b in self.buildings if b.facing == "west")
        self.assertTrue(is_cutaway(north_row, (0, 1)))
        self.assertFalse(is_cutaway(south_row, (0, 1)))
        self.assertTrue(is_cutaway(east_row, (1, 0)))
        self.assertFalse(is_cutaway(west_row, (1, 0)))
        self.assertFalse(is_cutaway(north_row, (1, 0)))
        self.assertFalse(is_cutaway(west_row, (0, 1)))
        visible = visible_buildings(self.buildings, (1, 0))
        self.assertEqual(len(visible), 8)
        self.assertEqual(sum(b.road_axis == "x" and not b.corner for b in visible), 4)
        self.assertFalse(any(b.facing == "east" for b in visible))

    def test_parallel_camera_tie_keeps_both_rows_on_that_axis(self):
        x_buildings = tuple(b for b in self.buildings if b.road_axis == "x" and not b.corner)
        self.assertEqual(visible_buildings(x_buildings, (0, 0)), x_buildings)
        self.assertFalse(any(is_cutaway(b, (1, 0)) for b in x_buildings))
        self.assertEqual(visible_buildings(x_buildings, (1, 1e-14)), x_buildings)
        self.assertEqual(len(visible_buildings(x_buildings, (1, 1e-6))), 2)
        self.assertEqual(len(visible_buildings(x_buildings, (1, -1e-6))), 2)

    def test_corner_cutaway_checks_both_streets(self):
        corners = tuple(b for b in self.buildings if b.corner)
        for vector in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            visible = visible_buildings(corners, vector)
            self.assertEqual(len(visible), 1)
            self.assertGreater(visible[0].x * vector[0], 0)
            self.assertGreater(visible[0].y * vector[1], 0)
        self.assertEqual(len(visible_buildings(corners, (1, 0))), 2)

    def test_axis_aligned_footprint_respects_building_orientation(self):
        x_building = next(b for b in self.buildings if b.road_axis == "x")
        y_building = next(b for b in self.buildings if b.road_axis == "y")
        x_rect = building_footprint(x_building, self.settings)
        y_rect = building_footprint(y_building, self.settings)
        self.assertAlmostEqual(x_rect[2] - x_rect[0], self.settings.front_width)
        self.assertAlmostEqual(x_rect[3] - x_rect[1], self.settings.depth)
        self.assertAlmostEqual(y_rect[2] - y_rect[0], self.settings.depth)
        self.assertAlmostEqual(y_rect[3] - y_rect[1], self.settings.front_width)

    def test_segment_route_validation_expands_rect_and_names_conflict(self):
        building = next(b for b in self.buildings if b.road_axis == "x")
        rect = building_footprint(building, self.settings)
        y = (rect[1] + rect[3]) / 2
        crossing_route = ((rect[0] - 3, y), (rect[2] + 3, y))
        conflicts = find_route_conflicts(crossing_route, (building,), self.settings)
        self.assertEqual(conflicts, ((building.building_id, 0),))
        with self.assertRaisesRegex(ValueError, "dog follow segment 0.*building"):
            validate_route(crossing_route, (building,), self.settings,
                           route_name="dog follow")
        safe_route = ((rect[0] - 3, rect[1] - 2),
                      (rect[2] + 3, rect[1] - 2))
        validate_route(safe_route, (building,), self.settings)
        self.assertEqual(find_route_conflicts(
            ((rect[0] - 0.5, y),), (building,), self.settings, clearance=1.0),
            ((building.building_id, 0),),
        )

    def test_route_clearance_and_visible_building_filter_are_explicit(self):
        building = next(b for b in self.buildings if b.road_axis == "x")
        rect = building_footprint(building, self.settings)
        y = rect[1] - 0.25
        route = ((rect[0] - 1, y), (rect[2] + 1, y))
        self.assertEqual(find_route_conflicts(route, (building,), self.settings), ())
        self.assertEqual(find_route_conflicts(
            route, (building,), self.settings, clearance=0.25),
            ((building.building_id, 0),),
        )
        validate_route(route, (), self.settings)

    def test_invalid_route_and_clearance_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one point"):
            find_route_conflicts((), self.buildings, self.settings)
        with self.assertRaisesRegex(ValueError, "clearance"):
            find_route_conflicts(((0, 0),), self.buildings, self.settings, clearance=-1)


if __name__ == "__main__":
    unittest.main()
