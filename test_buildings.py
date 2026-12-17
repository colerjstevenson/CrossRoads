import json
import math
import tempfile
import threading
import tkinter as tk
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import building_geometry as geometry
import crowd
import crosswalk_generator as app
from PIL import Image, ImageChops
from test_sequences import _ThreadWorker


class BuildingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.base = app.Params(width=320, height=240, zoom=20, tilt=60, angle=45,
                               crowd_enabled=False, dog_enabled=False, stripe_wobble=0)
        settings = replace(self.base.building_settings, enabled=True, count=1)
        self.params = replace(self.base, building_settings=settings)
        self.params.buildings = geometry.generate_buildings(
            app.building_layout_settings(self.params))

    def test_legacy_projects_default_to_disabled_without_rewriting(self):
        project = app.new_project(self.base)
        project.sequences[0].shots.append(app.Shot(replace(self.base)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.json"
            values = app.project_values(project, path.parent)
            for item in (values["editor"], values["sequences"][0]["shots"][0]["params"]):
                del item["building_settings"]
                del item["buildings"]
            original = json.dumps(values)
            path.write_text(original, encoding="utf-8")
            loaded = app.load_project_file(path)
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertFalse(loaded.editor.building_settings.enabled)
            self.assertEqual(loaded.sequences[0].shots[0].params.buildings, ())

    def test_saved_instances_and_manual_design_round_trip(self):
        edited = replace(self.params.buildings[0], window_style=2, roofline=1,
                         wall_original=True, manually_edited=True)
        self.params.buildings = (edited,) + self.params.buildings[1:]
        project = app.new_project(self.base)
        project.editor = replace(self.params)
        project.sequences[0].shots = [app.Shot(replace(self.params))]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "project.json"
            app.save_project_file(project, path)
            self.assertEqual(app.load_project_file(path), project)
            with patch.object(app, "DEFAULTS_PATH", Path(directory) / "defaults.json"):
                app.save_defaults(self.params)
                defaults = app.load_defaults()
                self.assertEqual(defaults.building_settings, self.params.building_settings)
                self.assertEqual(defaults.buildings, ())

    def test_corner_buildings_round_trip_and_legacy_buildings_keep_one_front(self):
        params = replace(self.params, mode="cross")
        params.buildings = geometry.generate_buildings(app.building_layout_settings(params))
        project = app.new_project(self.base)
        project.editor = params
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corners.json"
            app.save_project_file(project, path)
            self.assertEqual(app.load_project_file(path), project)
            values = json.loads(path.read_text(encoding="utf-8"))
            values["editor"]["buildings"] = [
                b for b in values["editor"]["buildings"] if not b["corner"]]
            for building in values["editor"]["buildings"]:
                del building["corner"]
            path.write_text(json.dumps(values), encoding="utf-8")
            loaded = app.load_project_file(path)
            self.assertTrue(all(not b.corner for b in loaded.editor.buildings))
            self.assertEqual(loaded.editor.buildings, tuple(
                b for b in params.buildings if not b.corner))
            app.validate_project_params(loaded.editor)

    def test_corner_aligned_layout_keeps_saved_buildings_and_custom_positions(self):
        params = replace(self.params, mode="cross", sidewalks_enabled=True,
                         custom_pedestrians=(crowd.CustomPedestrian("central", ((-1, 0), (1, 0))),))
        params.buildings = geometry.generate_buildings(app.building_layout_settings(params))
        project = app.new_project(self.base)
        project.editor = params
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corners.json"
            app.save_project_file(project, path)
            loaded = app.load_project_file(path)
            self.assertEqual(loaded.editor, params)
            building = app.visible_buildings(params)[0]
            world_center = crowd.scene_point(params, building.x, building.y)
            blocked = replace(params, custom_pedestrians=(
                crowd.CustomPedestrian("blocked", (world_center, (0, 0))),))
            with self.assertRaisesRegex(ValueError, "blocked"):
                app.validate_project_params(blocked)

    def test_disabled_buildings_leave_existing_render_unchanged(self):
        disabled = replace(self.params, building_settings=replace(
            self.params.building_settings, enabled=False))
        a = app.ShotRenderer(disabled, supersample=1).frame(0)
        b = app.ShotRenderer(replace(disabled, buildings=()), supersample=1).frame(0)
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_building_frames_use_art_and_boil_hold(self):
        params = replace(self.params, building_settings=replace(
            self.params.building_settings, wall_boil=True, boil_hold=2))
        renderer = app.ShotRenderer(params, supersample=1)
        first = renderer.frame(0)
        self.assertNotEqual(first.tobytes(), app.render(params, supersample=1).tobytes())
        self.assertEqual(first.tobytes(), renderer.frame(1).tobytes())
        self.assertNotEqual(first.tobytes(), renderer.frame(2).tobytes())
        self.assertEqual(renderer.frame(2).tobytes(),
                         app.ShotRenderer(params, supersample=1).frame(2).tobytes())

    def test_building_roof_tops_are_gray(self):
        camera = app.Camera(self.params, 320, 240)
        source_project = app.building_render.project_surface
        roof_colors = []

        def capture_roof_color(camera, texture, top_left, top_right, bottom_left):
            if texture.size == (1, 1):
                roof_colors.append(texture.getpixel((0, 0)))
            return source_project(camera, texture, top_left, top_right, bottom_left)

        with patch.object(app.building_render, "project_surface",
                          side_effect=capture_roof_color):
            app._building_fragments(self.params, camera, 0)
        self.assertIn((128, 128, 128, 255), roof_colors)

    def test_cross_corner_projects_two_fronts_and_rooflines_at_shared_edge(self):
        for angle, xsign, ysign in ((45, 1, 1), (135, 1, -1),
                                   (225, -1, -1), (315, -1, 1)):
            with self.subTest(angle=angle):
                params = replace(self.params, mode="cross", angle=angle)
                corners = tuple(b for b in geometry.generate_buildings(
                    app.building_layout_settings(params)) if b.corner)
                building = next(b for b in corners if b.x * xsign > 0 and b.y * ysign > 0)
                params.buildings = (replace(building, upper_floors=1),)
                surfaces = []
                front = Image.new("RGBA", (16, 16), "red")
                line = Image.new("RGBA", (16, 4), "blue")

                def capture(camera, texture, top_left, top_right, bottom_left):
                    surfaces.append((texture, top_left, top_right, bottom_left))
                    return None

                with patch.object(app.building_render, "project_surface", side_effect=capture), \
                        patch.object(app.building_art, "compose_floor", return_value=front) as compose, \
                        patch.object(app.building_art, "load_wall") as side_wall, \
                        patch.object(app.building_art, "roofline_asset", return_value=line):
                    app._building_fragments(params, app.Camera(params, 320, 240), 0)
                self.assertEqual(compose.call_count, 4)
                side_wall.assert_not_called()
                self.assertEqual(sum(s[0] is line for s in surfaces), 2)
                walls = [s for s in surfaces if s[0] is front]
                for left_wall, right_wall in (walls[:2], walls[2:]):
                    self.assertEqual(len(set(left_wall[1:3]) & set(right_wall[1:3])), 1)
                first = compose.call_args_list[0]
                self.assertTrue(all(call == first for call in compose.call_args_list[:2]))

    def test_manual_route_conflicts_follow_camera_cutaway(self):
        visible = app.visible_buildings(self.params)
        self.assertEqual(len(visible), 1)
        left, bottom, right, top = geometry.building_footprint(
            visible[0], app.building_layout_settings(self.params))
        route = ((left - 1, (bottom + top) / 2),
                 (right + 1, (bottom + top) / 2))
        walker = crowd.CustomPedestrian("walker", route)
        params = replace(self.params, custom_pedestrians=(walker,))
        with self.assertRaisesRegex(ValueError, "Pedestrian walker route"):
            app.validate_project_params(params)
        app.validate_project_params(replace(params, angle=225))

    def test_automatic_routes_avoid_buildings_and_dog_between_frames(self):
        params = replace(self.params, crowd_enabled=True, crowd_count=3, dog_enabled=True)
        renderer = app.ShotRenderer(params, supersample=1)
        visible = app.visible_buildings(params)
        settings = app.building_layout_settings(params)
        for person in renderer.people:
            self.assertEqual(person.detour[0], person.detour[-1])
            poses = tuple(person.ground_pose(t) for t in range(1200))
            self.assertEqual(geometry.find_route_conflicts(
                poses, visible, settings, clearance=person.height * .35), ())
            dog_radius = params.dog_clearance
            for start, end in zip(poses, poses[1:]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                length_squared = dx * dx + dy * dy
                fraction = (max(0.0, min(1.0, -(start[0] * dx + start[1] * dy)
                                         / length_squared)) if length_squared else 0.0)
                self.assertGreaterEqual(
                    math.hypot(start[0] + fraction * dx, start[1] + fraction * dy),
                    dog_radius - .005)
            self.assertTrue(all(abs(x) <= params.road_width / 2 + 1e-8
                                and abs(y) <= params.depth / 2 + 1e-8
                                for x, y in person.detour))

    def test_automatic_routes_stay_on_sidewalks_or_connected_crossings(self):
        for mode in ("single", "cross"):
            for dog_enabled in (False, True):
                with self.subTest(mode=mode, dog_enabled=dog_enabled):
                    params = replace(self.params, mode=mode, sidewalks_enabled=True,
                                     crowd_enabled=True, crowd_count=8,
                                     dog_enabled=dog_enabled)
                    params.buildings = geometry.generate_buildings(
                        app.building_layout_settings(params))
                    renderer = app.ShotRenderer(params, supersample=1)
                    half = params.road_width / 2
                    crossing_points = 0
                    for person in renderer.people:
                        x, y = person.ground_pose(0)
                        _, fx, fy, height = crowd._walker_projection(
                            renderer.cam, x, y, person.height)
                        self.assertFalse(crowd._outside(renderer.cam, crowd._sprite_box(
                            person.frames[0], person.anchor, fx, fy,
                            height / person.frames[0].height)))
                        self.assertEqual(geometry.find_route_conflicts(
                            tuple(crowd.road_point(params, *point) for point in person.detour),
                            app.visible_buildings(params),
                            app.building_layout_settings(params)), ())
                        for start, end in zip(person.detour, person.detour[1:]):
                            for step in range(21):
                                x = start[0] + (end[0] - start[0]) * step / 20
                                y = start[1] + (end[1] - start[1]) * step / 20
                                if mode == "single":
                                    sidewalk = half <= abs(x) <= half + params.sidewalk_width
                                    crossing = abs(x) <= half and abs(y) <= params.depth / 2
                                else:
                                    scene_x, scene_y = x, y
                                    x, y = crowd.road_point(params, x, y)
                                    sidewalk = (abs(x) >= half and abs(y) >= half and
                                                min(abs(x), abs(y)) <= half + params.sidewalk_width)
                                    crossing = (
                                        abs(x) <= half and half <= abs(y) <= half + params.depth
                                        or abs(y) <= half and half <= abs(x) <= half + params.depth
                                        or (abs(scene_x) <= params.road_width / math.sqrt(2)
                                            and abs(scene_y) <= params.depth / 2)
                                        or (abs(scene_y) <= params.road_width / math.sqrt(2)
                                            and abs(scene_x) <= params.depth / 2))
                                self.assertTrue(sidewalk or crossing, (mode, x, y))
                                crossing_points += crossing and not sidewalk
                    if not dog_enabled:
                        self.assertGreater(crossing_points, 0)

    def test_sidewalk_crowd_uses_crossing_with_dog_clearance(self):
        params = replace(self.params, width=320, height=427, zoom=4, tilt=66.6,
                         angle=132.8, depth=7.24, road_width=8, sidewalk_width=1.2,
                         sidewalks_enabled=True, crowd_enabled=True, crowd_count=21,
                         crowd_seed=87080, crowd_speed=.624, dog_enabled=True,
                         dog_clearance=1.325)
        params.buildings = geometry.generate_buildings(app.building_layout_settings(params))
        renderer = app.ShotRenderer(params, supersample=1)
        half = params.road_width / 2
        crossing = [person for person in renderer.people
                    if abs(person.ground_pose(0)[0]) < half
                    and abs(person.ground_pose(0)[1]) <= params.depth / 2]
        self.assertGreaterEqual(len(crossing), len(renderer.people) // 3)
        dog_radius = params.dog_clearance
        for person in crossing:
            for frame in range(120):
                self.assertGreaterEqual(math.hypot(*person.ground_pose(frame)), dog_radius - 1e-8)
        self.assertTrue(any(abs(point[1]) < dog_radius
                            for person in crossing for point in person.detour))

    def test_zero_dog_radius_does_not_block_sidewalk_crossing_center(self):
        params = replace(self.base, width=320, height=427, zoom=10, tilt=60,
                         angle=0, depth=7, sidewalks_enabled=True,
                         crowd_enabled=True, crowd_count=100, dog_enabled=True,
                         dog_clearance=0)
        renderer = app.ShotRenderer(params, supersample=1)
        center_count = sum(math.hypot(*person.ground_pose(0)) < 1
                           for person in renderer.people)
        self.assertGreater(center_count, 0)
        crossing = [person.ground_pose(0) for person in renderer.people
                    if abs(person.ground_pose(0)[0]) < params.road_width / 2]
        self.assertEqual({min(3, int((y + 3.5) / 1.75)) for _, y in crossing}, {0, 1, 2, 3})

    def test_blocked_crossing_falls_back_to_sidewalk(self):
        params = replace(self.params, depth=2, sidewalks_enabled=True,
                         crowd_enabled=True, crowd_count=6, dog_enabled=True,
                         dog_clearance=2)
        params.buildings = geometry.generate_buildings(app.building_layout_settings(params))
        renderer = app.ShotRenderer(params, supersample=1)
        half = params.road_width / 2
        self.assertGreaterEqual(len(renderer.people), params.crowd_count)
        for person in renderer.people:
            self.assertTrue(all(abs(x) >= half for x, _ in person.detour))

    def test_sidewalk_crowd_enters_view_when_crossing_endpoints_are_offscreen(self):
        for angle in (0, 321.55):
            with self.subTest(angle=angle):
                params = replace(
                    self.params, width=320, height=427, zoom=5.058, tilt=62.496,
                    angle=angle, depth=4.442, sidewalk_width=1.436,
                    sidewalks_enabled=True, crowd_enabled=True, crowd_count=6,
                    crowd_seed=494736, crowd_speed=.624, dog_enabled=True,
                    dog_clearance=1.325,
                )
                params.buildings = geometry.generate_buildings(
                    app.building_layout_settings(params))
                renderer = app.ShotRenderer(params, supersample=1)
                self.assertGreaterEqual(
                    crowd.projected_visible_count(renderer.people, renderer.cam, 0),
                    params.crowd_count)

    def test_without_sidewalks_building_exits_stay_in_front_of_buildings(self):
        params = replace(self.params, crowd_enabled=True, crowd_count=8, dog_enabled=True)
        renderer = app.ShotRenderer(params, supersample=1)
        for person in renderer.people:
            for start, end in zip(person.detour, person.detour[1:]):
                for step in range(21):
                    x = start[0] + (end[0] - start[0]) * step / 20
                    y = start[1] + (end[1] - start[1]) * step / 20
                    self.assertLessEqual(abs(x), params.road_width / 2 + 1e-8)
                    self.assertLessEqual(abs(y), params.depth / 2 + 1e-8)

    def test_connected_crossings_work_with_one_stripe_and_without_buildings(self):
        params = replace(self.base, mode="cross", sidewalks_enabled=True,
                         stripe_count=1, crowd_enabled=True, crowd_count=4)
        renderer = app.ShotRenderer(params, supersample=1)
        self.assertGreaterEqual(len(renderer.people), params.crowd_count)
        self.assertTrue(all(person.detour for person in renderer.people))
        frames = {frame: renderer.frame(frame).tobytes() for frame in (0, 20, 50)}
        for frame in reversed(frames):
            self.assertEqual(renderer.frame(frame).tobytes(), frames[frame])

    def test_crowd_remains_visible_in_front_of_buildings(self):
        params = replace(self.params, sidewalks_enabled=True, crowd_enabled=True,
                         crowd_count=8, shadows_enabled=False,
                         building_settings=replace(self.params.building_settings, count=2))
        params.buildings = geometry.generate_buildings(app.building_layout_settings(params))
        renderer = app.ShotRenderer(params, supersample=1)
        background = app.render(params, supersample=1)
        fragments = app._building_fragments(params, renderer.cam, 0)
        empty = background.copy()
        crowd.draw_frame(empty, renderer.cam, [], 0, building_fragments=fragments)
        for person in renderer.people:
            image = background.copy()
            crowd.draw_frame(image, renderer.cam, [person], 0, building_fragments=fragments)
            changed = ImageChops.difference(empty, image).convert("L").histogram()
            self.assertGreater(sum(changed[1:]), 20)

    def test_animation_export_matches_shot_renderer(self):
        settings = replace(self.params.building_settings, wall_boil=True, boil_hold=2)
        params = replace(self.params, width=128, height=96, anim_duration=1.0,
                         building_settings=settings, background_animated=False,
                         stripes_animated=False)
        expected = app.ShotRenderer(params).frame(2)
        with tempfile.TemporaryDirectory() as directory:
            base = str(Path(directory) / "buildings")
            self.assertEqual(app._export_animation(params, base, threading.Event(),
                                                   lambda _progress: None), "Complete")
            with Image.open(f"{base}_0003.png") as frame:
                self.assertEqual(frame.tobytes(), expected.tobytes())
            with Image.open(base + ".gif") as gif:
                self.assertGreater(gif.n_frames, 1)

        with tempfile.TemporaryDirectory() as directory:
            sequence = app.Sequence("Buildings", [app.Shot(params)])
            outputs = app.sequence_outputs(sequence, directory)
            for _ in range(3):
                _, sequence_frame, _, _ = next(outputs)
            self.assertEqual(sequence_frame.tobytes(), expected.tobytes())
            outputs.close()

    def test_crowd_routes_keep_clear_of_dog_interaction(self):
        petter = crowd.CustomPedestrian(
            "petter", ((-2, 1), (-1.5, 1)), pet_dog=True, pet_seconds=1)
        params = replace(self.params, crowd_enabled=True, crowd_count=2, dog_enabled=True,
                         custom_pedestrians=(petter,))
        renderer = app.ShotRenderer(params, supersample=1)
        interaction = renderer.interaction
        self.assertIsNotNone(interaction)
        for person in renderer.people:
            for frame in range(interaction.end + 1):
                position = person.ground_pose(frame)
                pet_position = interaction.pose(frame)[:2]
                dog_position = interaction.dog_pose(frame)[:2]
                self.assertGreaterEqual(
                    math.dist(position, pet_position),
                    interaction.height * .35 - 1e-8)
                self.assertGreaterEqual(
                    math.dist(position, dog_position),
                    max(params.dog_clearance, params.dog_size * .5) - 1e-8)

    def test_spawned_worker_renders_saved_building_instances(self):
        worker = app._BackgroundWorker()
        try:
            result = worker.submit(partial(
                app._background_call, app._preview_images, (self.params, 128, 96, 0)), 1)
            job = result.result(timeout=60)
            if job.error is not None:
                raise job.error
            background, image = job.value
            self.assertNotEqual(background.tobytes(), image.tobytes())
        finally:
            worker.shutdown(wait=True)

    def test_world_controls_generate_select_and_protect_edits(self):
        root = tk.Tk()
        root.withdraw()
        with patch.object(app, "load_defaults", return_value=replace(self.base)), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            ui.p.building_settings = replace(ui.p.building_settings, count=1)
            ui.building_enabled.set(True)
            with patch.object(app.messagebox, "showerror") as errors:
                ui._toggle_buildings()
                errors.assert_not_called()
            self.assertEqual(len(ui.p.buildings), 2)

            camera = app.Camera(ui.read_params(), 320, 240)
            ui._preview_cam = camera
            ui._preview_bounds = (0, 0, 320, 240)
            selected = app.visible_buildings(ui.p)[0]
            sx, sy = camera.project(camera.to_cam(selected.x, selected.y))
            self.assertTrue(0 <= sx < 320 and 0 <= sy < 240)
            ui.notebook.select(ui.building_tab)
            ui._start_building_selection()
            ui._place_route_point(SimpleNamespace(x=sx, y=sy))
            self.assertEqual(ui._building_id, selected.building_id)

            ui.p.buildings = tuple(replace(item, manually_edited=True)
                                   if item.building_id == selected.building_id else item
                                   for item in ui.p.buildings)
            previous = ui.p.buildings
            with patch.object(app.messagebox, "askyesno", return_value=False) as confirm:
                ui._regenerate_buildings()
                confirm.assert_called_once()
            self.assertEqual(ui.p.buildings, previous)

            bounds = geometry.building_footprint(selected, app.building_layout_settings(ui.p))
            y = (bounds[1] + bounds[3]) / 2
            ui.p.custom_pedestrians = (crowd.CustomPedestrian("test-walker"),)
            ui._pedestrian_id = "test-walker"
            draft = [(bounds[0] - 1, y), (bounds[2] + 1, y)]
            ui._route_draft = list(draft)
            with patch.object(app.messagebox, "showerror") as errors:
                ui._finish_route()
                errors.assert_called_once()
            self.assertEqual(ui._route_draft, draft)
            self.assertEqual(ui.p.custom_pedestrians[0].route, ())
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()

    def test_editor_repositions_without_changing_saved_shot_or_legacy_on_load(self):
        root = tk.Tk()
        root.withdraw()
        with patch.object(app, "load_defaults", return_value=replace(self.base)), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            for mode in ("single", "cross"):
                with self.subTest(mode=mode):
                    params = replace(self.params, mode=mode, sidewalks_enabled=True)
                    params.buildings = geometry.generate_buildings(
                        app.building_layout_settings(params))
                    edited = replace(params.buildings[0], wall_original=True,
                                     manually_edited=True)
                    params.buildings = (edited,) + params.buildings[1:]
                    shot = app.Shot(replace(params))
                    ui.project.sequences[0].shots = [shot]
                    ui._load_editor(shot.params)
                    self.assertEqual(ui.p.buildings, shot.params.buildings)

                    original = ui.p.buildings
                    ui.vars["sidewalk_width"].set(3.0)
                    moved = ui.read_params().buildings
                    self.assertNotEqual(moved, original)
                    self.assertEqual(shot.params.buildings, original)
                    self.assertEqual(replace(moved[0], x=edited.x, y=edited.y), edited)
                    geometry.validate_buildings(moved, app.building_layout_settings(ui.p))

                    ui.vars["sidewalks_enabled"].set(False)
                    ui.read_params()
                    geometry.validate_buildings(ui.p.buildings, app.building_layout_settings(ui.p))
                    ui.vars["sidewalks_enabled"].set(True)
                    ui.vars["sidewalk_width"].set(params.sidewalk_width)
                    restored = ui.read_params().buildings
                    for before, after in zip(original, restored):
                        self.assertAlmostEqual(before.x, after.x)
                        self.assertAlmostEqual(before.y, after.y)
                    self.assertEqual(shot.params.buildings, original)
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()

    def test_building_gap_behind_sidewalk_is_configurable(self):
        root = tk.Tk()
        root.withdraw()
        with patch.object(app, "load_defaults", return_value=replace(self.base)), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            ui._load_editor(self.params)
            original = ui.p.buildings
            ui.building_settings_vars["road_clearance"].set("2.5")
            ui._apply_building_settings()

            settings = app.building_layout_settings(ui.p)
            self.assertEqual(settings.road_clearance, 2.5)
            geometry.validate_buildings(ui.p.buildings, settings)
            for before, after in zip(original, ui.p.buildings):
                self.assertEqual(replace(after, x=before.x, y=before.y), before)
                bounds = geometry.building_footprint(after, settings)
                if after.road_axis == "y":
                    gap = (-bounds[2] if after.facing == "east" else bounds[0])
                else:
                    gap = (-bounds[3] if after.facing == "north" else bounds[1])
                self.assertAlmostEqual(
                    gap, settings.road_width / 2 + settings.sidewalk_width
                    + settings.road_clearance)
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()

    def test_existing_buildings_are_not_regenerated_when_enabling(self):
        root = tk.Tk()
        root.withdraw()
        with patch.object(app, "load_defaults", return_value=replace(self.base)), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            params = replace(self.params, building_settings=replace(
                self.params.building_settings, enabled=False))
            params.buildings = (replace(params.buildings[0], wall_original=True,
                                        x=params.buildings[0].x - 1,
                                        manually_edited=True),) + params.buildings[1:]
            ui._load_editor(replace(params, building_settings=self.params.building_settings))
            self.assertEqual(ui.p.buildings, params.buildings)
            ui._load_editor(params)
            self.assertEqual(ui.p.buildings, params.buildings)
            ui.vars["road_width"].set(12)
            ui.building_enabled.set(True)
            with patch.object(app.messagebox, "showerror") as errors:
                ui._toggle_buildings()
                errors.assert_not_called()
            self.assertEqual([b.building_id for b in ui.p.buildings],
                             [b.building_id for b in params.buildings])
            self.assertTrue(ui.p.buildings[0].wall_original)
            geometry.validate_buildings(ui.p.buildings, app.building_layout_settings(ui.p))
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()

    def test_enabling_reports_conflicts_without_overwriting_existing_buildings(self):
        root = tk.Tk()
        root.withdraw()
        with patch.object(app, "load_defaults", return_value=replace(self.base)), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            original = self.params.buildings[0]
            staggered = (original, replace(original, building_id="second",
                                           x=original.x - self.params.building_settings.depth))
            params = replace(self.params, buildings=staggered,
                             building_settings=replace(self.params.building_settings,
                                                       enabled=False))
            ui._load_editor(params)
            ui.building_enabled.set(True)
            with patch.object(app.messagebox, "showerror") as errors:
                ui._toggle_buildings()
                errors.assert_called_once()
                self.assertIn("overlap", errors.call_args.args[1])
            self.assertFalse(ui.building_enabled.get())
            self.assertFalse(ui.p.building_settings.enabled)
            self.assertEqual(ui.p.buildings, staggered)
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()

    def test_sidewalk_change_reports_new_route_conflicts(self):
        root = tk.Tk()
        root.withdraw()
        with patch.object(app, "load_defaults", return_value=replace(self.base)), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            params = replace(self.params, sidewalks_enabled=True, sidewalk_width=.8)
            params.buildings = geometry.generate_buildings(app.building_layout_settings(params))
            visible = app.visible_buildings(params)[0]
            left, _, right, _ = geometry.building_footprint(
                visible, app.building_layout_settings(params))
            x = left - 1.1 if visible.facing == "east" else right + 1.1
            params.custom_pedestrians = (crowd.CustomPedestrian(
                "walker", ((x, -.2), (x, .2))),)
            app.validate_project_params(params)
            ui._load_editor(params)
            ui.vars["sidewalk_width"].set(3.0)
            with self.assertRaisesRegex(ValueError, "Pedestrian walker route"):
                ui._current_params()
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()

    def test_enabled_defaults_generate_a_new_editor_layout(self):
        root = tk.Tk()
        root.withdraw()
        defaults = replace(self.base, building_settings=self.params.building_settings)
        with patch.object(app, "load_defaults", return_value=defaults), \
                patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        try:
            self.assertEqual(ui.p.buildings, geometry.generate_buildings(
                app.building_layout_settings(defaults)))
            self.assertEqual(ui.project.editor.buildings, ui.p.buildings)
        finally:
            ui._closed = True
            ui._executor.shutdown(wait=True, cancel_futures=True)
            root.destroy()


if __name__ == "__main__":
    unittest.main()
