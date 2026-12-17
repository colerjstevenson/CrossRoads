import json
import math
import random
import tempfile
import time
import tkinter as tk
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageColor

import crosswalk_generator as app
from test_sequences import _ThreadWorker


class BackgroundTests(unittest.TestCase):
    def wait_until(self, root, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            self.assertLess(time.monotonic(), deadline, "Background operation timed out")
            root.update()
            time.sleep(0.002)

    def cleanup_ui(self, ui):
        ui._closed = True
        if ui._worker_cancel is not None:
            ui._worker_cancel.set()
        ui._executor.shutdown(wait=True, cancel_futures=True)
        for name in ("_job", "_anim_job", "_worker_job", "_cards_job"):
            job = getattr(ui, name)
            if job is not None:
                ui.root.after_cancel(job)
                setattr(ui, name, None)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.paths = tuple(str(self.directory / f"{name}.png") for name in ("red", "blue"))
        for path, color in zip(self.paths, ("red", "blue")):
            Image.new("RGB", (20, 20), color).save(path)
        self.params = app.Params(width=16, height=16, crowd_enabled=False,
                                 dog_enabled=False, stripe_wobble=0,
                                 dog_hold=2, anim_cycles=1,
                                 background_images=self.paths)
        self.addCleanup(app._road_texture.cache_clear)
        self.addCleanup(app._tiled_road_texture.cache_clear)

    def test_render_cycles_on_hold_without_wobble(self):
        with patch.object(app, "_stripe_runs", return_value=[]):
            colors = [app.render(self.params, supersample=1, frame=frame).getpixel((8, 8))
                      for frame in (0, 1, 2, 3, 4)]
        self.assertEqual(colors, [(255, 0, 0), (255, 0, 0), (0, 0, 255),
                                  (0, 0, 255), (255, 0, 0)])

    def test_static_background_holds_first_image_and_stripes(self):
        for perspective in (False, True):
            with self.subTest(perspective=perspective):
                p = replace(self.params, width=64, height=64, stripe_wobble=1,
                            background_perspective=perspective)
                first = app.render(p, supersample=1, frame=0)
                animated = app.render(p, supersample=1, frame=2)
                self.assertNotEqual(first.tobytes(), animated.tobytes())
                p.background_animated = False
                p.stripes_animated = False
                renderer = app.ShotRenderer(p, supersample=1)
                for frame in (0, 1, 2, 4, 17):
                    self.assertEqual(app.render(p, supersample=1, frame=frame).tobytes(),
                                     first.tobytes())
                    self.assertEqual(renderer.frame(frame).tobytes(), first.tobytes())

    def test_stripes_and_background_animate_independently(self):
        for perspective in (False, True):
            with self.subTest(perspective=perspective):
                p = replace(self.params, width=64, height=64, stripe_wobble=1,
                            background_perspective=perspective)
                stripes_only = replace(p, background_animated=False)
                renderer = app.ShotRenderer(stripes_only, supersample=1)
                first = renderer.frame(0)
                later = renderer.frame(2)
                self.assertNotEqual(first.tobytes(), later.tobytes())
                with patch.object(app, "_stripe_runs", return_value=[]):
                    self.assertEqual(app.render(stripes_only, supersample=1, frame=0).tobytes(),
                                     app.render(stripes_only, supersample=1, frame=2).tobytes())

                road_only = replace(p, stripes_animated=False)
                renderer = app.ShotRenderer(road_only, supersample=1)
                first = renderer.frame(0)
                later = renderer.frame(2)
                self.assertNotEqual(first.tobytes(), later.tobytes())
                first_stripes = [pixel == (255, 255, 255) for pixel in first.getdata()]
                later_stripes = [pixel == (255, 255, 255) for pixel in later.getdata()]
                self.assertTrue(any(first_stripes))
                self.assertEqual(first_stripes, later_stripes)
                self.assertEqual(later.tobytes(), app.render(road_only, supersample=1, frame=2).tobytes())

    def test_texture_motion_can_be_disabled_independently(self):
        path = self.directory / "pattern.png"
        image = Image.new("RGB", (40, 40))
        image.putdata([(x * 6, y * 6, (x + y) * 3)
                       for y in range(40) for x in range(40)])
        image.save(path)
        p = replace(self.params, width=64, height=64, stripe_wobble=1,
                    background_images=(str(path),), stripes_animated=False)
        for perspective in (False, True):
            p.background_perspective = perspective
            with self.subTest(perspective=perspective), \
                 patch.object(app, "_stripe_runs", return_value=[]):
                first = app.render(p, supersample=1, frame=0)
                self.assertNotEqual(first.tobytes(), app.render(p, supersample=1, frame=2).tobytes())
                p.background_animated = False
                self.assertEqual(first.tobytes(), app.render(p, supersample=1, frame=2).tobytes())
                p.background_animated = True

    def test_tiled_background_uses_selected_image(self):
        self.params.background_zoom = 0.5
        with patch.object(app, "_stripe_runs", return_value=[]):
            red = app.render(self.params, supersample=1, frame=0).getpixel((8, 8))
            blue = app.render(self.params, supersample=1, frame=2).getpixel((8, 8))
        self.assertGreater(red[0], red[2])
        self.assertGreater(blue[2], blue[0])

    def test_tiled_background_does_not_add_grain(self):
        self.params.background_zoom = 0.5
        self.params.background_images = (self.paths[0],)
        with patch.object(app, "_stripe_runs", return_value=[]):
            image = app.render(self.params, supersample=1)
        self.assertEqual(image.getcolors(maxcolors=image.width * image.height),
                         [(image.width * image.height, (255, 0, 0))])

    def test_tiled_background_preserves_source_contrast(self):
        path = self.directory / "contrast.png"
        image = Image.new("RGB", (20, 20))
        image.putdata([(255, 255, 255) if (x + y) % 2 else (0, 0, 0)
                       for y in range(20) for x in range(20)])
        image.save(path)
        tiled = app._tiled_road_texture("#808080", str(path))
        self.assertEqual(tiled.getextrema()[0], (0, 255))

    def test_tiled_background_keeps_diagonal_direction(self):
        path = self.directory / "diagonal.png"
        image = Image.new("RGB", (40, 40))
        image.putdata([(3 * (x + y),) * 3
                       for y in range(40) for x in range(40)])
        image.save(path)
        tiled = app._tiled_road_texture("#808080", str(path))
        pitch = tiled.width // app.BACKGROUND_TILES
        for row in range(app.BACKGROUND_TILES):
            for col in range(app.BACKGROUND_TILES):
                with self.subTest(row=row, col=col):
                    x, y = col * pitch + pitch // 2, row * pitch + pitch // 2
                    center = tiled.getpixel((x, y))[0]
                    self.assertEqual(tiled.getpixel((x + 1, y))[0] - center, 3)
                    self.assertEqual(tiled.getpixel((x, y + 1))[0] - center, 3)

    def test_perspective_background_repeats_without_mirroring(self):
        texture = Image.new("RGB", (16, 12))
        texture.putdata([((x + y) % 16 * 16,) * 3
                         for y in range(12) for x in range(16)])
        params = app.Params(width=64, height=64, zoom=16, tilt=0,
                            stripe_wobble=0)
        rendered = app._draw_perspective_road(
            params, texture, texture.width, 64, 64,
            app.Camera(params, 64, 64), drawing=0, zoom=0.25)
        self.assertEqual(rendered.crop((0, 0, 48, 64)).tobytes(),
                         rendered.crop((16, 0, 64, 64)).tobytes())
        self.assertEqual(rendered.crop((0, 0, 64, 52)).tobytes(),
                         rendered.crop((0, 12, 64, 64)).tobytes())

    def test_perspective_background_recedes_with_camera(self):
        path = self.directory / "stripes.png"
        image = Image.new("RGB", (64, 64))
        image.putdata([
            (255, 255, 255) if (x // 4) % 2 else (0, 0, 0)
            for y in range(64) for x in range(64)
        ])
        image.save(path)
        params = app.Params(
            width=128, height=128, zoom=12, tilt=45, stripe_wobble=0,
            crowd_enabled=False, dog_enabled=False,
            background_images=(str(path),),
        )
        with patch.object(app, "_stripe_runs", return_value=[]):
            rendered = app.render(params, supersample=1)
        top_changes = sum(rendered.getpixel((x, 8)) != rendered.getpixel((x - 1, 8))
                          for x in range(1, rendered.width))
        bottom_changes = sum(
            rendered.getpixel((x, 120)) != rendered.getpixel((x - 1, 120))
            for x in range(1, rendered.width)
        )
        self.assertGreater(top_changes, bottom_changes)

    def test_block_sampling_matches_original_row_sampler_exactly(self):
        texture = Image.fromarray(
            np.random.default_rng(42).integers(0, 256, (13, 19, 3), dtype=np.uint8))

        def reference(p, width, height, cam, drawing, zoom):
            source = np.asarray(texture, dtype=np.uint8)
            source_height, texture_width = source.shape[:2]
            output = np.empty((height, width, 3), dtype=np.uint8)
            screen_x = (np.arange(width, dtype=np.float64) + 0.5 - width / 2) / cam.focal
            tilt = math.radians(p.tilt)
            sin_t, cos_t = math.sin(tilt), math.cos(tilt)
            shift_up = p.zoom * p.camera_shift / 100
            camera_y = -cam.dist * sin_t + shift_up * cos_t
            camera_z = cam.dist * cos_t + shift_up * sin_t
            scale = texture.width / (p.zoom * zoom)
            angle = math.radians((drawing * app.BACKGROUND_TURN_DEG) % 360) if p.stripe_wobble else 0
            ca, sa = math.cos(angle), math.sin(angle)
            shift = 0.12 * p.stripe_wobble * p.zoom * min(width, height) / width
            rng = random.Random(f"road:{drawing}")
            dx, dy = (rng.uniform(-shift, shift) for _ in range(2))
            for row in range(height):
                v = (cam.h / 2 - row - 0.5) / cam.focal
                denominator = cos_t - v * sin_t
                ray = camera_z / denominator if denominator > 1e-9 else cam.dist * 60
                ray = min(ray, cam.dist * 60)
                sx = ray * screen_x
                sy = camera_y + ray * (v * cos_t + sin_t)
                wx, wy = sx * cam.ca + sy * cam.sa, -sx * cam.sa + sy * cam.ca
                tx = texture_width / 2 + scale * (ca * wx + sa * wy + dx)
                ty = source_height / 2 - scale * (-sa * wx + ca * wy + dy)
                ix, iy = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
                fx, fy = (tx - ix)[:, None].astype(np.float32), (ty - iy)[:, None].astype(np.float32)
                x0, x1 = ix % texture_width, (ix + 1) % texture_width
                y0, y1 = iy % source_height, (iy + 1) % source_height
                top = source[y0, x0].astype(np.float32) * (1 - fx) + source[y0, x1].astype(np.float32) * fx
                bottom = source[y1, x0].astype(np.float32) * (1 - fx) + source[y1, x1].astype(np.float32) * fx
                output[row] = np.clip(np.rint(top * (1 - fy) + bottom * fy), 0, 255).astype(np.uint8)
            return output.tobytes()

        for width, height in ((37, 23), (17, 49)):
            for tilt, angle, wobble, zoom, shift in (
                    (0, 0, 0, 1, 0), (45, 37, .35, .2, 0), (70, 180, 1, 2, 0),
                    (45, 37, .35, .2, 25), (70, 180, 0, 2, -75)):
                for drawing in (0, 1, 17):
                    with self.subTest(size=(width, height), tilt=tilt, drawing=drawing, shift=shift):
                        p = app.Params(tilt=tilt, angle=angle, stripe_wobble=wobble,
                                       camera_shift=shift)
                        cam = app.Camera(p, width, height)
                        actual = app._draw_perspective_road(
                            p, texture, texture.width, width, height, cam, drawing, zoom)
                        self.assertEqual(actual.tobytes(), reference(p, width, height, cam, drawing, zoom))

    def test_defaults_round_trip_and_reject_invalid_image_list(self):
        defaults = self.directory / "defaults.json"
        with patch.object(app, "DEFAULTS_PATH", defaults):
            app.save_defaults(self.params)
            self.assertEqual(app.load_defaults().background_images, self.paths)
            defaults.write_text(json.dumps({"background_images": ["ok", 1]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                app.load_defaults()
            defaults.write_text("{}", encoding="utf-8")
            self.assertEqual(app.load_defaults().background_images, ())
            self.assertEqual(app.load_defaults().shadow_style, "cast")
            self.assertTrue(app.load_defaults().background_animated)
            app.save_defaults(replace(self.params, background_animated=False))
            self.assertFalse(app.load_defaults().background_animated)
            self.assertTrue(app.load_defaults().stripes_animated)
            defaults.write_text('{"background_animated": false}', encoding="utf-8")
            self.assertFalse(app.load_defaults().stripes_animated)
            self.assertTrue(app.load_defaults().dog_blink)
            app.save_defaults(replace(self.params, dog_blink=False))
            self.assertFalse(app.load_defaults().dog_blink)
            defaults.write_text('{"shadows_enabled": false}', encoding="utf-8")
            self.assertFalse(app.load_defaults().shadows_enabled)
            self.assertEqual(app.load_defaults().shadow_style, "cast")
            defaults.write_text('{"shadow_style": "contact"}', encoding="utf-8")
            self.assertEqual(app.load_defaults().shadow_style, "contact")

    def world_params(self):
        path = self.directory / "gray.png"
        Image.new("RGB", (32, 32), (128, 128, 128)).save(path)
        return replace(self.params, width=256, height=256, tilt=0, zoom=12,
                       road_width=4, sidewalk_width=1, slab_length=1,
                       sidewalks_enabled=True, grass_enabled=True, curb_shadow=0,
                       background_images=(str(path),))

    def ground_pixel(self, image, params, x, y, *, road_local=True):
        cam = app.Camera(params, image.width, image.height)
        if road_local:
            x, y = app.crowd.scene_point(params, x, y)
        sx, sy = cam.project(cam.to_cam(x, y))
        return image.getpixel((int(sx), int(sy)))

    def test_world_disabled_preserves_original_pixels(self):
        p = self.world_params()
        p.sidewalks_enabled = p.grass_enabled = False
        for mode in ("single", "cross"):
            p.mode = mode
            expected = app.render(p, supersample=1)
            with patch.object(app, "_draw_world", side_effect=AssertionError("World must be bypassed")):
                p.road_width, p.sidewalk_width = 1, 4
                p.sidewalk_color = "#123456"
                self.assertEqual(app.render(p, supersample=1).tobytes(), expected.tobytes())

    def test_world_surface_placement_toggle_combinations_and_seams(self):
        p = self.world_params()
        for mode in ("single", "cross"):
            for sidewalks, grass in ((True, True), (True, False), (False, True)):
                with self.subTest(mode=mode, sidewalks=sidewalks, grass=grass):
                    p.mode, p.sidewalks_enabled, p.grass_enabled = mode, sidewalks, grass
                    with patch.object(app, "_stripe_runs", return_value=[]):
                        image = app.render(p, supersample=1)
                    road = self.ground_pixel(image, p, 0.5, 0.5)
                    self.assertEqual(road, (128, 128, 128))
                    beyond = self.ground_pixel(image, p, 4.5, 4.5)
                    self.assertEqual(beyond == road, not grass)
                    if grass:
                        self.assertGreater(beyond[1], beyond[0])
                    slab = self.ground_pixel(image, p, 2.5, 3.5)
                    if sidewalks:
                        self.assertGreater(slab[0], slab[2])
                        self.assertNotEqual(slab, road)
                        joint = self.ground_pixel(image, p, 2.5, 4 if mode == "cross" else 3)
                        self.assertLess(sum(joint), sum(slab))
                    else:
                        self.assertGreater(slab[1], slab[0])
                    if mode == "cross":
                        self.assertEqual(self.ground_pixel(image, p, 4.5, 0.5), road)

    def test_world_clips_stripes_and_pencil_to_road_width(self):
        p = self.world_params()
        for mode in ("single", "cross"):
            for stripe_count in (0, 16):
                p.mode, p.stripe_count = mode, stripe_count
                with self.subTest(mode=mode, stripe_count=stripe_count):
                    painted = app.render(p, supersample=1)
                    with patch.object(app, "_stripe_runs", return_value=[]):
                        unpainted = app.render(p, supersample=1)
                    a, b = np.asarray(painted), np.asarray(unpainted)
                    changed = np.any(a != b, axis=2)
                    self.assertTrue(changed.any())
                    cam = app.Camera(p, 256, 256)
                    x, y = app._ground_coordinates(cam, 0, 256)
                    x, y = app.crowd.road_point(p, x, y)
                    outside = np.abs(x) > p.road_width / 2
                    if mode == "cross":
                        outside &= np.abs(y) > p.road_width / 2
                    self.assertFalse(changed[outside].any())

    def test_cross_mode_crossings_connect_to_corner_sidewalks(self):
        p = replace(self.world_params(), mode="cross")
        painted = app.render(p, supersample=1)
        with patch.object(app, "_stripe_runs", return_value=[]):
            unpainted = app.render(p, supersample=1)
        for x, y in ((0, 2.5), (0, -2.5), (2.5, 0), (-2.5, 0)):
            with self.subTest(x=x, y=y):
                self.assertNotEqual(self.ground_pixel(painted, p, x, y),
                                    self.ground_pixel(unpainted, p, x, y))
        for x, y in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            with self.subTest(central=(x, y)):
                self.assertNotEqual(self.ground_pixel(painted, p, x, y, road_local=False),
                                    self.ground_pixel(unpainted, p, x, y, road_local=False))
        self.assertEqual(self.ground_pixel(painted, p, 0, 0),
                         self.ground_pixel(unpainted, p, 0, 0))

    def test_corner_layout_keeps_central_orientation_in_both_previews(self):
        for angle in (0, 30, 90):
            p = replace(self.world_params(), mode="cross", depth=.8, angle=angle)
            renderer = app.ShotRenderer(p, supersample=1)
            textured = renderer.frame(0)
            motion = renderer._motion_background()
            with patch.object(app, "_stripe_runs", return_value=[]):
                unpainted = app.render(p, supersample=1)
            for image in (textured, motion):
                with self.subTest(angle=angle, preview=image is motion):
                    self.assertEqual(self.ground_pixel(image, p, 4, 0), (128, 128, 128))
                    self.assertNotEqual(self.ground_pixel(image, p, 4, 0, road_local=False),
                                        (128, 128, 128))
                    for x, y in ((2, 0), (-2, 0), (0, 2), (0, -2)):
                        self.assertEqual(self.ground_pixel(image, p, x, y, road_local=False),
                                         ImageColor.getrgb(p.stripe_color))
                        self.assertNotEqual(
                            self.ground_pixel(textured, p, x, y, road_local=False),
                            self.ground_pixel(unpainted, p, x, y, road_local=False))

    def test_world_shadows_are_local_and_can_be_disabled(self):
        p = self.world_params()
        for mode in ("single", "cross"):
            p.mode = mode
            with self.subTest(mode=mode), patch.object(app, "_stripe_runs", return_value=[]):
                first = app.render(p, supersample=1)
                p.curb_shadow = 0.3
                shaded = app.render(p, supersample=1)
                p.curb_shadow = 0
                self.assertEqual(app.render(p, supersample=1).tobytes(), first.tobytes())
                a, b = np.asarray(first), np.asarray(shaded)
                changed = np.any(a != b, axis=2)
                self.assertTrue(changed.any())
                self.assertLess(changed.sum(), 0.05 * changed.size)
                self.assertTrue((b[changed] <= a[changed]).all())
                self.assertEqual(self.ground_pixel(shaded, p, 2.5, 3.5),
                                 self.ground_pixel(first, p, 2.5, 3.5))

    def test_curb_shadow_controls_and_master_switch(self):
        p = replace(self.world_params(), curb_shadow=0.8, shadows_enabled=False)
        with patch.object(app, "_stripe_runs", return_value=[]):
            default = app.render(p, supersample=1)
            disabled = app.render(replace(p, master_shadows_enabled=False), supersample=1)
            no_curb = app.render(replace(p, curb_shadow=0), supersample=1)
            self.assertEqual(disabled.tobytes(), no_curb.tobytes())
            self.assertNotEqual(default.tobytes(), no_curb.tobytes())
            for changes in ({"shadow_angle": 180}, {"shadow_length": 300},
                            {"shadow_sharpness": 0}):
                with self.subTest(changes=changes):
                    changed = app.render(replace(p, **changes), supersample=1)
                    self.assertNotEqual(default.tobytes(), changed.tobytes())

    def test_curb_shadow_direction_and_soft_edges_across_row_chunks(self):
        p = replace(self.world_params(), curb_shadow=0.8, shadow_length=300,
                    shadow_angle=0, shadow_sharpness=0)
        with patch.object(app, "_stripe_runs", return_value=[]):
            right = app.render(p, supersample=1)
            left = app.render(replace(p, shadow_angle=180), supersample=1)
            self.assertLess(self.ground_pixel(right, p, 3.1, 0)[0],
                            self.ground_pixel(left, p, 3.1, 0)[0])
            self.assertGreater(self.ground_pixel(right, p, -3.1, 0)[0],
                               self.ground_pixel(left, p, -3.1, 0)[0])
            cam = app.Camera(p, p.width, p.height)
            x = int(cam.project(cam.to_cam(3.1, 0))[0])
            for boundary in (32, 64, 96, 128, 160, 192, 224):
                self.assertEqual(right.getpixel((x, boundary - 1)),
                                 right.getpixel((x, boundary)))

    def test_shadow_settings_refresh_preview_and_match_export(self):
        p = replace(self.world_params(), curb_shadow=0.8, shadow_angle=180,
                    shadow_length=300, shadow_sharpness=30, anim_cycles=1)
        _, preview = app._preview_images(p, p.width, p.height, 0)
        renderer = app.ShotRenderer(p, supersample=2)
        self.assertEqual(preview.tobytes(), renderer.frame(0).tobytes())
        _, changed = app._preview_images(replace(p, shadow_angle=0), p.width, p.height, 0)
        self.assertNotEqual(preview.tobytes(), changed.tobytes())
        sequence = app.Sequence("Shadow", [app.Shot(p)])
        exported = next(app.sequence_outputs(sequence, self.directory))[1]
        self.assertEqual(exported.tobytes(), app.ShotRenderer(p).frame(0).tobytes())

    def test_world_tints_opaque_texture_and_retains_variation(self):
        p = self.world_params()
        path = self.directory / "contrast.png"
        source = Image.new("RGB", (64, 64))
        source.putdata([(x * 4, 0, 0) for y in range(64) for x in range(64)])
        source.save(path)
        p.background_images = (str(path),)
        p.background_perspective = False
        with patch.object(app, "_stripe_runs", return_value=[]):
            image = app.render(p, supersample=1)
        grass = image.crop((0, 0, 40, 256))
        pixels = np.asarray(grass)
        self.assertTrue((pixels[..., 1] > pixels[..., 0]).all())
        self.assertGreater(pixels[..., 1].max(), pixels[..., 1].min())

    def test_sky_horizon_keeps_background_texture_and_ground_unchanged(self):
        p = self.world_params()
        path = self.directory / "sky-texture.png"
        source = Image.new("RGB", (64, 64))
        source.putdata([(x * 4, x * 4, x * 4) for y in range(64) for x in range(64)])
        source.save(path)
        p.background_images = (str(path),)
        p.background_perspective = False
        ground = app.render(p, supersample=1)
        p.sky_enabled, p.sky_horizon, p.sky_color = True, 50, "#4080ff"
        image = app.render(p, supersample=1)
        sky = np.asarray(image)[:128]
        self.assertTrue((sky[..., 2] > sky[..., 1]).all())
        self.assertGreater(np.ptp(sky[:, :, 0]), 0)
        self.assertEqual(image.crop((0, 128, 256, 256)).tobytes(),
                         ground.crop((0, 128, 256, 256)).tobytes())
        p.sky_horizon = 0
        self.assertEqual(app.render(p, supersample=1).tobytes(), ground.tobytes())
        p.sky_horizon = 100
        self.assertTrue((np.asarray(app.render(p, supersample=1))[..., 2] >
                         np.asarray(app.render(p, supersample=1))[..., 1]).all())

    def test_sky_uses_texture_but_ignores_camera_projection(self):
        p = replace(self.world_params(), sky_enabled=True, sky_horizon=75,
                    background_images=self.paths, background_perspective=True,
                    sky_color="#4080ff")
        first = app.render(p, supersample=1, frame=0)
        second = app.render(p, supersample=1, frame=2)
        red_sky = first.crop((0, 0, 256, 192)).getpixel((128, 96))[0]
        blue_sky = second.crop((0, 0, 256, 192)).getpixel((128, 96))[0]
        self.assertGreater(red_sky, blue_sky)

        p.background_animated = False
        p.angle, p.tilt, p.camera_shift = 120, 65, -30
        camera_first = app.render(p, supersample=1, frame=0)
        p.angle, p.tilt, p.camera_shift = 37, 45, 20
        camera_second = app.render(p, supersample=1, frame=2)
        self.assertEqual(camera_first.crop((0, 0, 256, 192)).tobytes(),
                         camera_second.crop((0, 0, 256, 192)).tobytes())

    def test_world_camera_and_texture_holds_match_shot_renderer(self):
        p = self.world_params()
        p.background_images = self.paths
        p.stripe_wobble = 0.5
        p.background_animated = False
        p.stripes_animated = False
        for perspective, angle, tilt, shift in (
                (False, 37, 45, 20), (True, 120, 65, -30), (True, 0, 0, 0)):
            with self.subTest(perspective=perspective, angle=angle):
                p.background_perspective, p.angle, p.tilt, p.camera_shift = perspective, angle, tilt, shift
                renderer = app.ShotRenderer(p, supersample=1)
                first = renderer.frame(0)
                self.assertEqual(first.tobytes(), app.render(p, supersample=1).tobytes())
                self.assertEqual(renderer.frame(2).tobytes(), first.tobytes())
                p.background_animated = True
                animated = app.ShotRenderer(p, supersample=1)
                self.assertEqual(animated.frame(2).tobytes(), app.render(p, supersample=1, frame=2).tobytes())
                self.assertNotEqual(animated.frame(2).tobytes(), first.tobytes())
                p.background_animated = False

    def test_world_minimum_slabs_remain_visible_under_camera_projection(self):
        p = self.world_params()
        p.sidewalk_width, p.slab_length = 0.2, 0.25
        p.mode, p.tilt, p.angle, p.camera_shift = "cross", 45, 30, 10
        cam = app.Camera(p, 256, 256)
        with patch.object(app, "_stripe_runs", return_value=[]):
            image = app.render(p, supersample=1)
        found = []
        for x, y in ((2.1, 2.575), (-2.1, -2.575), (2.575, -2.1)):
            sx, sy = cam.project(cam.to_cam(*app.crowd.scene_point(p, x, y)))
            if 0 <= sx < 256 and 0 <= sy < 256:
                pixel = self.ground_pixel(image, p, x, y)
                found.append(pixel)
                self.assertGreater(pixel[0], pixel[2])
                self.assertGreater(sum(pixel), 300)
        self.assertTrue(found)

    def test_world_preview_still_animation_and_sequence_exports(self):
        p = self.world_params()
        p.width = p.height = 64
        p.background_images = self.paths
        p.mode = "cross"
        p.sky_enabled, p.sky_horizon = True, 35
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch.object(app, "load_defaults", return_value=p), \
             patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
        self.addCleanup(self.cleanup_ui, ui)
        root.after_cancel(ui._job)
        ui._job = None
        background, preview = app._preview_images(p, 64, 64, 2)
        self.assertEqual(preview.tobytes(), app.render(p, supersample=2, frame=2).tobytes())
        self.assertEqual(background.tobytes(), preview.tobytes())
        ui._preview_frame = 2
        still = self.directory / "world-still.png"
        with patch.object(app.filedialog, "asksaveasfilename", return_value=str(still)), \
             patch.object(app.messagebox, "showerror") as error:
            ui.save()
        error.assert_not_called()
        expected = app.render(p, frame=2)
        with Image.open(still) as image:
            self.assertEqual(image.tobytes(), expected.tobytes())
        sequence = app.Sequence("World", [app.Shot(p)])
        self.assertEqual(app._export_sequence(sequence, self.directory, ui._worker_cancel,
                                             lambda progress: None), "Complete")
        with Image.open(self.directory / "World_shot1.0003.png") as image:
            self.assertEqual(image.tobytes(), expected.tobytes())
        base = str(self.directory / "world-animation")
        self.assertEqual(app._export_animation(p, base, ui._worker_cancel,
                                              lambda progress: None), "Complete")
        with Image.open(self.directory / "world-animation_0003.png") as image:
            self.assertEqual(image.tobytes(), expected.tobytes())
        self.assertTrue((self.directory / "world-animation.gif").exists())

    def test_preview_selection_and_animation_export(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch.object(app, "load_defaults", return_value=self.params), \
             patch.object(app, "_BackgroundWorker", _ThreadWorker), \
             patch.object(app, "_stripe_runs", return_value=[]):
            ui = app.App(root)
            self.addCleanup(self.cleanup_ui, ui)
            self.addCleanup(lambda: root.after_cancel(ui._job) if ui._job else None)
            root.after_cancel(ui._job)
            ui._job = None
            with patch.object(app.filedialog, "askopenfilenames", return_value=self.paths):
                ui.choose_backgrounds()
            root.after_cancel(ui._job)
            ui._job = None
            ui.update_preview()
            self.wait_until(root, lambda: ui._preview_bg is not None and ui._future is None)
            self.assertEqual(ui._preview_bg.getpixel((8, 8)), (255, 0, 0))
            ui.vars["animate_preview"].set(True)
            ui._anim_tick()
            root.after_cancel(ui._anim_job)
            ui._anim_job = None
            self.wait_until(root, lambda: ui._preview_frame == 1)
            ui._anim_tick()
            root.after_cancel(ui._anim_job)
            ui._anim_job = None
            self.wait_until(root, lambda: ui._preview_frame == 2)
            self.assertEqual(ui._preview_bg.getpixel((8, 8)), (0, 0, 255))
            still = self.directory / "still.png"
            with patch.object(app.filedialog, "asksaveasfilename", return_value=str(still)), \
                 patch.object(app.messagebox, "showerror") as error:
                ui.save()
            error.assert_not_called()
            with Image.open(still) as image:
                self.assertEqual(image.getpixel((8, 8)), (0, 0, 255))
            ui.vars["animate_preview"].set(False)

            output = self.directory / "animation.gif"
            with patch.object(app.filedialog, "asksaveasfilename", return_value=str(output)), \
                 patch.object(app.messagebox, "showerror") as error, \
                 patch.object(app.messagebox, "showinfo") as info:
                ui.save_animation()
                self.wait_until(root, lambda: not ui._rendering)
            error.assert_not_called()
            info.assert_not_called()
            self.assertTrue(output.exists())
            for number, color in ((1, (255, 0, 0)), (2, (255, 0, 0)),
                                  (3, (0, 0, 255)), (5, (255, 0, 0))):
                with Image.open(self.directory / f"animation_{number:04d}.png") as frame:
                    self.assertEqual(frame.getpixel((8, 8)), color)

            ui.reset_background()
            self.assertEqual(ui.p.background_images, ())

    def test_invalid_selection_keeps_previous_images(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch.object(app, "load_defaults", return_value=self.params), \
             patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
            self.addCleanup(self.cleanup_ui, ui)
            self.addCleanup(lambda: root.after_cancel(ui._job) if ui._job else None)
            with patch.object(app.filedialog, "askopenfilenames",
                              return_value=(str(self.directory / "missing.png"),)), \
                 patch.object(app.messagebox, "showerror") as error:
                ui.choose_backgrounds()
            error.assert_called_once()
            self.assertEqual(ui.p.background_images, self.paths)

    def test_static_background_alone_is_not_animated(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        p = replace(self.params, stripe_wobble=1, background_animated=False,
                    stripes_animated=False)
        with patch.object(app, "load_defaults", return_value=p), \
             patch.object(app, "_BackgroundWorker", _ThreadWorker):
            ui = app.App(root)
            self.addCleanup(self.cleanup_ui, ui)
            with patch.object(app.messagebox, "showinfo") as info, \
                 patch.object(app.filedialog, "asksaveasfilename") as dialog:
                ui.save_animation()
            info.assert_called_once()
            dialog.assert_not_called()
            for key in ("background_animated", "stripes_animated"):
                with self.subTest(key=key), \
                     patch.object(app.messagebox, "showinfo") as info, \
                     patch.object(app.filedialog, "asksaveasfilename", return_value="") as dialog:
                    ui.vars[key].set(True)
                    ui.save_animation()
                    info.assert_not_called()
                    dialog.assert_called_once()
                    ui.vars[key].set(False)


if __name__ == "__main__":
    unittest.main()
