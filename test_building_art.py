import unittest
import shutil
import tempfile
from pathlib import Path

from PIL import Image

import building_art


class BuildingArtTests(unittest.TestCase):
    def tearDown(self):
        building_art.clear_art_cache()

    def test_all_21_real_assets_validate_with_documented_dimensions(self):
        paths = building_art.validate_assets()
        self.assertEqual(len(paths), 21)
        for path in paths:
            with self.subTest(path=path):
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    self.assertGreater(image.width, 0)
                    self.assertGreater(image.height, 0)

        dimensions = {
            "front_walls": {"ground_front_walls": (768, 512),
                            "upper_front_walls": (768, 384)},
            "side_walls": {"ground_side_walls": (512, 512),
                           "upper_side_walls": (512, 384)},
            "feature": {"ground_features": (768, 512)},
            "features": {"upper_features": (768, 384)},
            "windows": {"windows": (256, 320)},
            "roofs": {"roofs": (768, 128)},
        }
        for path in paths:
            parent = path.parent.name
            prefix = path.stem.rstrip("0123456789")
            with self.subTest(path=path):
                with Image.open(path) as image:
                    self.assertEqual(image.size, dimensions[parent][prefix])

    def test_validation_reports_every_missing_full_path_and_expected_size(self):
        missing_root = Path(__file__).resolve().parent / "missing-building-assets"
        with self.assertRaises(building_art.AssetValidationError) as caught:
            building_art.validate_assets(missing_root)
        message = str(caught.exception)
        self.assertIn(str(missing_root / "upperfloor/side_walls/upper_side_walls0000.png"),
                      message)
        self.assertIn("expected 512 x 384", message)
        self.assertEqual(message.count("missing (expected"), 21)

    def test_wall_transparency_matches_source_and_preserves_front_side_shading(self):
        front = building_art.load_wall("ground", "front")
        side = building_art.load_wall("ground", "side")
        self.assertEqual(front.mode, "RGBA")
        self.assertEqual(side.mode, "RGBA")
        repeated = building_art.load_wall("ground", "front")
        self.assertEqual(front.getchannel("A").tobytes(), repeated.getchannel("A").tobytes())
        root = Path(__file__).resolve().parent / "Animations/Enviroments/Buildings"
        with Image.open(root / "groundfloor/front_walls/ground_front_walls0000.png") as source:
            source_alpha = source.convert("RGBA").getchannel("A")
            self.assertEqual(
                front.getchannel("A").tobytes(),
                source_alpha.tobytes(),
            )
        self.assertGreater(
            sum(front.getpixel((200, 200))[:3]),
            sum(side.getpixel((200, 200))[:3]),
        )
        self.assertGreater(len(set(front.getdata())), 1)

    def test_tint_keeps_texture_and_darkens_side_by_the_original_ratio(self):
        tint = (80, 140, 210)
        front = building_art.load_wall("upper", "front", wall_tint=tint)
        side = building_art.load_wall("upper", "side", wall_tint=tint)
        self.assertGreater(len(set(front.getdata())), 1)
        self.assertLess(
            sum(side.getpixel((200, 200))[:3]),
            sum(front.getpixel((200, 200))[:3]),
        )

    def test_facade_composition_is_deterministic_and_uses_native_floor_layouts(self):
        two_windows = building_art.compose_facade(
            2, window_layout="two", ground_feature=1, window_style=2, roofline=1
        )
        repeated = building_art.compose_facade(
            2, window_layout="two", ground_feature=1, window_style=2, roofline=1
        )
        three_windows = building_art.compose_facade(
            2, window_layout="three", ground_feature=1, window_style=2, roofline=1
        )
        self.assertEqual(two_windows.size, (768, 128 + 2 * 384 + 512))
        self.assertEqual(two_windows.tobytes(), repeated.tobytes())
        self.assertNotEqual(two_windows.tobytes(), three_windows.tobytes())
        self.assertEqual(two_windows.mode, "RGBA")

    def test_compose_floor_returns_full_size_art_with_feature_layers(self):
        root = Path(__file__).resolve().parent / "Animations/Enviroments/Buildings"
        ground = building_art.compose_floor("ground", 2, feature=2)
        upper = building_art.compose_floor(
            "upper", 1, window_style=2, window_layout="two"
        )
        self.assertEqual(ground.size, (768, 512))
        self.assertEqual(upper.size, (768, 384))
        self.assertEqual(ground.mode, "RGBA")
        self.assertEqual(upper.mode, "RGBA")

        with Image.open(root / "groundfloor/feature/ground_features0002.png") as source:
            feature = source.convert("RGBA")
        x, y = next(
            (x, y)
            for y in range(feature.height)
            for x in range(feature.width)
            if feature.getpixel((x, y))[3] == 255
        )
        self.assertEqual(ground.getpixel((x, y)), feature.getpixel((x, y)))

        with Image.open(root / "upperfloor/features/upper_features0000.png") as source:
            strip = source.convert("RGBA")
        x, y = next(
            (x, y)
            for y in range(strip.height)
            for x in range(strip.width)
            if strip.getpixel((x, y))[3] == 255
        )
        self.assertEqual(upper.getpixel((x, y)), strip.getpixel((x, y)))

    def test_cached_floor_and_roofline_results_are_independent_copies(self):
        floor = building_art.compose_floor("ground", 0)
        floor_bytes = floor.tobytes()
        floor.putpixel((0, 0), (0, 0, 0, 0))
        self.assertEqual(building_art.compose_floor("ground", 0).tobytes(), floor_bytes)

        roof = building_art.roofline_asset(1)
        roof_bytes = roof.tobytes()
        roof.putpixel((0, 0), (0, 0, 0, 0))
        self.assertEqual(building_art.roofline_asset(1).tobytes(), roof_bytes)

    def test_feature_strip_and_roofline_keep_their_source_canvas_alignment(self):
        root = Path(__file__).resolve().parent / "Animations/Enviroments/Buildings"
        facade = building_art.compose_facade(
            1, ground_feature=1, window_layout="two", roofline=1
        )

        def opaque_sample(relative_path):
            with Image.open(root / relative_path) as source:
                overlay = source.convert("RGBA")
            for y in range(overlay.height):
                for x in range(overlay.width):
                    pixel = overlay.getpixel((x, y))
                    if pixel[3] == 255:
                        return x, y, pixel
            self.fail(f"No opaque sample found in {relative_path}")

        x, y, pixel = opaque_sample("roofs/roofs0001.png")
        self.assertEqual(facade.getpixel((x, y)), pixel)
        x, y, pixel = opaque_sample("upperfloor/features/upper_features0000.png")
        self.assertEqual(facade.getpixel((x, 128 + y)), pixel)
        x, y, pixel = opaque_sample("groundfloor/feature/ground_features0001.png")
        self.assertEqual(facade.getpixel((x, 128 + 384 + y)), pixel)

    def test_returned_art_is_independent_of_cached_source_images(self):
        path = building_art.validate_assets()[0]
        with Image.open(path) as source:
            original = source.convert("RGBA").tobytes()
        wall = building_art.load_wall("ground")
        wall.putpixel((0, 0), (0, 0, 0, 0))
        building_art.clear_art_cache()
        with Image.open(path) as source:
            self.assertEqual(source.convert("RGBA").tobytes(), original)
            source_alpha = source.convert("RGBA").getchannel("A").tobytes()
        self.assertEqual(
            building_art.load_wall("ground").getchannel("A").tobytes(),
            source_alpha,
        )

    def test_asset_changes_invalidate_cached_art(self):
        source = Path(__file__).resolve().parent / "Animations" / "Enviroments" / "Buildings"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "assets"
            shutil.copytree(source, root)
            original = building_art.roofline_asset(0, asset_root=root).tobytes()
            path = root / "roofs" / "roofs0000.png"
            Image.new("RGBA", (768, 128), (12, 34, 56, 255)).save(path)
            changed = building_art.roofline_asset(0, asset_root=root).tobytes()
            self.assertNotEqual(original, changed)
            extra = root / "roofs" / "roofs0002.png"
            Image.new("RGBA", (768, 128), (0, 0, 0, 0)).save(extra)
            with self.assertRaisesRegex(building_art.AssetValidationError, "unexpected frame"):
                building_art.validate_assets(root)

    def test_invalid_side_wall_dimensions_report_the_path_and_sizes(self):
        source = Path(__file__).resolve().parent / "Animations" / "Enviroments" / "Buildings"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "assets"
            shutil.copytree(source, root)
            path = root / "upperfloor" / "side_walls" / "upper_side_walls0000.png"
            Image.new("RGBA", (512, 512)).save(path)
            with self.assertRaises(building_art.AssetValidationError) as caught:
                building_art.validate_assets(root)
            self.assertIn(str(path), str(caught.exception))
            self.assertIn("expected 512 x 384; actual 512 x 512", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
