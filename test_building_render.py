import unittest

import numpy as np
from PIL import Image

import building_render
import crowd


class _Camera:
    w = h = 100
    focal = 50
    near = 1

    def to_cam(self, x, y, z):
        return x, y, z

    def project(self, point):
        x, y, z = point
        return self.w / 2 + self.focal * x / z, self.h / 2 - self.focal * y / z


class _TiltedCamera:
    w = h = 100
    focal = 50
    near = 1
    dist = 10
    up = (0, 0.8, 0.6)
    fwd = (0, 0.6, -0.8)

    def to_cam(self, x, y, z=0):
        return x, y * self.up[1] + z * self.up[2], self.dist + y * self.fwd[1] + z * self.fwd[2]

    def project(self, point):
        x, y, z = point
        return self.w / 2 + self.focal * x / z, self.h / 2 - self.focal * y / z


class BuildingProjectionTests(unittest.TestCase):
    def test_surface_clips_crossing_near_plane(self):
        texture = Image.new("RGBA", (16, 16), "red")
        surface = building_render.project_surface(
            _Camera(), texture, (-1, 1, 0.5), (1, 1, 2), (-1, -1, 0.5))
        self.assertIsNotNone(surface)
        alpha = np.asarray(surface.image.getchannel("A"))
        self.assertTrue(np.any(alpha))
        self.assertGreaterEqual(float(surface.depth[alpha > 0].min()), 0.95)
        self.assertLessEqual(surface.image.width, 100)
        self.assertLessEqual(surface.image.height, 100)

    def test_surface_behind_near_plane_is_not_drawn(self):
        texture = Image.new("RGBA", (16, 16), "red")
        self.assertIsNone(building_render.project_surface(
            _Camera(), texture, (-1, 1, .2), (1, 1, .2), (-1, -1, .2)))

    def test_surface_depth_varies_with_perspective(self):
        texture = Image.new("RGBA", (16, 16), "red")
        surface = building_render.project_surface(
            _Camera(), texture, (-1, 1, 2), (1, 1, 4), (-1, -1, 2))
        alpha = np.asarray(surface.image.getchannel("A"))
        depths = surface.depth[alpha > 0]
        self.assertGreater(float(depths.max() - depths.min()), 1)

    def test_crossing_surface_depths_and_transparency(self):
        image = Image.new("RGB", (2, 1), "white")
        wall = Image.new("RGBA", (2, 1), (255, 0, 0, 255))
        walker = Image.new("RGBA", (2, 1), (0, 0, 255, 255))
        building_render.compose_depth(image, [
            building_render.Fragment(wall, 0, 0, np.array([[1.0, 3.0]])),
            building_render.Fragment(walker, 0, 0, 2.0),
        ])
        self.assertEqual(list(image.getdata()), [(255, 0, 0), (0, 0, 255)])

        image = Image.new("RGB", (1, 1), "white")
        building_render.compose_depth(image, [
            building_render.Fragment(Image.new("RGBA", (1, 1), (255, 0, 0, 128)), 0, 0, 1.0),
            building_render.Fragment(Image.new("RGBA", (1, 1), (0, 0, 255, 255)), 0, 0, 2.0),
        ])
        self.assertEqual(image.getpixel((0, 0)), (128, 0, 127))

    def test_building_fragments_are_composed_without_characters(self):
        image = Image.new("RGB", (4, 4), "white")
        wall = building_render.Fragment(
            Image.new("RGBA", (2, 2), "red"), 1, 1, 2.0)
        crowd.draw_frame(image, _Camera(), [], 0, building_fragments=(wall,))
        self.assertEqual(image.getpixel((1, 1)), (255, 0, 0))
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_building_occludes_lower_body_but_not_head(self):
        class Walker:
            height = 2
            anchor = (2, 8)
            phase = rate = 0
            frames = [Image.new("RGBA", (4, 8), "blue")]

            def ground_pose(self, _time, _obstacle):
                return 0, 0

        camera = _TiltedCamera()
        wall = building_render.Fragment(
            Image.new("RGBA", (4, 7), "red"), 48, 43,
            np.full((7, 4), 9.2))
        image = Image.new("RGB", (100, 100), "white")
        crowd.draw_frame(image, camera, [Walker()], 0, building_fragments=(wall,))
        self.assertEqual(image.getpixel((49, 43)), (0, 0, 255))
        self.assertEqual(image.getpixel((49, 49)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
