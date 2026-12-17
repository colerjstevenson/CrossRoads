"""Perspective projection and per-pixel composition for building surfaces."""

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Fragment:
    image: Image.Image
    left: int
    top: int
    depth: float | np.ndarray


def project_surface(camera, texture, top_left, top_right, bottom_left):
    """Project a planar texture, clipping its polygon at the camera near plane."""
    origin = np.asarray(camera.to_cam(*top_left), dtype=float)
    across = (np.asarray(camera.to_cam(*top_right), dtype=float) - origin) / texture.width
    down = (np.asarray(camera.to_cam(*bottom_left), dtype=float) - origin) / texture.height
    matrix = np.column_stack((across, down, origin))
    projection = np.array(((camera.focal, 0, camera.w / 2),
                           (0, -camera.focal, camera.h / 2),
                           (0, 0, 1))) @ matrix
    if abs(np.linalg.det(projection)) < 1e-10:
        return None

    corners = [matrix @ np.array((x, y, 1)) for x, y in (
        (0, 0), (texture.width, 0),
        (texture.width, texture.height), (0, texture.height))]
    polygon = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        if a[2] >= camera.near:
            polygon.append(a)
        if (a[2] >= camera.near) != (b[2] >= camera.near):
            polygon.append(a + (b - a) * ((camera.near - a[2]) / (b[2] - a[2])))
    if len(polygon) < 3:
        return None
    points = [camera.project(point) for point in polygon]
    left = max(0, math.floor(min(point[0] for point in points)))
    right = min(camera.w, math.ceil(max(point[0] for point in points)))
    top = max(0, math.floor(min(point[1] for point in points)))
    bottom = min(camera.h, math.ceil(max(point[1] for point in points)))
    if left >= right or top >= bottom:
        return None
    raw_inverse = np.linalg.inv(projection)
    inverse = raw_inverse @ np.array(
        ((1, 0, left), (0, 1, top), (0, 0, 1)))
    if abs(inverse[2, 2]) < 1e-12:
        # Move the local origin slightly when it lies exactly on the horizon.
        for dx, dy in ((0.001, 0), (0, 0.001)):
            inverse = raw_inverse @ np.array(
                ((1, 0, left + dx), (0, 1, top + dy), (0, 0, 1)))
            if abs(inverse[2, 2]) >= 1e-12:
                break
        else:
            raise ValueError("Cannot project a building surface at the camera horizon.")
    inverse /= inverse[2, 2]
    size = (right - left, bottom - top)
    image = texture.convert("RGBA").transform(
        size, Image.Transform.PERSPECTIVE, tuple(inverse.flat[:8]),
        resample=Image.Resampling.BICUBIC)
    clip = Image.new("L", size)
    ImageDraw.Draw(clip).polygon(
        [(x - left, y - top) for x, y in points], fill=255)
    alpha = np.asarray(image.getchannel("A"))
    clipped = np.minimum(alpha, np.asarray(clip))
    # The unnormalized inverse's last row is reciprocal camera-space depth.
    xs = np.arange(left, right, dtype=np.float64) + 0.5
    ys = np.arange(top, bottom, dtype=np.float64) + 0.5
    reciprocal = (raw_inverse[2, 0] * xs[np.newaxis, :]
                  + raw_inverse[2, 1] * ys[:, np.newaxis] + raw_inverse[2, 2])
    depth = np.full(reciprocal.shape, np.inf, dtype=np.float64)
    np.divide(1.0, reciprocal, out=depth, where=reciprocal > 0)
    clipped = np.where((reciprocal > 0) & (depth >= camera.near), clipped, 0).astype(np.uint8)
    image.putalpha(Image.fromarray(clipped))
    return Fragment(image, left, top, depth)


def compose_depth(image, fragments, tile_height=32):
    """Composite RGBA fragments far-to-near using their depth at each pixel."""
    width, height = image.size
    output = np.asarray(image.convert("RGB")).copy()
    prepared = []
    for fragment in fragments:
        if fragment.image.mode != "RGBA":
            raise ValueError("Depth fragments must use RGBA images.")
        if isinstance(fragment.depth, np.ndarray) and fragment.depth.shape != (
                fragment.image.height, fragment.image.width):
            raise ValueError("Fragment depth dimensions do not match its image.")
        left, top = fragment.left, fragment.top
        right, bottom = left + fragment.image.width, top + fragment.image.height
        if right > 0 and left < width and bottom > 0 and top < height:
            prepared.append((fragment, np.asarray(fragment.image), right, bottom))
    for top in range(0, height, tile_height):
        bottom = min(height, top + tile_height)
        active = [item for item in prepared if item[0].top < bottom and item[3] > top]
        if not active:
            continue
        tile_shape = (bottom - top, width)
        depths = np.full((len(active), *tile_shape), -np.inf, dtype=np.float64)
        colors = np.zeros((len(active), *tile_shape, 4), dtype=np.uint8)
        for index, (fragment, pixels, right, frag_bottom) in enumerate(active):
            x0, x1 = max(0, fragment.left), min(width, right)
            y0, y1 = max(top, fragment.top), min(bottom, frag_bottom)
            target = (slice(y0 - top, y1 - top), slice(x0, x1))
            source = (slice(y0 - fragment.top, y1 - fragment.top),
                      slice(x0 - fragment.left, x1 - fragment.left))
            part = pixels[source]
            colors[index][target] = part
            depth = fragment.depth[source] if isinstance(fragment.depth, np.ndarray) else fragment.depth
            depths[index][target] = np.where(part[:, :, 3] > 0, depth, -np.inf)
        order = np.argsort(-depths, axis=0, kind="stable")
        result = output[top:bottom].astype(np.uint32)
        for rank in range(len(active)):
            indices = order[rank]
            rgba = np.take_along_axis(colors, indices[None, :, :, None], axis=0)[0].astype(np.uint32)
            alpha = rgba[:, :, 3:4]
            result = (rgba[:, :, :3] * alpha + result * (255 - alpha) + 127) // 255
        output[top:bottom] = result.astype(np.uint8)
    image.paste(Image.fromarray(output))
    return image
