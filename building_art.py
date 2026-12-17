"""Load and assemble the existing modular building artwork.

This module handles source-art validation and flat facade compositing only. It
does not project artwork into world space or mutate any source PNGs.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import re
from typing import TypeAlias

import numpy as np
from PIL import Image


Color: TypeAlias = tuple[int, int, int]
ImagePath: TypeAlias = str | Path

_DEFAULT_ASSET_ROOT = (
    Path(__file__).resolve().parent / "Animations" / "Enviroments" / "Buildings"
)

# Relative path and required canvas dimensions, grouped by the semantic role
# used by the composer. Filenames intentionally match the supplied artwork.
_ASSET_SPECS: dict[str, tuple[tuple[Path, tuple[int, int]], ...]] = {
    "ground_front": tuple(
        (Path("groundfloor", "front_walls", f"ground_front_walls{i:04d}.png"), (768, 512))
        for i in range(3)
    ),
    "ground_side": tuple(
        (Path("groundfloor", "side_walls", f"ground_side_walls{i:04d}.png"), (512, 512))
        for i in range(3)
    ),
    "ground_feature": tuple(
        (Path("groundfloor", "feature", f"ground_features{i:04d}.png"), (768, 512))
        for i in range(3)
    ),
    "upper_front": tuple(
        (Path("upperfloor", "front_walls", f"upper_front_walls{i:04d}.png"), (768, 384))
        for i in range(3)
    ),
    "upper_side": tuple(
        (Path("upperfloor", "side_walls", f"upper_side_walls{i:04d}.png"), (512, 384))
        for i in range(3)
    ),
    "upper_feature": ((Path("upperfloor", "features", "upper_features0000.png"), (768, 384)),),
    "window": tuple(
        (Path("upperfloor", "windows", f"windows{i:04d}.png"), (256, 320))
        for i in range(3)
    ),
    "roof": tuple((Path("roofs", f"roofs{i:04d}.png"), (768, 128)) for i in range(2)),
}

_WINDOW_POSITIONS: dict[str, tuple[tuple[int, int], ...]] = {
    "two": ((128, 50), (448, 50)),
    "three": ((48, 50), (288, 50), (528, 50)),
}
_WINDOW_SIZE = (192, 240)
_ROOT_SIGNATURES: dict[str, tuple[tuple[int, int] | None, ...]] = {}


class AssetValidationError(ValueError):
    """Raised when one or more required building images are missing or invalid."""


def _asset_root(asset_root: ImagePath | None) -> Path:
    return Path(asset_root).expanduser().resolve() if asset_root is not None else _DEFAULT_ASSET_ROOT


def _all_asset_paths(root: Path) -> tuple[tuple[Path, tuple[int, int]], ...]:
    return tuple(
        (root / relative_path, size)
        for entries in _ASSET_SPECS.values()
        for relative_path, size in entries
    )


@lru_cache(maxsize=8)
def _validate_root(root_text: str) -> tuple[Path, ...]:
    root = Path(root_text)
    paths = _all_asset_paths(root)
    errors: list[str] = []
    for path, expected_size in paths:
        expected = f"{expected_size[0]} x {expected_size[1]}"
        if not path.is_file():
            errors.append(f"{path}: missing (expected {expected})")
            continue
        try:
            with Image.open(path) as image:
                actual_size = image.size
                image.verify()
            with Image.open(path) as image:
                image.load()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            errors.append(f"{path}: unreadable (expected {expected}): {exc}")
            continue
        if actual_size != expected_size:
            actual = f"{actual_size[0]} x {actual_size[1]}"
            errors.append(f"{path}: expected {expected}; actual {actual}")
    for entries in _ASSET_SPECS.values():
        expected_names = {relative.name.casefold() for relative, _ in entries}
        directory = root / entries[0][0].parent
        prefix = entries[0][0].stem[:-4]
        if directory.is_dir():
            try:
                for path in directory.iterdir():
                    if (path.is_file()
                            and re.fullmatch(re.escape(prefix) + r"\d+\.png", path.name, re.IGNORECASE)
                            and path.name.casefold() not in expected_names):
                        errors.append(f"{path}: unexpected frame; expected {len(entries)} "
                                      f"numbered {prefix} PNG(s)")
            except OSError as exc:
                errors.append(f"{directory}: cannot inspect frames: {exc}")
    if errors:
        raise AssetValidationError("Building art validation failed:\n- " + "\n- ".join(errors))
    return tuple(path for path, _ in paths)


def validate_assets(asset_root: ImagePath | None = None) -> tuple[Path, ...]:
    """Validate all 21 required PNGs and return their paths in semantic order.

    Errors include the offending full path and, for size mismatches, both
    expected and actual dimensions. Readability is checked by decoding pixels.
    """
    root = _asset_root(asset_root)
    signature = []
    assets = _all_asset_paths(root)
    paths = [path for path, _ in assets]
    paths.extend(sorted({path.parent for path, _ in assets}))
    for path in paths:
        try:
            stat = path.stat()
            signature.append((stat.st_size, stat.st_mtime_ns))
        except OSError:
            signature.append(None)
    key = str(root)
    current = tuple(signature)
    if key in _ROOT_SIGNATURES and _ROOT_SIGNATURES[key] != current:
        clear_art_cache()
    _ROOT_SIGNATURES[key] = current
    return _validate_root(key)


def asset_signature(asset_root: ImagePath | None = None) -> tuple[tuple[int, int] | None, ...]:
    validate_assets(asset_root)
    return _ROOT_SIGNATURES[str(_asset_root(asset_root))]


@lru_cache(maxsize=64)
def _load_asset(path_text: str) -> Image.Image:
    with Image.open(path_text) as source:
        return source.convert("RGBA")


@lru_cache(maxsize=8)
def _wall_base_color(root_text: str, kind: str, side: str) -> Color:
    key = f"{kind}_{side}"
    if key not in _ASSET_SPECS:
        raise ValueError(f"Unknown wall kind/side: {kind!r}/{side!r}")
    path = Path(root_text) / _ASSET_SPECS[key][0][0]
    image = _load_asset(str(path))
    opaque_colors = Counter(
        (red, green, blue)
        for red, green, blue, alpha in image.getdata()
        if alpha >= 240
    )
    if not opaque_colors:
        raise AssetValidationError(f"{path}: no opaque wall pixels for wall tint")
    return opaque_colors.most_common(1)[0][0]


def _validate_color(color: Color | None) -> Color | None:
    if color is None:
        return None
    if (
        not isinstance(color, tuple)
        or len(color) != 3
        or any(not isinstance(channel, int) or not 0 <= channel <= 255 for channel in color)
    ):
        raise ValueError("wall tint must be an RGB tuple of three integers from 0 to 255")
    return color


def _relative_luminance(color: Color) -> float:
    return 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]


def _tint_wall(source: Image.Image, base: Color, tint: Color) -> Image.Image:
    pixels = np.asarray(source).copy()
    ratio = np.asarray(tint, dtype=float) / np.maximum(1, np.asarray(base, dtype=float))
    pixels[:, :, :3] = np.clip(np.rint(pixels[:, :, :3] * ratio), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


@lru_cache(maxsize=32)
def _wall_data(
    kind: str,
    side: str,
    frame: int,
    wall_tint: Color | None,
    root_text: str,
) -> tuple[tuple[int, int], bytes]:
    root = Path(root_text)
    key = f"{kind}_{side}"
    if key not in _ASSET_SPECS:
        raise ValueError("kind must be 'ground' or 'upper' and side must be 'front' or 'side'")
    if not isinstance(frame, int) or not 0 <= frame < len(_ASSET_SPECS[key]):
        raise ValueError(f"{key} frame must be from 0 to {len(_ASSET_SPECS[key]) - 1}")

    path = root / _ASSET_SPECS[key][frame][0]
    texture = _load_asset(str(path))
    if wall_tint is not None:
        base = _wall_base_color(str(root), kind, side)
        applied_tint = wall_tint
        if side == "side":
            front_base = _wall_base_color(str(root), kind, "front")
            brightness_ratio = _relative_luminance(base) / max(
                1.0, _relative_luminance(front_base)
            )
            applied_tint = (
                max(0, min(255, round(wall_tint[0] * brightness_ratio))),
                max(0, min(255, round(wall_tint[1] * brightness_ratio))),
                max(0, min(255, round(wall_tint[2] * brightness_ratio))),
            )
        texture = _tint_wall(texture, base, applied_tint)
    return texture.size, texture.tobytes()


def _wall_layer(kind: str, side: str, frame: int, wall_tint: Color | None, root: Path) -> Image.Image:
    size, pixels = _wall_data(kind, side, frame, wall_tint, str(root))
    return Image.frombytes("RGBA", size, pixels)


def load_wall(
    kind: str,
    side: str = "front",
    frame: int = 0,
    *,
    wall_tint: Color | None = None,
    asset_root: ImagePath | None = None,
) -> Image.Image:
    """Return an independently mutable wall with texture and transparency intact.

    ``kind`` is ``"ground"`` or ``"upper"``; ``side`` is ``"front"`` or
    ``"side"``. A tint specifies the front-wall base color; side walls retain
    the artwork's darker front-to-side luminance relationship.
    """
    if kind not in ("ground", "upper") or side not in ("front", "side"):
        raise ValueError("kind must be 'ground' or 'upper'; side must be 'front' or 'side'")
    tint = _validate_color(wall_tint)
    root = _asset_root(asset_root)
    validate_assets(root)
    return _wall_layer(kind, side, frame, tint, root)


def _composite_at(destination: Image.Image, source: Image.Image, xy: tuple[int, int]) -> None:
    destination.alpha_composite(source, dest=xy)


def _check_index(name: str, index: int, count: int) -> None:
    if not isinstance(index, int) or not 0 <= index < count:
        raise ValueError(f"{name} must be from 0 to {count - 1}")


@lru_cache(maxsize=16)
def _compose_floor_data(
    root_text: str,
    kind: str,
    frame: int,
    feature: int,
    window_style: int,
    window_layout: str,
    wall_tint: Color | None,
) -> tuple[tuple[int, int], bytes]:
    root = Path(root_text)
    if kind == "ground":
        _check_index("frame", frame, 3)
        _check_index("feature", feature, 3)
        floor = _wall_layer("ground", "front", frame, wall_tint, root)
        feature_path = root / _ASSET_SPECS["ground_feature"][feature][0]
        _composite_at(floor, _load_asset(str(feature_path)), (0, 0))
    else:
        _check_index("frame", frame, 3)
        if feature != 0:
            raise ValueError("feature selection only applies to ground floors")
        _check_index("window_style", window_style, 3)
        if window_layout not in _WINDOW_POSITIONS:
            raise ValueError("window_layout must be 'two' or 'three'")

        floor = _wall_layer("upper", "front", frame, wall_tint, root)
        window_path = root / _ASSET_SPECS["window"][window_style][0]
        windows = _load_asset(str(window_path)).resize(
            _WINDOW_SIZE, Image.Resampling.LANCZOS
        )
        for position in _WINDOW_POSITIONS[window_layout]:
            _composite_at(floor, windows, position)
        upper_feature_path = root / _ASSET_SPECS["upper_feature"][0][0]
        _composite_at(floor, _load_asset(str(upper_feature_path)), (0, 0))
    return floor.size, floor.tobytes()


def compose_floor(
    kind: str,
    frame: int,
    *,
    feature: int = 0,
    window_style: int = 0,
    window_layout: str = "three",
    wall_tint: Color | None = None,
    asset_root: ImagePath | None = None,
) -> Image.Image:
    """Return one complete front floor in its original facade canvas.

    Ground floors receive the selected full-size feature overlay. Upper floors
    receive the selected window layout and the mandatory full-size feature
    strip. The returned image is independent of cached art.
    """
    if kind not in ("ground", "upper"):
        raise ValueError("kind must be 'ground' or 'upper'")
    tint = _validate_color(wall_tint)
    root = _asset_root(asset_root)
    validate_assets(root)
    size, pixels = _compose_floor_data(
        str(root), kind, frame, feature, window_style, window_layout, tint
    )
    return Image.frombytes("RGBA", size, pixels)


@lru_cache(maxsize=16)
def _roofline_data(root_text: str, index: int) -> bytes:
    path = Path(root_text) / _ASSET_SPECS["roof"][index][0]
    return _load_asset(str(path)).tobytes()


def roofline_asset(index: int, *, asset_root: ImagePath | None = None) -> Image.Image:
    """Return one transparent, full-canvas roofline as an independent image."""
    _check_index("roofline", index, len(_ASSET_SPECS["roof"]))
    root = _asset_root(asset_root)
    validate_assets(root)
    return Image.frombytes("RGBA", (768, 128), _roofline_data(str(root), index))


def compose_facade(
    upper_floors: int = 1,
    *,
    ground_wall_frame: int = 0,
    upper_wall_frame: int = 0,
    ground_feature: int = 0,
    window_style: int = 0,
    window_layout: str = "three",
    roofline: int = 0,
    wall_tint: Color | None = None,
    asset_root: ImagePath | None = None,
) -> Image.Image:
    """Compose front facade art in native facade coordinates.

    Returns an RGBA image with the roofline first, upper floors above the
    ground floor, then the ground feature overlay. Upper windows use the
    predefined ``"two"`` or ``"three"`` full-canvas templates; the upper
    feature strip is composited on every upper floor.
    """
    if not isinstance(upper_floors, int) or upper_floors < 0:
        raise ValueError("upper_floors must be a non-negative integer")
    tint = _validate_color(wall_tint)
    root = _asset_root(asset_root)
    validate_assets(root)

    _check_index("ground_wall_frame", ground_wall_frame, 3)
    _check_index("upper_wall_frame", upper_wall_frame, 3)
    _check_index("ground_feature", ground_feature, 3)
    _check_index("window_style", window_style, 3)
    _check_index("roofline", roofline, 2)
    if window_layout not in _WINDOW_POSITIONS:
        raise ValueError("window_layout must be 'two' or 'three'")

    result = Image.new("RGBA", (768, 128 + upper_floors * 384 + 512), (0, 0, 0, 0))
    _composite_at(result, roofline_asset(roofline, asset_root=root), (0, 0))

    for floor in range(upper_floors):
        y = 128 + (upper_floors - floor - 1) * 384
        _composite_at(
            result,
            compose_floor(
                "upper",
                upper_wall_frame,
                window_style=window_style,
                window_layout=window_layout,
                wall_tint=tint,
                asset_root=root,
            ),
            (0, y),
        )

    ground_y = 128 + upper_floors * 384
    _composite_at(
        result,
        compose_floor(
            "ground",
            ground_wall_frame,
            feature=ground_feature,
            wall_tint=tint,
            asset_root=root,
        ),
        (0, ground_y),
    )
    return result


def clear_art_cache() -> None:
    """Clear decoded-image, assembled-art, wall-palette, and validation caches."""
    _load_asset.cache_clear()
    _wall_base_color.cache_clear()
    _wall_data.cache_clear()
    _compose_floor_data.cache_clear()
    _roofline_data.cache_clear()
    _validate_root.cache_clear()
    _ROOT_SIGNATURES.clear()
