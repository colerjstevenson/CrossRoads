"""Deterministic ground-plane paths around rectangular obstacles."""

import heapq
import math


def segment_intersects_rectangle(start, end, rectangle):
    """Return whether a closed line segment touches a closed rectangle."""
    return _segment_interval(start, end, rectangle) is not None


def _segment_interval(start, end, rectangle):
    x0, y0, x1, y1 = rectangle
    low, high = 0.0, 1.0
    for position, delta, minimum, maximum in (
            (start[0], end[0] - start[0], x0, x1),
            (start[1], end[1] - start[1], y0, y1)):
        if abs(delta) < 1e-12:
            if position < minimum or position > maximum:
                return None
            continue
        first, last = (minimum - position) / delta, (maximum - position) / delta
        low = max(low, min(first, last))
        high = min(high, max(first, last))
        if low > high:
            return None
    return low, high


def route_within_regions(route, rectangles, *, rotated_rectangles=(), rotation=0.0):
    """Check complete coverage by rectangles in either coordinate frame.

    Test secondary rectangles after rotating route points by ``rotation`` radians.
    """
    rectangles = tuple(rectangles)
    rotated_rectangles = tuple(rotated_rectangles)
    ca, sa = math.cos(rotation), math.sin(rotation)
    segments = zip(route, route[1:]) if len(route) > 1 else ((route[0], route[0]),)
    for start, end in segments:
        intervals = sorted(interval for rectangle in rectangles
                           if (interval := _segment_interval(start, end, rectangle)) is not None)
        if rotated_rectangles:
            rotated_start = (start[0] * ca - start[1] * sa,
                             start[0] * sa + start[1] * ca)
            rotated_end = (end[0] * ca - end[1] * sa,
                           end[0] * sa + end[1] * ca)
            intervals.extend(interval for rectangle in rotated_rectangles
                             if (interval := _segment_interval(
                                 rotated_start, rotated_end, rectangle)) is not None)
            intervals.sort()
        covered = 0.0
        if not intervals:
            return False
        for low, high in intervals:
            if low > covered + 1e-8:
                return False
            covered = max(covered, high)
        if covered < 1 - 1e-8:
            return False
    return True


def route_clear(route, rectangles):
    if not route:
        return True
    rectangles = tuple(rectangles)
    segments = zip(route, route[1:]) if len(route) > 1 else ((route[0], route[0]),)
    return all(not segment_intersects_rectangle(start, end, rectangle)
               for start, end in segments for rectangle in rectangles)


def detour(start, end, rectangles):
    """Find a shortest visibility-graph path around axis-aligned rectangles."""
    rectangles = tuple(rectangles)
    if not route_clear((start,), rectangles) or not route_clear((end,), rectangles):
        raise ValueError("A pedestrian entry or exit is inside an obstacle.")
    if route_clear((start, end), rectangles):
        return (start, end)

    # Include the exterior corners of overlapping rectangles as well as their
    # edge intersections, so their union behaves as one obstacle.
    scale = max((max(abs(value) for value in rect) for rect in rectangles), default=1.0)
    margin = max(1e-5, scale * 1e-8)
    corners = set()
    for x0, y0, x1, y1 in rectangles:
        corners.update((x, y) for x in (x0 - margin, x1 + margin)
                       for y in (y0 - margin, y1 + margin))
        for bx0, by0, bx1, by1 in rectangles:
            for x in (x0, x1):
                for y in (by0, by1):
                    if bx0 <= x <= bx1 and y0 <= y <= y1:
                        corners.update((x + dx, y + dy) for dx in (-margin, margin)
                                       for dy in (-margin, margin))
    points = [start, end]
    points.extend(point for point in sorted(corners) if route_clear((point,), rectangles))

    distance = [math.inf] * len(points)
    distance[0] = 0.0
    previous = [None] * len(points)
    queue = [(0.0, 0)]
    while queue:
        cost, index = heapq.heappop(queue)
        if cost != distance[index]:
            continue
        if index == 1:
            path = []
            while index is not None:
                path.append(points[index])
                index = previous[index]
            return tuple(reversed(path))
        for other, point in enumerate(points):
            if other == index:
                continue
            candidate = cost + math.dist(points[index], point)
            if candidate < distance[other] and route_clear((points[index], point), rectangles):
                distance[other] = candidate
                previous[other] = index
                heapq.heappush(queue, (candidate, other))
    raise ValueError("No pedestrian route can avoid the selected obstacles.")
