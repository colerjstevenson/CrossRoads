"""Deterministic local pedestrian motion, independent of sprite rendering."""

import math
import random
from collections import OrderedDict

import numpy as np

import building_paths
import crowd


class VisibilitySummary:
    """Constant-space results for frames explicitly checked by the renderer."""

    def __init__(self):
        self.target = None
        self.first_excess = None
        self.maximum_count = None
        self.maximum_frame = None
        self.frames_checked = 0

    def reset(self, target=None):
        self.target = None if target is None else max(0, int(target))
        self.first_excess = None
        self.maximum_count = None
        self.maximum_frame = None
        self.frames_checked = 0

    def observe(self, frame, visible_count, target):
        target = max(0, int(target))
        if self.target != target:
            self.reset(target)
        frame, visible_count = int(frame), int(visible_count)
        self.frames_checked += 1
        if self.maximum_count is None or visible_count > self.maximum_count:
            self.maximum_count, self.maximum_frame = visible_count, frame
        if visible_count > target and self.first_excess is None:
            self.first_excess = frame, visible_count

    @property
    def warning(self):
        if self.first_excess is None:
            return None
        frame, count = self.first_excess
        return (f"Pedestrian maximum of {self.target} exceeded at frame {frame + 1} "
                f"({count} projected walkers); maximum observed was "
                f"{self.maximum_count} at frame {self.maximum_frame + 1}.")


class CrowdSimulation:
    def __init__(self, params, people, custom=(), dog=None, interaction=None,
                 rectangles=()):
        self.params = params
        self.people = tuple(people)
        self.custom = tuple(custom)
        self.agents = self.people + self.custom
        self.dog = dog
        self.interaction = interaction
        self.rectangles = tuple(rectangles)
        self.count = len(self.agents)
        self.automatic = len(self.people)
        self.radii = np.array([agent.height * .15 for agent in self.agents])
        self.space = np.array([params.crowd_personal_space * agent.height / 1.75
                               for agent in self.agents])
        self.clock = np.zeros(self.count)
        self.blocked_time = np.zeros(self.automatic)
        self.appearance_generations = np.zeros(self.automatic, dtype=np.int64)
        self.traversal_indices = np.zeros(self.automatic, dtype=np.int64)
        self.entered = np.zeros(self.automatic, dtype=bool)
        self.offsets = np.zeros((self.count, 2))
        self.corrections = np.zeros((self.count, 2))
        self.sides = np.zeros((self.count, self.count))
        self.history = OrderedDict()
        self.checkpoints = OrderedDict()
        self.visibility = VisibilitySummary()
        self.motion_warning = None
        self._latest = 0
        initial = self._guides(0)[0]
        self.positions = initial.copy()
        self.motion = self._guides(0)[1]
        speed = np.linalg.norm(self.motion, axis=1)
        self.facing = np.divide(self.motion, speed[:, None], out=np.zeros_like(self.motion),
                                where=speed[:, None] > 1e-9)
        angle = math.radians(params.angle)
        self.camera_axes = np.array(((math.sin(angle), math.cos(angle)),
                                     (math.cos(angle), -math.sin(angle))))
        components = self.facing @ self.camera_axes.T
        self.facing_signs = np.column_stack((np.where(components[:, 0] < -1e-9, -1, 1),
                                             np.where(components[:, 1] > 1e-9, 1, -1)))
        self.travel = np.zeros(self.count)
        for i in range(self.automatic):
            candidate = (self._clear_obstacles(i, initial[i], 0)
                         if params.crowd_steering_strength > 0 else initial[i])
            obstacles = self._obstacles(0) if params.crowd_steering_strength > 0 else ()
            if not self._allowed(i, initial[i], candidate, initial[i], obstacles):
                raise ValueError(
                    "Could not find a valid starting position for a pedestrian; check "
                    "crossing width, sidewalks, dog clearance, and building placement.")
            self.positions[i] = candidate
            self.offsets[i] = candidate - initial[i]
        self._record(0)
        self.initial_state = self._snapshot()
        self.replay_state = self.initial_state
        for index, agent in enumerate(self.agents):
            agent.simulation = self
            agent.simulation_index = index

    def visible_count(self, frame, cam, target=None):
        """Return visible automatic walkers and optionally track this requested frame.

        Random-access calls inspect only ``frame`` for visibility; callers that need a
        shot-wide warning must invoke this for every output frame.
        """
        count = crowd.projected_visible_count(self.people, cam, frame)
        if target is not None:
            self.visibility.observe(frame, count, target)
        return count

    def appearance_generation(self, index, frame):
        if frame < 0:
            return 0
        frame = int(frame)
        self.advance(frame)
        return int(self.history[frame][index, 6])

    @property
    def visibility_warning(self):
        warnings = [warning for warning in (self.motion_warning, self.visibility.warning)
                    if warning]
        return "\n".join(warnings) if warnings else None

    def reset_visibility_summary(self, target=None):
        self.visibility.reset(target)

    def _guides(self, frame):
        positions = np.zeros((self.count, 2))
        velocities = np.zeros((self.count, 2))
        movable = np.ones(self.count, dtype=bool)
        for i, agent in enumerate(self.agents):
            if i < self.automatic:
                t = self.clock[i]
                positions[i] = self._guide_pose(i, t)
                before = np.array(self._guide_pose(i, t - .05))
                after = np.array(self._guide_pose(i, t + .05))
                velocities[i] = (after - before) / .1
                speed = agent.rate / crowd.FRAME_COUNT * crowd.STRIDE_FACTOR * agent.height
                if np.linalg.norm(velocities[i]) > 2 * speed:
                    velocities[i] = 0
                if agent.traversals:
                    traversal = agent.traversals[int(self.traversal_indices[i])]
                    distance = agent.offset + speed * t
                    deviation = float(np.linalg.norm(self.offsets[i]))
                    if distance >= traversal.distances[-1] and deviation > 1e-8:
                        velocities[i] = -self.offsets[i] / deviation * speed
            else:
                positions[i] = agent.guide_pose(frame)[:2]
                before = np.array(agent.guide_pose(frame - .05)[:2])
                after = np.array(agent.guide_pose(frame + .05)[:2])
                velocities[i] = (after - before) / .1
                movable[i] = (agent.interaction is None and len(agent.spec.route) > 1
                              and agent.spec.departure < frame < agent.spec.walk_end(agent.fps))
        return positions, velocities, movable

    def _guide_pose(self, index, clock):
        person = self.people[index]
        if person.traversals:
            return person.traversal_pose(int(self.traversal_indices[index]), clock)[:2]
        return person.guide_pose(clock)

    def guide_pose(self, index, frame):
        """The unsteered guide for an automatic walker at a recorded frame."""
        self.advance(frame)
        pose = self.history[frame][index]
        person = self.people[index]
        if person.traversals:
            return person.traversal_pose(int(pose[7]), pose[5])[:2]
        return person.guide_pose(pose[5])

    def _exited(self, index):
        person = self.people[index]
        if not person.traversals:
            return False
        traversal = person.traversals[int(self.traversal_indices[index])]
        step = person.rate / crowd.FRAME_COUNT * crowd.STRIDE_FACTOR * person.height
        distance = person.offset + step * self.clock[index]
        return ((self.entered[index] or distance >= traversal.exit_distance)
                and crowd.person_fully_hidden(
                    person, person.camera, self.positions[index],
                    generation=int(self.appearance_generations[index]),
                    motion=self.motion[index]))

    def _handoff(self, index, frame):
        if not self._exited(index):
            return
        person = self.people[index]
        generation = int(self.appearance_generations[index]) + 1
        rng = random.Random(f"{person.replacement_seed}:arrival:{generation}")
        choices = list(range(len(person.traversals)))
        rng.shuffle(choices)
        obstacles = self._obstacles(frame)
        for choice in choices:
            position = np.array(person.traversals[choice].route[0])
            if not crowd.person_fully_hidden(
                    person, person.camera, position, generation=generation):
                continue
            if not self._allowed(index, position, position, position, obstacles):
                continue
            occupied = any(
                np.linalg.norm(position - other) < self.radii[index] + self.radii[j]
                for j, other in enumerate(self.positions) if j != index)
            if occupied:
                continue
            step = person.rate / crowd.FRAME_COUNT * crowd.STRIDE_FACTOR * person.height
            self.clock[index] = -person.offset / step
            self.traversal_indices[index] = choice
            self.appearance_generations[index] = generation
            self.entered[index] = False
            self.positions[index] = position
            self.offsets[index] = 0
            self.corrections[index] = 0
            self.motion[index] = 0
            guide_motion = self._guides(frame)[1][index]
            speed = np.linalg.norm(guide_motion)
            self.facing[index] = guide_motion / speed if speed > 1e-9 else 0
            components = self.camera_axes @ guide_motion
            self.facing_signs[index] = (-1 if components[0] < -1e-9 else 1,
                                        1 if components[1] > 1e-9 else -1)
            self.travel[index] = 0
            self.blocked_time[index] = 0
            self.sides[index, :] = 0
            self.sides[:, index] = 0
            return
        # A moving actor can temporarily occupy an otherwise valid entrance.
        # Leave this already-hidden slot waiting and retry on the next frame.

    def _obstacles(self, frame):
        if self.dog is None:
            return ()
        if self.interaction is not None:
            return ((np.array(self.interaction.dog_pose(frame)[:2]),
                     max(self.dog.clearance, self.dog.height * .5)),
                    (np.array(self.interaction.pose(frame)[:2]),
                     self.interaction.height * .35))
        if self.dog.clearance > 0:
            return ((np.array((self.dog.x, self.dog.y)), self.dog.clearance),)
        return ()

    def _clear_obstacles(self, index, candidate, frame):
        candidate = candidate.copy()
        obstacles = self._obstacles(frame)
        if obstacles and index < self.automatic and not self.people[index].detour:
            person = self.people[index]
            lateral = 1 if person.route.along_x else 0
            candidate[lateral] = np.clip(candidate[lateral], -person.route.half_depth,
                                         person.route.half_depth)
        for _ in range(16):
            changed = False
            for center, radius in obstacles:
                delta = candidate - center
                distance = float(np.linalg.norm(delta))
                step = (self.people[index].rate / crowd.FRAME_COUNT
                        * crowd.STRIDE_FACTOR * self.people[index].height
                        if index < self.automatic else 0)
                # Keep chords between output frames outside the clearance circle.
                boundary = radius + step * step / (2 * max(.01, radius)) + 1e-4
                if distance < boundary:
                    if distance < 1e-8:
                        delta = np.array((0.0, 1.0))
                        distance = 1
                    candidate = center + delta / distance * boundary
                    if index < self.automatic and not self.people[index].detour:
                        person = self.people[index]
                        lateral = 1 if person.route.along_x else 0
                        along = 1 - lateral
                        limit = person.route.half_depth
                        candidate[lateral] = np.clip(candidate[lateral], -limit, limit)
                        gap = candidate[lateral] - center[lateral]
                        if abs(gap) < boundary:
                            side = math.copysign(1, delta[along]) if abs(delta[along]) > 1e-8 else 1
                            candidate[along] = center[along] + side * math.sqrt(
                                max(0, boundary ** 2 - gap ** 2))
                    changed = True
            if not changed:
                break
        return candidate

    def _record(self, frame):
        poses = np.zeros((self.count, 10))
        poses[:, :2] = self.positions
        poses[:, 2:4] = self.motion
        components = self.facing @ self.camera_axes.T
        magnitude = np.linalg.norm(components, axis=1)
        components = self.facing_signs * np.maximum(np.abs(components), magnitude[:, None] * 1e-6)
        poses[:, 8:10] = components @ self.camera_axes
        poses[:, 4] = self.travel
        poses[:, 5] = self.clock
        poses[:self.automatic, 6] = self.appearance_generations
        poses[:self.automatic, 7] = self.traversal_indices
        for index, person in enumerate(self.people):
            if person.traversals and not crowd.person_fully_hidden(
                    person, person.camera, self.positions[index],
                    generation=int(self.appearance_generations[index]), motion=self.motion[index]):
                self.entered[index] = True
        self.history[frame] = poses
        self.history.move_to_end(frame)
        if len(self.history) > 256:
            self.history.popitem(last=False)

    def _snapshot(self):
        return (self._latest, self.clock.copy(), self.offsets.copy(),
                self.corrections.copy(), self.sides.copy(), self.positions.copy(),
                self.travel.copy(), self.motion.copy(), self.appearance_generations.copy(),
                self.blocked_time.copy(), self.traversal_indices.copy(), self.entered.copy(),
                self.facing.copy(), self.facing_signs.copy())

    def _restore(self, state):
        (self._latest, self.clock, self.offsets, self.corrections, self.sides,
         self.positions, self.travel, self.motion, self.appearance_generations,
         self.blocked_time, self.traversal_indices, self.entered,
         self.facing, self.facing_signs) = (
            state[0], *(array.copy() for array in state[1:]))

    def pose(self, index, frame):
        if frame < 0:
            agent = self.agents[index]
            if index < self.automatic:
                return (*agent.guide_pose(frame), 0.0, 0.0, 0.0)
            return agent.guide_pose(frame)
        frame = int(frame)
        self.advance(frame)
        return tuple(float(value) for value in self.history[frame][index, :5])

    def clock_at(self, index, frame):
        if frame < 0:
            return frame
        self.advance(int(frame))
        return float(self.history[int(frame)][index, 5])

    def drawing_direction(self, index, frame):
        if frame < 0:
            return self.pose(index, frame)[2:4]
        self.advance(int(frame))
        return tuple(float(value) for value in self.history[int(frame)][index, 8:10])

    def advance(self, frame, cancelled=None):
        if frame <= self._latest:
            if frame not in self.history:
                saved = self._snapshot()
                checkpoint = max((key for key in self.checkpoints if key <= frame), default=0)
                state = self.checkpoints.get(checkpoint, self.initial_state)
                if state[0] <= self.replay_state[0] <= frame:
                    state = self.replay_state
                self._restore(state)
                try:
                    self._record(self._latest)
                    self._advance_to(frame, cancelled)
                    self.replay_state = self._snapshot()
                finally:
                    self._restore(saved)
            return
        self._advance_to(frame, cancelled)

    def _advance_to(self, frame, cancelled):
        while self._latest < frame:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Crowd simulation cancelled.")
            exited = [index for index in range(self.automatic) if self._exited(index)]
            _, velocities, _ = self._guides(self._latest)
            speed = max(np.linalg.norm(velocities, axis=1), default=0)
            minimum = max(.04, min(self.radii, default=.1) / 2)
            steps = max(1, math.ceil(speed / minimum))
            frame_start = self.positions.copy()
            for substep in range(steps):
                self._step(self._latest + (substep + 1) / steps, 1 / steps, frame_start)
            self._latest += 1
            for index in exited:
                if self._exited(index):
                    self._handoff(index, self._latest)
            self._update_facing()
            self._record(self._latest)
            if self._latest % 128 == 0:
                self.checkpoints[self._latest] = self._snapshot()
                self.checkpoints.move_to_end(self._latest)
                if len(self.checkpoints) > 32:
                    self.checkpoints.popitem(last=False)

    def _update_facing(self):
        speed = np.linalg.norm(self.motion, axis=1)
        moving = speed > 1e-9
        unit = np.divide(self.motion, speed[:, None], out=np.zeros_like(self.motion),
                         where=moving[:, None])
        # Smooth heading over time, then retain each sprite-facing sign near its axis.
        blend = 1 - math.exp(-1 / (self.params.anim_fps * .25))
        filtered = self.facing + (unit - self.facing) * blend
        self.facing[moving] = filtered[moving]
        components = self.facing @ self.camera_axes.T
        threshold = np.linalg.norm(components, axis=1)[:, None] * .18
        self.facing_signs = np.where(components > threshold, 1,
                                     np.where(components < -threshold, -1, self.facing_signs))

    def _allowed(self, index, start, end, guide, obstacles=()):
        radius = self.radii[index]
        building_radius = self.agents[index].height * .35
        if index < self.automatic and self.params.sidewalks_enabled:
            building_radius = min(building_radius, self.params.sidewalk_width * .45)
        rectangles = tuple((x0 - building_radius, y0 - building_radius,
                            x1 + building_radius, y1 + building_radius)
                           for x0, y0, x1, y1 in self.rectangles)
        road_route = tuple(crowd.road_point(self.params, *point) for point in (start, end))
        if not building_paths.route_clear(road_route, rectangles):
            return False
        if index < self.automatic and not crowd.route_walkable(self.params, road_route):
            return False
        if any(np.linalg.norm(end - center) < clearance - 1e-8
               for center, clearance in obstacles):
            return False
        if self.interaction is None:
            delta = end - start
            length_squared = float(delta @ delta)
            for center, clearance in obstacles:
                if np.linalg.norm(start - center) < clearance - 1e-8:
                    continue
                fraction = (float(np.clip((center - start) @ delta / length_squared, 0, 1))
                            if length_squared else 0)
                if np.linalg.norm(start + fraction * delta - center) < clearance - 1e-8:
                    return False
        deviation = max(max(.25, self.space[index] + radius) * 3,
                        max((clearance * 1.5 for _, clearance in obstacles), default=0))
        if index >= self.automatic:
            return np.linalg.norm(end - guide) <= max(radius, self.space[index]) * 2
        person = self.people[index]
        p = self.params
        if not person.detour:
            lateral = 1 if person.route.along_x else 0
            # Hidden camera-horizontal extensions are outside the crossing.
            along = guide[1 - lateral]
            if person.route.start <= along <= person.route.end:
                limit = max(0, person.route.half_depth - radius)
                if (abs(start[lateral]) > limit + 1e-8
                        or any(np.linalg.norm(end - center) <= clearance * 1.6
                               for center, clearance in obstacles)):
                    limit = person.route.half_depth
                if abs(end[lateral]) > limit + 1e-8:
                    return False
        elif not p.sidewalks_enabled:
            lateral = 1 if person.route.along_x else 0
            if abs(end[lateral] - guide[lateral]) > max(radius, p.depth / 2 - radius):
                return False
        if index < self.automatic:
            person = self.people[index]
            if not person.detour:
                lateral = 1 if person.route.along_x else 0
                return abs(end[lateral] - guide[lateral]) <= deviation
        return np.linalg.norm(end - guide) <= deviation

    def _step(self, frame, dt, frame_start):
        _, velocities, movable = self._guides(frame - dt)
        speeds = np.linalg.norm(velocities, axis=1)
        units = np.divide(velocities, speeds[:, None], out=np.zeros_like(velocities),
                          where=speeds[:, None] > 1e-9)
        normals = np.column_stack((units[:, 1], -units[:, 0]))
        steering = np.zeros_like(velocities)
        slowing = np.zeros(self.count)
        strength = self.params.crowd_steering_strength
        if self.count:
            delta = self.positions[:, None, :] - self.positions[None, :, :]
            distances = np.linalg.norm(delta, axis=2)
            comfort = (self.radii[:, None] + self.radii[None, :]
                       + (self.space[:, None] + self.space[None, :]) / 2)
            relative = velocities[:, None, :] - velocities[None, :, :]
            relative_speed = np.sum(relative * relative, axis=2)
            encounter = np.clip(-np.sum(delta * relative, axis=2)
                                / np.maximum(1e-9, relative_speed), 0, 6)
            closest = np.linalg.norm(delta + relative * encounter[..., None], axis=2)
            reach = comfort + (speeds[:, None] + speeds[None, :]) * 6
            active = distances <= reach
            self.sides[~active] = 0
            threat = np.maximum(0, 1 - closest / np.maximum(.01, comfort))
            threat[~active | ((encounter == 0) & (distances >= comfort))] = 0
            np.fill_diagonal(threat, 0)
            pair_normals = np.stack((relative[:, :, 1], -relative[:, :, 0]), axis=2)
            pair_lengths = np.linalg.norm(pair_normals, axis=2)
            pair_normals = np.divide(pair_normals, pair_lengths[..., None],
                                     out=np.broadcast_to(normals[:, None, :], pair_normals.shape).copy(),
                                     where=pair_lengths[..., None] > 1e-9)
            lateral = np.sum(delta * pair_normals, axis=2)
            choose = (self.sides == 0) & (threat > 0)
            signs = np.where(np.abs(lateral) > .05, np.sign(lateral), 1)
            self.sides[choose] = signs[choose]
            steering = np.sum(pair_normals * (self.sides * threat)[..., None], axis=1) * speeds[:, None]
            away = np.divide(delta, distances[..., None], out=np.zeros_like(delta),
                             where=distances[..., None] > 1e-8)
            coincident = distances < 1e-8
            away[coincident] = np.broadcast_to(normals[:, None, :], away.shape)[coincident]
            pressure = np.maximum(0, 1 - distances / np.maximum(.01, comfort))
            np.fill_diagonal(pressure, 0)
            steering += np.sum(away * pressure[..., None], axis=1) * speeds[:, None]
            ahead = np.sum(-delta * units[:, None, :], axis=2) > 0
            slowing = np.max(np.where(ahead, threat * .2, 0), axis=1)
        obstacles = self._obstacles(frame)
        for i in range(self.count):
            if not movable[i] or speeds[i] <= 1e-9:
                steering[i] = 0
                continue
            for center, radius in obstacles:
                delta = self.positions[i] - center
                along = float(-delta @ units[i])
                lateral = float(delta @ normals[i])
                clearance = radius + self.radii[i] * .35
                reach = clearance + speeds[i] * 5
                if -clearance <= along <= reach and abs(lateral) < clearance:
                    side = math.copysign(1, lateral) if abs(lateral) > .03 else 1
                    influence = min(1.0, max(0.0, (reach - along) / max(.01, reach)))
                    steering[i] += normals[i] * side * speeds[i] * 1.6 * influence
                    slowing[i] = max(slowing[i], .1 * influence)
        steering *= strength
        # Restore the guide gently, without pulling directly into an encounter.
        desired = steering - self.offsets * .06
        lengths = np.linalg.norm(desired, axis=1)
        limit = speeds * 1.2
        desired *= np.minimum(1, np.divide(limit, lengths, out=np.ones_like(lengths),
                                          where=lengths > 1e-9))[:, None]
        blend = 1 - math.exp(-dt * .8)
        corrections = self.corrections + (desired - self.corrections) * blend
        previous_clock = self.clock[:self.automatic].copy()
        self.clock[:self.automatic] += dt * (1 - np.minimum(.3, slowing[:self.automatic] * strength))
        next_guides = self._guides(frame)[0]
        next_positions = next_guides.copy()
        next_offsets = self.offsets + corrections * dt
        motion_blend = 1 - math.exp(-dt / (self.params.anim_fps * .15))
        for i, agent in enumerate(self.agents):
            blocked = False
            if not movable[i]:
                next_offsets[i] = 0
                corrections[i] = 0
            elif i >= self.automatic:
                remaining = agent.spec.walk_end(agent.fps) - frame
                elapsed = frame - agent.spec.departure
                taper = min(1, max(0, min(remaining, elapsed) / 8))
                taper = taper * taper * (3 - 2 * taper)
                next_offsets[i] *= taper
            candidate = next_guides[i] + next_offsets[i]
            if movable[i] and strength > 0:
                if i < self.automatic:
                    velocity = (candidate - self.positions[i]) / dt
                    if np.linalg.norm(velocity - self.motion[i]) > 1e-9:
                        velocity = self.motion[i] + (velocity - self.motion[i]) * motion_blend
                        candidate = self.positions[i] + velocity * dt
                candidate = self._clear_obstacles(i, candidate, frame)
                next_offsets[i] = candidate - next_guides[i]
            active_obstacles = obstacles if movable[i] and strength > 0 else ()
            def allowed(point):
                return (self._allowed(i, self.positions[i], point, next_guides[i], active_obstacles)
                        and self._allowed(i, frame_start[i], point, next_guides[i], active_obstacles))

            if not allowed(candidate):
                # Follow a wall before advancing, never snap across its corner
                # by reducing the offset relative to the guide.
                start = self.positions[i]
                delta = candidate - start
                alternatives = (start + delta * (1, 0), start + delta * (0, 1),
                                *(start + delta * (0.5 ** n) for n in range(1, 11)),
                                start)
                accepted = next((point for point in alternatives
                                 if allowed(point)), None)
                clock_advance = (self.clock[i] - previous_clock[i]
                                 if i < self.automatic else 0)
                if accepted is None and i < self.automatic:
                    # Let a delayed walker catch up before its guide turns another corner.
                    self.clock[i] = previous_clock[i]
                    next_guides[i] = self._guide_pose(i, self.clock[i])
                    clock_advance = 0
                    accepted = next((point for point in alternatives if allowed(point)), None)
                if accepted is None:
                    if i >= self.automatic or active_obstacles:
                        raise ValueError("A pedestrian cannot avoid an obstacle inside the walkable space; widen the route or reduce dog clearance.")
                    blocked = True
                    accepted = start
                candidate = accepted
                if i < self.automatic and speeds[i] > 1e-9:
                    progress = float((candidate - start) @ units[i]) / (speeds[i] * dt)
                    fraction = float(np.clip(progress, 0, 1))
                    self.clock[i] -= clock_advance * (1 - fraction)
                    next_guides[i] = self._guide_pose(i, self.clock[i])
            if i < self.automatic:
                self.blocked_time[i] = self.blocked_time[i] + dt if blocked else 0
                if self.blocked_time[i] >= self.params.anim_fps and self.motion_warning is None:
                    self.motion_warning = (
                        f"An automatic pedestrian could not follow its route for at least "
                        f"one second by frame {math.ceil(frame) + 1}; adjust the scene.")
            next_positions[i] = candidate
            corrections[i] = (candidate - next_guides[i] - self.offsets[i]) / dt
            if i < self.automatic and speeds[i] > 1e-9:
                shift = float((candidate - next_guides[i]) @ units[i]) / speeds[i]
                shifted_guide = self._guide_pose(i, self.clock[i] + shift)
                rebase = np.asarray(shifted_guide) - next_guides[i]
                same_segment = np.linalg.norm(rebase - units[i] * shift * speeds[i]) < 1e-8
                if same_segment and self._allowed(
                        i, candidate, candidate, shifted_guide, active_obstacles):
                    # Rebasing route progress is not a steering impulse.
                    corrections[i] -= units[i] * float(corrections[i] @ units[i])
                    self.clock[i] += shift
                    next_guides[i] = shifted_guide
            next_offsets[i] = candidate - next_guides[i]
        movement = np.linalg.norm(next_positions - self.positions, axis=1)
        # A hidden loop wrap must not advance the gait by the teleport distance.
        movement = np.minimum(movement, speeds * dt * 2)
        self.travel += movement
        self.motion = (next_positions - self.positions) / dt
        wrapped = np.linalg.norm(self.motion, axis=1) > np.maximum(.01, speeds * 3)
        self.motion[wrapped] = velocities[wrapped]
        self.positions = next_positions
        self.offsets = next_offsets
        self.corrections = corrections
