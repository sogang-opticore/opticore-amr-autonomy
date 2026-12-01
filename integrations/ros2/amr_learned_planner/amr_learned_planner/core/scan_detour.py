"""Construct a bounded, scan-visible local path around an obstruction on a straight A* route."""
import math

import numpy as np

from amr_lite.planning.path_utils import path_state


def visible(coverage, bearing):
    angles, valid = coverage
    sector = np.cos(angles - bearing) >= math.cos(.35)
    return np.count_nonzero(sector) >= 12 and np.mean(valid[sector]) >= .90


def clearance(points, target):
    """Distance of the nearest measured return to the finite segment from the base."""
    length = float(np.linalg.norm(target))
    if not 0.0 < length <= 7.9:
        return 0.
    unit = np.asarray(target) / length
    t = np.clip(points @ unit, 0., length)
    return float(np.min(np.hypot(*(points - t[:, None] * unit).T), initial=8.))


class ScanDetour:
    def __init__(self):
        self.reset()

    def reset(self):
        self.origin = None
        self.last_face = None
        self.return_from = None
        self.blocked = False

    def select(self, now, robot, path, goal, points, coverage, allow_entry):
        """Select a flank, follow its visible edge, then verify a line back to the route."""
        if self.origin is None:
            if not allow_entry:
                return path
            state = path_state(path, robot, .8)
            start = np.asarray(state.projection)
            dx, dy = goal[0] - start[0], goal[1] - start[1]
            length = math.hypot(dx, dy)
            if length < 4.:
                return path
            axis = np.array([dx / length, dy / length])
            normal = np.array([-axis[1], axis[0]])
            remaining = np.asarray([state.projection, *path[state.segment_index + 1:]]) - start
            if (math.dist(path[-1], goal) > .12 or np.max(np.abs(remaining @ normal)) > .18
                    or np.min(np.diff(remaining @ axis), initial=0.) < -.02):
                return path
            heading = math.atan2(axis[1], axis[0]) - robot.theta
            if math.cos(heading) < .84:
                return path
            transform = np.array([[math.cos(heading), -math.sin(heading)],
                                  [math.sin(heading), math.cos(heading)]])
            # Matrix columns describe the forward and left path axes in base.
            local = points @ transform
            along, side = local.T
            left = axis[0] * (robot.y - start[1]) - axis[1] * (robot.x - start[0])
            physical_goal = math.dist((robot.x, robot.y), goal)
            groups = np.split(np.arange(len(points)), np.flatnonzero(np.hypot(*np.diff(points, axis=0).T) > .28) + 1)
            alternatives = []
            for group in groups:
                if len(group) < 8:
                    continue
                x, y = along[group], side[group]
                front, lo, hi = float(x.min()), float(y.min()), float(y.max())
                if (not 1.6 < front < min(7.4, physical_goal - 1.) or x.max() - front > .65
                        or not lo + left < -.38 < .38 < hi + left or hi - lo < 1.0):
                    continue
                for sign, edge in [(-1, lo), (1, hi)]:
                    offset = edge + sign * .72
                    if abs(offset + left) > 3.0:
                        continue
                    entry = transform @ [front - .85, offset]
                    flank = transform @ [front + .10, offset]
                    zone = (along >= front - 1.) & (along <= front + 1.)
                    side_gap = float(np.min(np.abs(side[zone] - offset), initial=8.))
                    gap = min(clearance(points, entry), clearance(points, flank), side_gap)
                    if gap < .46 or not visible(coverage, math.atan2(flank[1], flank[0])):
                        continue
                    alternatives.append((front, -min(gap, 1.), abs(offset), offset))
            if not alternatives:
                self.last_face = None
                return path
            front, _, _, offset = min(alternatives)
            position = np.array([robot.x, robot.y])
            normal = np.array([-axis[1], axis[0]])
            face = position + axis * front + normal * offset
            if self.last_face is None or np.linalg.norm(face - self.last_face[0]) > .22:
                self.last_face = face, now
                return path
            if now - self.last_face[1] < .60:
                return path
            self.origin, self.axis, self.normal = position, axis, normal
            self.front, self.offset = front, offset

        position = np.array([robot.x, robot.y])
        progress = float((position - self.origin) @ self.axis)
        goal_progress = float((np.asarray(goal) - self.origin) @ self.axis)
        # Rejoin the original line, accounting for the robot's lateral error
        # when the envelope was first acquired.
        rejoin_station = min(goal_progress, max(self.front + 3.5, progress + 2.8))
        rejoin = np.asarray(goal) - self.axis * (goal_progress - rejoin_station)
        c, s = math.cos(robot.theta), math.sin(robot.theta)
        base = np.array([[c, s], [-s, c]])
        toward = base @ (rejoin - position)
        if self.return_from is None and progress >= self.front + .45 and clearance(points, toward) >= .49:
            if visible(coverage, math.atan2(toward[1], toward[0])):
                self.return_from = tuple(position)
        if self.return_from is not None:
            # Once back on the original path, hand it back to route tracking.
            if abs(float((position - np.asarray(goal)) @ self.normal)) < .24 and progress > self.front + 1.:
                self.reset()
                return path
            route = [self.return_from, tuple(rejoin)]
        else:
            # Only the next section is driven. The forward edge is extended as
            # the flank comes into view; an occluded return route is never cut.
            advance = max(self.front + .9, progress + 2.0)
            shifted = self.origin + self.normal * self.offset
            route = [tuple(self.origin), tuple(shifted + self.axis * (self.front - .85)),
                     tuple(shifted + self.axis * advance)]
            if advance > goal_progress + 2.5:
                self.blocked = True
                return route
        if math.dist(route[-1], goal) > .01:
            route.append(tuple(goal))
        state = path_state(route, robot, 1.1)
        ahead = base @ (np.asarray(state.local_goal) - position)
        self.blocked = clearance(points, ahead) < .41 or not visible(coverage, math.atan2(ahead[1], ahead[0]))
        return route
