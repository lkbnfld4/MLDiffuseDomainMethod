from collections import namedtuple
from functools import reduce

import numpy as np
from ddfem.geometry import SDF, Ball
from dune.ufl import Constant
from ufl import as_vector

DEFAULT_RADIUS = 2.0
DEFAULT_CENTER = as_vector([100.0, 100.0])


class MultiBall(SDF):
    def __init__(self, num_balls, epsilon=None, name="obstacles"):
        if num_balls < 1:
            raise ValueError(f"num_balls must be > 0 ({num_balls}).")
        self.num_balls = num_balls

        self.balls = []
        for i in range(num_balls):
            r = Constant(DEFAULT_RADIUS, name=f"r_{i}")
            c = Constant(DEFAULT_CENTER, name=f"c_{i}")
            self.balls.append(Ball(radius=r, center=c, name=f"ball_{i}"))

        self.union_sdf = reduce(lambda x, y: x | y, self.balls)
        self.sdf = self.union_sdf.invert()

        super().__init__(epsilon=epsilon, name=name, children=[self.union_sdf])

    def update(self, obstacles):
        assert len(obstacles) == self.num_balls

        for ball, (center, radius) in zip(self.balls, obstacles):
            ball.center.value = center
            ball.radius.value = radius


CircleObstacle = namedtuple("CircleObstacle", ["center", "radius"])


def sample_ball_geometries(
    n_samples,
    num_balls,
    radius_range,
    wall_margin,
    min_gap,
    lower,
    upper,
    seed=0,
    max_attempts_per_sample=2000,
):
    """sample nonoverlapping balls"""
    rng = np.random.default_rng(seed)
    samples = []

    x_max = upper[0] - wall_margin - radius_range[1]
    x_min = lower[0] + wall_margin + radius_range[1]
    y_min = lower[1] + wall_margin + radius_range[1]
    y_max = upper[1] - wall_margin - radius_range[1]
    if x_min >= x_max or y_min >= y_max:
        raise ValueError(
            f"radius {radius_range[1]} and wall_margin {wall_margin} does not fit"
        )

    for _ in range(n_samples):
        placed = []
        attempts = 0

        while len(placed) < num_balls:
            attempts += 1
            if attempts > max_attempts_per_sample:
                placed.clear()
                attempts = 0

            r = float(rng.uniform(radius_range[0], radius_range[1]))
            x_min = lower[0] + wall_margin + r
            x_max = upper[0] - wall_margin - r
            y_min = lower[1] + wall_margin + r
            y_max = upper[1] - wall_margin - r

            cx = float(rng.uniform(x_min, x_max))
            cy = float(rng.uniform(y_min, y_max))

            if all(
                np.hypot(cx - prev.center[0], cy - prev.center[1])
                >= (r + prev.radius + min_gap)
                for prev in placed
            ):
                placed.append(CircleObstacle(center=(cx, cy), radius=r))

        samples.append(placed)

    return samples
