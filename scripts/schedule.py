"""Order is independent of world size. A step never spans two selection bands."""
from dataclasses import dataclass
from math import ceil, cos, pi
import numpy as np


@dataclass
class Schedule:
    ends: tuple
    global_batch: int
    seed: int = 42

    def __post_init__(self):
        if len(self.ends) != 3 or min(self.global_batch, self.seed + 1) < 1:
            raise ValueError("Need three cumulative counts, a positive global batch and a nonnegative seed")
        lengths = np.diff((0, *self.ends)).tolist()
        self.steps = ceil(max(lengths) / self.global_batch)
        if min(lengths) < self.steps or self.steps == 0:
            raise ValueError("These counts and batch size cannot give three equal nonempty step ranges")
        self.total = 3 * self.steps
        self.orders = []
        start = 0
        for i, end in enumerate(self.ends):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, i])))
            self.orders.append(start + rng.permutation(end - start))
            start = end

    def batch(self, step):
        """Zero-based step. Balance remainders without padding a batch or dropping rows."""
        if not 0 <= step < self.total:
            raise IndexError(step)
        band, j = divmod(step, self.steps)
        order = self.orders[band]
        size, extra = divmod(len(order), self.steps)
        first = j * size + min(j, extra)
        return order[first:first + size + int(j < extra)]

    def milestones(self):
        return {self.steps * n: 10 * n for n in (1, 2, 3)}

    def lr(self, step, peak):
        warm = max(1, ceil(0.03 * self.total))
        if step < warm:
            return peak * (step + 1) / warm
        return peak * (1 + cos(pi * (step - warm) / (self.total - warm))) / 2
