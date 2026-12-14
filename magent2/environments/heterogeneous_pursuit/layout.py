"""Seeded placement. Weight maps use [x, y], like MAgent2 state()."""

import numpy as np

TYPES = (
    "ordinary",
    "exclusive_black",
    "exclusive_white",
    "heterogeneous_black",
    "heterogeneous_white",
)


def integer(value, minimum=0):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"Expected an integer >= {minimum}, got {value!r}")
    return int(value)


def weights(values, shape):
    array = np.array(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"Expected nonnegative finite weights of shape {shape}")
    return array


def normalize(array):
    total = array.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("At least one positive weight required")
    return array / total


def density(size, spec):
    """Combine optional Gaussian components, uniform background and a cell mask."""
    x, y = np.indices((size, size))
    result = np.ones_like(x, dtype=float)
    if "hotspots" in spec:
        result.fill(0)
        for cx, cy, sigma, mass in spec["hotspots"]:
            if sigma <= 0 or mass < 0:
                raise ValueError("Invalid hotspot width or mass")
            result += mass * normalize(
                np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
            )
        fraction = spec.get("uniform", 0)
        if not 0 <= fraction <= 1:
            raise ValueError("uniform must be a probability")
        result = (1 - fraction) * normalize(result) + fraction / result.size
    if "cells" in spec:
        result *= weights(spec["cells"], result.shape)
    result[[0, -1], :] = 0
    result[:, [0, -1]] = 0
    return normalize(result)


class Layout:
    """Compile each phase into arrival rates and conditional spatial weights.

    Sample a subtype, then a region for that subtype, then a free cell in
    that region. Live occupancy affects placement but never moves an evader.
    """

    def __init__(self, size, regions, specs, phases, rate, probabilities):
        self.size = size
        if regions is None:
            x, y = np.indices((size, size))
            regions = (x >= size // 2) + 2 * (y >= size // 2)
        self.regions = np.asarray(regions)
        labels = np.unique(self.regions)
        if (
            self.regions.shape != (size, size)
            or self.regions.dtype.kind not in "iu"
            or not np.array_equal(labels, np.arange(len(labels)))
        ):
            raise ValueError("regions must use consecutive labels starting at zero")
        self.n = len(labels)
        self.phases = []
        if not phases:
            phases = [dict(start=0)]
        for phase in phases:
            start = integer(phase["start"])
            if (not self.phases and start != 0) or (
                self.phases and start <= self.phases[-1][0]
            ):
                raise ValueError("Phases must start at zero and increase")
            config = {**specs, **phase.get("layouts", {})}
            if set(config) - set(TYPES):
                raise ValueError("Unknown target type")
            maps = []
            for kind in TYPES:
                spec = config.get(kind, {})
                grid = density(size, spec)
                if "regions" in spec:
                    masses = self.masses(grid)
                    desired = normalize(weights(spec["regions"], (self.n,)))
                    if ((masses == 0) & (desired > 0)).any():
                        raise ValueError("Positive region weight without allowed cells")
                    grid *= (desired / np.where(masses > 0, masses, 1))[self.regions]
                maps.append(grid)
            # Joint type/region rates. Conditional distributions for fixed counts
            # are also defined for a phase with no scheduled arrivals.
            spatial = np.stack([self.masses(m) for m in maps])
            probs = normalize(weights(phase.get("probabilities", probabilities), (5,)))
            intensity = phase.get("rate", rate)
            if not np.isfinite(intensity) or not 0 <= intensity <= 1e8:
                raise ValueError("Invalid arrival rate")
            joint = probs[:, None] * spatial
            if "rates" in phase:
                rates = weights(phase["rates"], (5, self.n))
                if rates.sum() > 1e8 or ((rates > 0) & (spatial == 0)).any():
                    raise ValueError(
                        "Invalid regional rates or no allowed landing cells"
                    )
                intensity = rates.sum()
                if intensity:
                    joint = normalize(rates)
            probs = joint.sum(axis=1)
            for i, p in enumerate(probs):
                if p:
                    spatial[i] = joint[i] / p
            self.phases.append((start, intensity, probs, spatial, maps))

    def masses(self, grid):
        return np.bincount(self.regions.ravel(), weights=grid.ravel(), minlength=self.n)

    def phase(self, step):
        return next(p for p in reversed(self.phases) if p[0] <= step)

    def place(self, step, requested, free, counts, strength, rng):
        """Correct deficits before each placement, without moving live targets."""
        _, _, _, spatial, maps = self.phase(step)
        for index, forced_region in requested:
            grid = maps[index] * free
            available = self.masses(grid) > 0
            p = spatial[index]
            if forced_region is not None:
                p = np.eye(1, self.n, forced_region)[0]
            if not (available * p).any():
                yield index, None
                continue
            current = counts[index]
            # Compare live counts to the desired distribution *after* adding
            # this evader. Update counts immediately for later arrivals.
            missing = np.maximum((current.sum() + 1) * p - current, 0) * available
            distribution = normalize(p * available)
            if missing.sum():
                distribution = (1 - strength) * distribution + strength * normalize(
                    missing
                )
            region = rng.choice(self.n, p=distribution)
            cell = rng.choice(
                grid.size, p=normalize(grid * (self.regions == region)).ravel()
            )
            pos = divmod(int(cell), self.size)
            free[pos] = False
            current[region] += 1
            yield index, pos
