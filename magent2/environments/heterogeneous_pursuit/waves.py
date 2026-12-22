"""Validation and ordered cell selection for scheduled pursuit arrivals."""

from dataclasses import dataclass

from .layout import TYPES, integer


@dataclass(frozen=True)
class WaveTarget:
    """One request. An omitted lifetime uses the environment's subtype rule."""

    subtype: str
    positions: tuple[tuple[int, int], ...]
    lifetime: int | None


def check_wave_options(options):
    """A scheduled episode has one source of evaders and fixed capacity."""
    if not options["continuous"]:
        raise ValueError("waves requires continuous=True")
    if options["max_targets"] is None:
        raise ValueError("waves requires an explicit max_targets")
    for field in ("counts", "phases"):
        if options[field] is not None:
            raise ValueError(f"waves cannot be combined with {field}")
    for field in ("initial_count", "arrival_rate"):
        if options[field] != 0:
            raise ValueError(f"With waves, omit {field} or set it to zero")


def _check_fields(entry, path, required, optional=()):
    if not isinstance(entry, dict):
        raise ValueError(f"{path} must be a dictionary")
    for field in required:
        if field not in entry:
            raise ValueError(f"{path}.{field} is required")
    for field in entry:
        if field not in required and field not in optional:
            raise ValueError(f"Unknown field {path}.{field}")


def _integer(value, path, minimum, maximum):
    try:
        number = integer(value, minimum)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if number > maximum:
        raise ValueError(f"{path} must be at most {maximum}")
    return number


def _target(entry, path, size, marking, life_scale):
    _check_fields(entry, path, ("type", "positions"), ("lifetime",))
    subtype = entry["type"]
    if not isinstance(subtype, str) or subtype not in TYPES:
        raise ValueError(f"{path}.type must be one of {TYPES}")
    if not marking and subtype != "ordinary":
        raise ValueError(f"{path}.type must be ordinary when marking is disabled")

    candidates = entry["positions"]
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError(f"{path}.positions must contain at least one cell")
    positions = []
    for index, pair in enumerate(candidates):
        field = f"{path}.positions[{index}]"
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{field} must be an (x, y) pair")
        x = _integer(pair[0], f"{field}[0]", 1, size - 2)
        y = _integer(pair[1], f"{field}[1]", 1, size - 2)
        positions.append((x, y))

    lifetime = None
    if "lifetime" in entry:
        lifetime = _integer(entry["lifetime"], f"{path}.lifetime", 1, life_scale)
    return WaveTarget(subtype, tuple(positions), lifetime)


def compile_waves(waves, *, size, max_cycles, marking, life_scale):
    """Validate a complete schedule before reset and index it by completed steps."""
    if not isinstance(waves, list):
        raise ValueError("waves must be a list")
    schedule = {}
    previous = -1
    for index, wave in enumerate(waves):
        path = f"waves[{index}]"
        _check_fields(wave, path, ("start", "targets"))
        start = _integer(wave["start"], f"{path}.start", 0, max_cycles - 1)
        if start <= previous:
            raise ValueError(f"{path}.start must be strictly greater than {previous}")
        previous = start
        if not isinstance(wave["targets"], list):
            raise ValueError(f"{path}.targets must be a list")
        schedule[start] = tuple(
            _target(entry, f"{path}.targets[{i}]", size, marking, life_scale)
            for i, entry in enumerate(wave["targets"])
        )
    return schedule


def place_wave(requests, free, available):
    """Reserve cells on a temporary [x, y] mask in request and candidate order."""
    for request in requests:
        if available == 0:
            yield request, "capacity", None
            continue
        for index, point in enumerate(request.positions):
            if free[point]:
                free[point] = False
                available -= 1
                yield request, "primary" if index == 0 else "fallback", point
                break
        else:
            yield request, "blocked", None
