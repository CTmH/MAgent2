"""Shared native pursuit configuration and per-step event counters."""

from collections import defaultdict
from copy import deepcopy

import numpy as np

from magent2 import gridworld as gw
from magent2.c_lib import as_float_c_array, as_int32_c_array

FIELDS = (
    "effective_attacks",
    "critical_contributions",
    "attacks_with_critical",
    "captures",
    "valid_marks",
    "first_marks",
    "renewed_marks",
    "mark_assisted_captures",
    "expired_evaders",
    "ineffective_attacks",
    "spawns",
    "unplaced",
)


def configure(engine, group, values, flags=None):
    """Pass group settings or per-agent data to the native step resolver.

    Per-agent rows must follow the current engine order, which can change
    when dead agents are removed. Never index them by an episode-wide ID.
    """
    setter = getattr(gw._LIB, "gridworld_pursuit_config", None)
    if setter is None:
        raise RuntimeError(
            "Rebuild the MAgent2 native library for pursuit configuration"
        )
    values = np.ascontiguousarray(values, dtype=np.float32)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite pursuit values")
    ptr = None
    if flags is not None:
        flags = np.ascontiguousarray(flags, dtype=np.int32)
        if flags.shape != (len(values), 4):
            raise ValueError("Expected one four-field record per agent")
        ptr = as_int32_c_array(flags)
    if setter(engine.game, group, len(values), ptr, as_float_c_array(values)):
        raise RuntimeError("Native pursuit population changed before step")


class Events:
    """Each target contributes once per event, even with multiple participants."""

    def __init__(self, step, kinds=("ordinary",)):
        self.data = dict(
            step=step,
            team=dict.fromkeys(FIELDS, 0),
            by_type={k: dict.fromkeys(FIELDS, 0) for k in kinds},
            details=[],
        )
        self.individual = defaultdict(
            lambda: dict.fromkeys(
                (
                    "effective_attacks",
                    "critical_contributions",
                    "captures",
                    "valid_marks",
                ),
                0,
            )
        )

    def record(self, kind, target, counts, **detail):
        for key, value in counts.items():
            self.data["team"][key] += value
            self.data["by_type"][kind][key] += value
        self.data["details"].append(
            dict(target=target, kind=kind, counts=counts, **detail)
        )

    def attacks(self, engine, handle, names, targets=None):
        # Read target ID, effectiveness, critical status and capture flag
        # before clear_dead() removes the participants from the native arrays.
        rows = np.empty((engine.get_num(handle), 4), dtype=np.int32)
        gw._LIB.env_get_info(
            engine.game, handle, b"pursuit_events", as_int32_c_array(rows)
        )
        hits = defaultdict(list)
        for uid, row in zip(engine.get_agent_id(handle), rows):
            if row[0] >= 0:
                hits[int(row[0])].append((names[uid], row))
        killed = set()
        for uid, participants in hits.items():
            _, effective, _, capture = map(int, participants[0][1])
            critical = []
            for name, row in participants:
                self.individual[name]["effective_attacks"] += effective
                self.individual[name]["captures"] += capture
                if row[2]:
                    critical.append(name)
                    self.individual[name]["critical_contributions"] += 1
            if capture:
                killed.add(uid)
            target = targets[uid] if targets is not None else None
            self.record(
                target.kind if target else "ordinary",
                names[uid],
                dict(
                    effective_attacks=effective,
                    ineffective_attacks=1 - effective,
                    critical_contributions=len(critical),
                    attacks_with_critical=int(bool(critical)),
                    captures=capture,
                    mark_assisted_captures=int(
                        bool(capture and target and target.color)
                    ),
                ),
                participants=[name for name, _ in participants],
                critical=critical,
                required_mark=target.color if target else 0,
                markers=target.markers if target else (),
                marked_at=target.marked_at if target else None,
            )
        return killed


class EventAccess:
    def get_event_stats(self):
        """Snapshot of the last completed joint transition, independent of rewards."""
        if not self.event_stats:
            raise RuntimeError("Enable event_stats to collect pursuit events")
        return deepcopy(self.events.data)
