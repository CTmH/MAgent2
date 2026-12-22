"""Heterogeneous pursuit with a shared native A/B resolver and timed marks."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from gymnasium.spaces import Box, Discrete
from gymnasium.utils import EzPickle
from pettingzoo.utils.conversions import parallel_to_aec_wrapper

from magent2.environments._pursuit import Events, configure
from magent2.environments.complementary_pursuit import parallel_env as Complementary
from magent2.environments.magent_env import make_env

from .layout import TYPES, Layout, density, integer, normalize, weights
from .waves import check_wave_options, compile_waves, place_wave


# Distinguish omitted legacy defaults from explicitly requested random arrivals.
_UNSET = object()

# Semantic channels precede native ID/action/reward and optional coordinate fields.
CHANNELS = (
    "black",
    "white",
    "ordinary",
    "exclusive",
    "heterogeneous",
    "needs_black",
    "needs_white",
    "marked_black",
    "marked_white",
    "mark_remaining",
    "has_deadline",
    "life_remaining",
)
MOVES = ((0, -1), (-1, 0), (0, 0), (1, 0), (0, 1))


@dataclass
class Target:
    """Per-evader timers, indexed by native ID in the environment.

    life counts remaining actions (zero at spawn means unlimited). ttl counts
    steps with an active mark. Keep marked_at after expiry to distinguish
    first marks from renewals when assigning rewards.
    """

    index: int
    life: int = 0
    ttl: int = 0
    marked_at: int | None = None
    markers: tuple = ()

    @property
    def kind(self):
        return TYPES[self.index].split("_")[0]

    @property
    def color(self):
        return 0 if not self.index else 1 + (self.index - 1) % 2


def lifetimes(value):
    if value is None:
        return (0, 0)
    if isinstance(value, (list, tuple)):
        low, high = value
        return integer(low, 1), integer(high, low)
    return (integer(value, 1),) * 2


class parallel_env(Complementary):
    """A PettingZoo grid world with two complementary pursuit modes.

    Pursuers of either color can use A and B. Their color determines which
    evaders they can mark. A successful hit requires both modes on the same
    evader in the same step, plus any mark and partner the evader requires.

    Use continuous=True to allow new evaders to arrive after reset. Pass
    waves and max_targets to schedule all arrivals, including the initial
    population. Without waves, initial_count defaults to 10 and arrival_rate
    to 0.5. Check agents each step as controlled evaders can enter or leave.
    See docs/heterogeneous_pursuit.md for parameters and observation channels.
    """

    metadata = dict(Complementary.metadata, name="heterogeneous_pursuit_v1")

    def __init__(
        self,
        map_size=21,
        max_cycles=100,
        minimap_mode=False,
        extra_features=False,
        render_mode=None,
        seed=None,
        num_threads=1,
        *,
        black=3,
        white=3,
        obstacle_density=0.02,
        pursuer_layouts=None,
        pursuer_view=4,
        evader_view=3,
        control_evaders=False,
        evader_policy="random",
        move_probability=0.5,
        evader_lifetime=None,
        mark_radius=3,
        mark_duration=8,
        marking=True,
        mark_reward_pool=0.05,
        reward_remark=False,
        invalid_mark_reward=0.0,
        initial_count=_UNSET,
        counts=None,
        probabilities=(0.4, 0.15, 0.15, 0.15, 0.15),
        continuous=False,
        max_targets=None,
        arrival_rate=_UNSET,
        phases=None,
        waves=None,
        regions=None,
        layouts=None,
        recovery_strength=0.8,
        strict_regions=False,
        capture_prices=None,
        include_global_density=True,
        event_stats=True,
        **rewards,
    ):
        # Store resolved arguments in EzPickle. A reset override is never a
        # new constructor default, even if the caller later edits its list.
        if initial_count is _UNSET:
            initial_count = 10 if waves is None else 0
        if arrival_rate is _UNSET:
            arrival_rate = 0.5 if waves is None else 0.0
        args = locals().copy()
        for key in ("self", "__class__", "rewards", "waves"):
            args.pop(key, None)
        if waves is not None:
            check_wave_options(args)
        size = integer(map_size, 10)
        self.colors = {
            f"pursuer_{color}_{i}": j
            for j, (color, n) in enumerate((("black", black), ("white", white)), 1)
            for i in range(integer(n))
        }
        self.counts = None
        if counts is not None:
            if len(counts) != 5:
                raise ValueError("counts needs five entries")
            self.counts = np.array([integer(n) for n in counts])
            initial_count = int(self.counts.sum())
        self.initial = integer(initial_count)
        self.capacity = integer(
            max_targets if max_targets is not None else max(1, self.initial), 1
        )
        if (
            not self.colors
            or self.initial > self.capacity
            or (not continuous and not self.initial)
        ):
            raise ValueError("Invalid initial population or capacity")
        for v in (obstacle_density, move_probability, recovery_strength):
            if not 0 <= v <= 1:
                raise ValueError("Expected probability in [0,1]")
        if evader_policy not in ("stationary", "random", "escape"):
            raise ValueError("Unknown evader policy")
        if (
            not np.isfinite([mark_reward_pool, invalid_mark_reward]).all()
            or mark_reward_pool < 0
            or invalid_mark_reward > 0
        ):
            raise ValueError("Invalid mark reward or penalty")
        self.radius = integer(mark_radius, 1)
        self.duration = integer(mark_duration, 1)
        self.pview = integer(pursuer_view, 2)
        self.eview = integer(evader_view, 1)
        for flag in (
            control_evaders,
            continuous,
            marking,
            reward_remark,
            strict_regions,
        ):
            if not isinstance(flag, bool):
                raise ValueError("Expected boolean environment switches")
        if isinstance(evader_lifetime, dict) and set(evader_lifetime) - set(TYPES) - {
            "exclusive",
            "heterogeneous",
        }:
            raise ValueError("Unknown lifetime type")
        if capture_prices and set(capture_prices) - set(TYPES) - {
            "exclusive",
            "heterogeneous",
        }:
            raise ValueError("Unknown capture type")
        if pursuer_layouts and set(pursuer_layouts) - {"black", "white"}:
            raise ValueError("Unknown pursuer color")
        self.layout = Layout(
            size, regions, layouts or {}, phases, arrival_rate, probabilities
        )
        # A layout per color or per named member permits exact subgroup sizes.
        self.starts = []
        for color, count in (("black", black), ("white", white)):
            spec = (pursuer_layouts or {}).get(color, {})
            if isinstance(spec, list):
                if len(spec) != count:
                    raise ValueError("Expected one layout per member of this color")
                self.starts.extend(density(size, item) for item in spec)
            else:
                self.starts.extend([density(size, spec)] * count)
        self.options = args
        self.limits = []
        prices = capture_prices or {}
        for kind in TYPES:
            life = evader_lifetime
            if isinstance(life, dict):
                life = life.get(kind, life.get(kind.split("_")[0]))
            self.limits.append(lifetimes(life))
        self.life_scale = max(1, max(pair[1] for pair in self.limits))
        self._default_waves = None
        if waves is not None:
            # A future wave must not change normalized lifetimes visible now.
            self.life_scale = max(self.life_scale, integer(max_cycles, 1))
            self._default_waves = compile_waves(
                waves,
                size=size,
                max_cycles=max_cycles,
                marking=marking,
                life_scale=self.life_scale,
            )
        self._waves = self._default_waves
        self.prices = weights(
            [
                prices.get(
                    k, prices.get(k.split("_")[0], rewards.get("kill_reward_pool", 1.0))
                )
                for k in TYPES
            ],
            (5,),
        )
        rewards.setdefault("pursuer_step_recover", 0.0)
        rewards.setdefault("ineffective_damage", 0.0)
        rewards.setdefault("ineffective_attack_reward_pool", 0.0)
        if (
            rewards["ineffective_damage"]
            or rewards["ineffective_attack_reward_pool"]
            or rewards.get("missed_attack_reward", 0) > 0
        ):
            raise ValueError("Invalid cooperation cannot deal damage or earn points")
        if not marking and (self.counts is not None and self.counts[1:].any()):
            raise ValueError("Use ordinary targets when marking is disabled")
        # IDs never repeat within a rollout. Only allocate observations for live agents.
        # A reset override may fill every slot at step zero, even if the
        # constructor schedule has no initial targets.
        limit = (self.capacity if waves is not None else self.initial) + (
            self.capacity * (integer(max_cycles, 1) - 1) if continuous else 0
        )
        # Keep the feature width identical across small and large maps.
        self.bits = 24
        if (
            limit + len(self.colors) >= 2**self.bits
            or self.capacity + len(self.colors) > (size - 2) ** 2
        ):
            raise ValueError("Population exceeds board or episode ID capacity")
        self._view_config = (self.pview, self.eview, self.bits)
        super().__init__(
            map_size,
            max_cycles,
            minimap_mode,
            extra_features,
            render_mode,
            seed,
            num_threads,
            include_global_density=include_global_density,
            event_stats=event_stats,
            **rewards,
        )
        # Keep scheduled requests out of the public options dictionary.
        EzPickle.__init__(self, waves=deepcopy(waves), **args, **rewards)
        self.possible_agents = list(self.colors)
        if control_evaders:
            self.possible_agents.extend(f"evader_{i}" for i in range(limit))
        self.reward_range = (
            self.reward_range[0] + invalid_mark_reward,
            self.reward_range[1] + max(self.prices) + mark_reward_pool,
        )
        if max(map(abs, self.reward_range)) > np.finfo(np.float32).max:
            raise ValueError("Rewards overflow float32")
        self._spaces()
        self.agents = []
        self._seed = seed
        self.events = self._new_events()

    def _new_events(self):
        events = Events(self.frames, ("ordinary", "exclusive", "heterogeneous"))
        if self._waves is not None and self.event_stats:
            events.data["wave"] = []
        return events

    def generate_map(self):
        # The parent initializes the native grid. Dynamic identities are created
        # in reset, where explicit test layouts and the episode RNG are available.
        pass

    def action_mask(self, agent):
        """Mask disabled actions without exposing hidden targets or layout."""
        mask = np.ones(self.action_space(agent).n, dtype=np.int8)
        if agent in self.colors and not self.options["marking"]:
            mask[29] = 0
        return mask

    def _spaces(self):
        self.action_spaces = {}
        self.observation_spaces = {}
        self.tail = 2 * int(self.minimap_mode)
        self.features = (self.bits + 11) if self.extra_features else 0

        def space(shape, coords, own_mark=False):
            width = shape[2] + len(CHANNELS) + self.features + coords + int(own_mark)
            box = Box(
                0,
                2,
                shape=(*shape[:2], width),
                dtype=np.float32,
            )
            if self.extra_features:
                box.low[..., -1 - coords] = self.reward_range[0]
                box.high[..., -1 - coords] = self.reward_range[1]
            return box

        self.state_space = space((self.map_size, self.map_size, 5), 0)
        for group, h in enumerate(self.handles):
            obs = space(self.env.get_view_space(h), self.tail, bool(group))
            act = Discrete(30 if group else 5)
            for a in self.possible_agents:
                if (a in self.colors) == bool(group):
                    self.observation_spaces[a] = obs
                    self.action_spaces[a] = act

    def _positions(self, group):
        handle = self.handles[group]
        return dict(
            zip(
                map(int, self.env.get_agent_id(handle)),
                map(tuple, self.env.get_pos(handle)),
            )
        )

    def _free(self):
        free = self.terrain.copy()
        for group in (0, 1):
            pos = self.env.get_pos(self.handles[group])
            if len(pos):
                free[tuple(pos.T)] = False
        return free

    def _add(self, group, points):
        if not points:
            return []
        h = self.handles[group]
        before = self.env.get_num(h)
        self.env.add_agents(h, "custom", pos=points)
        if self.env.get_num(h) != before + len(points):
            raise RuntimeError("Native population mismatch")
        if not np.array_equal(self.env.get_pos(h)[-len(points) :], points):
            raise RuntimeError("Native placement rejected a reserved cell")
        return list(map(int, self.env.get_agent_id(h)[-len(points) :]))

    def reset(self, seed=None, options=None, return_info=False):
        """Reset the board and return observations and per-agent information.

        Optional walls, pursuers and targets use absolute (x, y) coordinates.
        Explicit placements must occupy distinct interior cells. In wave mode,
        options["waves"] replaces the schedule for this episode only.
        """
        options = options or {}
        # Validate the entire override before touching the board or its RNGs.
        schedule = self._default_waves
        if "waves" in options:
            if schedule is None:
                raise ValueError("Construct with waves=[] to override waves at reset")
            schedule = compile_waves(
                options["waves"],
                size=self.map_size,
                max_cycles=self.max_cycles,
                marking=self.options["marking"],
                life_scale=self.life_scale,
            )
        if schedule is not None and "targets" in options:
            raise ValueError("waves cannot be combined with reset targets")
        self._waves = schedule
        if seed is not None or not hasattr(self, "placement"):
            # Separate streams keep extra movement draws from changing arrivals.
            sequence = np.random.SeedSequence(seed if seed is not None else self._seed)
            self.arrivals, self.placement, self.motion, self.lifetime = map(
                np.random.default_rng, sequence.spawn(4)
            )
            self.seed(int(sequence.generate_state(1)[0]) % (2**31))
        self.env.reset()
        self.frames = self.serial = 0
        self.names = {}
        self.targets = {}
        self.last_marks = set()
        self.events = self._new_events()
        self.terrain = np.zeros((self.map_size, self.map_size), bool)
        self.terrain[1:-1, 1:-1] = True

        def reserve(point):
            x, y = point
            if not (
                0 <= integer(x) < self.map_size
                and 0 <= integer(y) < self.map_size
                and self.terrain[x, y]
            ):
                raise ValueError(f"Unavailable cell {point}")
            self.terrain[x, y] = False

        walls = options.get("walls")
        if walls is None:
            cells = np.argwhere(self.terrain)
            walls = self.placement.choice(
                cells, int(len(cells) * self.options["obstacle_density"]), replace=False
            ).tolist()
        for point in walls:
            reserve(point)

        self.env.add_walls("custom", pos=walls)
        walkable = self.terrain.copy()
        positions = options.get("pursuers")
        if positions is not None and len(positions) != len(self.colors):
            raise ValueError("Expected one position per pursuer")
        starts = []
        for i in range(len(self.colors)):
            if positions is None:
                cell = self.placement.choice(
                    self.terrain.size,
                    p=normalize(self.starts[i] * self.terrain).ravel(),
                )
                point = divmod(int(cell), self.map_size)
            else:
                point = positions[i]
            reserve(point)
            starts.append(point)
        self.names.update(zip(self._add(1, starts), self.colors))
        if "targets" in options:
            rows = options["targets"]
            if len(rows) != self.initial:
                raise ValueError("Explicit targets must match initial count")
            for row in rows:
                reserve(row[:2])
            self._spawn(rows)
        else:
            self._populate(initial=True)
        self.terrain = walkable
        self.team_sizes = [len(self.targets), len(self.colors)]
        self.agents = self._active()
        infos = {name: {} for name in self.agents}
        if not self.options["marking"]:
            for name, info in infos.items():
                info["action_mask"] = self.action_mask(name)
        return self._observe(), infos

    def _active(self):
        return [
            self.names[i]
            for g in (1, 0)
            if g or self.options["control_evaders"]
            for i in self.env.get_agent_id(self.handles[g])
        ]

    def _spawn(self, rows):
        points = []
        records = []
        for x, y, kind, *preset in rows:
            index = TYPES.index(kind)
            low, high = self.limits[index]
            target = Target(index, int(self.lifetime.integers(low, high + 1)))
            if index and not self.options["marking"]:
                raise ValueError("Colored target without marking")
            if preset:
                target.ttl = integer(preset[0], 1)
                if not index or target.ttl > self.duration:
                    raise ValueError("Invalid external mark")
                target.marked_at = self.frames
            points.append((x, y))
            records.append(target)
        self._register_targets(points, records)

    def _register_targets(self, points, records):
        """Register a batch once, in the order accepted by the native grid."""
        ids = self._add(0, points)
        for uid, target in zip(ids, records, strict=True):
            self.names[uid] = f"evader_{self.serial}"
            self.serial += 1
            self.targets[uid] = target
            if self.frames and self.event_stats:
                self.events.record(
                    target.kind,
                    self.names[uid],
                    dict(spawns=1),
                    required_mark=target.color,
                )
        return ids

    def _spawn_wave(self):
        """Admit scheduled requests after departures and before observation."""
        requests = self._waves.get(self.frames)
        if not requests:
            return
        points = []
        records = []
        admitted = []
        placements = place_wave(
            requests, self._free(), self.capacity - len(self.targets)
        )
        for index, (request, status, point) in enumerate(placements):
            subtype = TYPES.index(request.subtype)
            life = request.lifetime
            if life is None:
                # Draw for rejected requests too, so an occupied cell cannot
                # shift the lifetime draws of subsequent requests.
                low, high = self.limits[subtype]
                life = int(self.lifetime.integers(low, high + 1))
            if point is not None:
                points.append(point)
                records.append(Target(subtype, life))
            if not self.event_stats:
                continue
            detail = dict(
                start=self.frames,
                index=index,
                type=request.subtype,
                lifetime=life or None,
                requested_position=request.positions[0],
                position=point,
                target=None,
                status=status,
            )
            self.events.data["wave"].append(detail)
            if point is not None:
                admitted.append(detail)
            elif self.frames and status == "blocked":
                self.events.record(
                    request.subtype.split("_")[0],
                    None,
                    dict(unplaced=1),
                    required_type=request.subtype,
                )
        ids = self._register_targets(points, records)
        if self.event_stats:
            for detail, uid in zip(admitted, ids, strict=True):
                detail["target"] = self.names[uid]

    def _populate(self, initial=False):
        """Use exactly one source of targets, including during reset."""
        if self._waves is not None:
            self._spawn_wave()
            return
        _, rate, p, spatial, _ = self.layout.phase(self.frames)
        capacity = self.capacity - len(self.targets)
        n = self.initial if initial else min(capacity, int(self.arrivals.poisson(rate)))
        if not n:
            return
        counts = np.zeros((5, self.layout.n), int)
        for uid, pos in self._positions(0).items():
            counts[self.targets[uid].index, self.layout.regions[pos]] += 1
        if self.counts is not None:
            # Fixed counts replenish missing subtypes only. A larger capacity
            # alone cannot increase a subtype beyond its requested count.
            available = np.repeat(
                np.arange(5), np.maximum(0, self.counts - counts.sum(axis=1))
            )
            types = self.arrivals.permutation(available)[:n]
        elif not self.options["marking"]:
            types = np.zeros(n, dtype=int)
        else:
            types = self.arrivals.choice(5, size=n, p=p)
        requests = [
            (
                i,
                self.arrivals.choice(self.layout.n, p=spatial[i])
                if self.options["strict_regions"]
                else None,
            )
            for i in types
        ]
        rows = []
        for i, point in self.layout.place(
            self.frames,
            requests,
            self._free(),
            counts,
            self.options["recovery_strength"],
            self.placement,
        ):
            if point is None:
                if initial:
                    raise ValueError("No legal cell for initial target")
                if self.event_stats:
                    self.events.record(
                        TYPES[i].split("_")[0],
                        None,
                        dict(unplaced=1),
                        required_type=TYPES[i],
                    )
            else:
                rows.append((*point, TYPES[i]))
        self._spawn(rows)

    def state(self):
        """Global grid [x,y,channel] for training. Live rows are mapped by stable ID."""
        result = np.zeros(self.state_space.shape, dtype=np.float32)
        result[..., 0] = ~self.terrain
        for g, h in enumerate(self.handles):
            positions = self._positions(g)
            if not positions:
                continue
            hp, features = self.env.get_state_observation(h)
            for row, (uid, (x, y)) in enumerate(positions.items()):
                cell = result[x, y]
                cell[1 + 2 * g : 3 + 2 * g] = (1, hp[row])
                extra = cell[5:]
                if g:
                    extra[self.colors[self.names[uid]] - 1] = 1
                else:
                    target = self.targets[uid]
                    extra[2 + (target.index + 1) // 2] = 1
                    if target.color:
                        extra[4 + target.color] = 1
                        if target.ttl:
                            extra[6 + target.color] = 1
                            extra[9] = target.ttl / self.duration
                    extra[10:12] = (target.life > 0, target.life / self.life_scale)
                if self.extra_features:
                    out = extra[len(CHANNELS) :]
                    native = features[row]
                    length = len(native) - 1 - self.tail
                    out[:length] = native[:length]
                    out[-1] = native[length]
                    if uid in self.last_marks:
                        # Native stay is the movement placeholder.
                        out[self.bits + 2] = 0
                        out[-2] = 1
        return result

    def _observe(self):
        """Copy entity features into local views without exposing unseen cells."""
        result = {}
        grid = self.state()
        # A mark follows its target. Build a sparse per-observer list rather
        # than adding ownership to the shared state or leaking target IDs.
        own_marks = defaultdict(list)
        for target_id, point in self._positions(0).items():
            target = self.targets[target_id]
            if target.ttl > 0:
                for marker in target.markers:
                    own_marks[marker].append(point)
        for g, h in enumerate(self.handles):
            if not g and not self.options["control_evaders"]:
                continue
            positions = self._positions(g)
            if not positions:
                continue
            views, _ = self.env.get_observation(h)
            height, width, channels = views.shape[1:]
            dy, dx = np.indices((height, width))
            for (uid, (x, y)), view in zip(positions.items(), views):
                name = self.names[uid]
                obs = np.zeros(self.observation_spaces[name].shape, dtype=np.float32)
                obs[..., :channels] = view
                # Native presence channels enforce the circular visibility mask.
                visible = (view[..., 1] > 0) | (view[..., 1 + (channels - 1) // 2] > 0)
                xs = x + dx[visible] - width // 2
                ys = y + dy[visible] - height // 2
                end = channels + len(CHANNELS)
                obs[visible, channels:end] = grid[xs, ys, 5 : 5 + len(CHANNELS)]
                if g:
                    for tx, ty in own_marks.get(name, ()):
                        u, v = tx - x + width // 2, ty - y + height // 2
                        if 0 <= u < width and 0 <= v < height and visible[v, u]:
                            obs[v, u, end] = 1
                    end += 1
                if self.extra_features:
                    obs[visible, end : end + self.features] = grid[
                        xs, ys, 5 + len(CHANNELS) :
                    ]
                if self.minimap_mode:
                    obs[visible, -2] = xs / self.map_size
                    obs[visible, -1] = ys / self.map_size
                result[name] = obs
        return result

    def _policy(self, pos, pursuers, occupied):
        policy = self.options["evader_policy"]
        if (
            policy == "stationary"
            or self.motion.random() >= self.options["move_probability"]
        ):
            return 2
        x, y = pos
        nearby = [
            (px, py)
            for px, py in pursuers
            if (px - x) ** 2 + (py - y) ** 2 <= self.eview**2
        ]
        scores = {}
        for action, (dx, dy) in enumerate(MOVES):
            point = (x + dx, y + dy)
            if self.terrain[point] and (action == 2 or point not in occupied):
                scores[action] = (
                    min(
                        (
                            (px - point[0]) ** 2 + (py - point[1]) ** 2
                            for px, py in nearby
                        ),
                        default=0,
                    )
                    if policy == "escape"
                    else 0
                )
        best = max(scores.values())
        return int(self.motion.choice([a for a, s in scores.items() if s == best]))

    def _prepare(self, actions, pursuers, prey):
        # Resolve marks on the pre-action snapshot. Native attacks still see only
        # the previous marks, even if the new mark is in range this step.
        pending = defaultdict(list)
        flags = np.zeros((len(pursuers), 4), np.int32)
        bonus = np.zeros(len(pursuers), np.float32)
        self.last_marks = set()
        for row, (uid, (x, y)) in enumerate(pursuers.items()):
            name = self.names[uid]
            flags[row, 0] = color = self.colors[name]
            if actions[name] != 29:
                continue
            self.last_marks.add(uid)
            # Marking consumes the turn. Send stay to the movement engine
            # and restore the mark indicator in the observation features.
            actions[name] = 2
            candidates = []
            if self.options["marking"]:
                for key, (tx, ty) in prey.items():
                    target = self.targets[key]
                    dx, dy = tx - x, ty - y
                    distance = abs(dx) + abs(dy)
                    if (
                        target.color == color
                        and not target.ttl
                        and distance <= self.radius
                        and dx * dx + dy * dy <= self.pview**2
                    ):
                        candidates.append((distance, dy, dx, key))
            if candidates:
                pending[min(candidates)[-1]].append((row, name))
            else:
                bonus[row] = self.options["invalid_mark_reward"]
        for key, markers in pending.items():
            if self.targets[key].marked_at is None or self.options["reward_remark"]:
                for row, _ in markers:
                    bonus[row] = self.options["mark_reward_pool"] / len(markers)
        configure(self.env, 1, bonus, flags)
        if prey:
            # Native target flags encode the required color, existing mark,
            # partner requirement and whether this is the last eligible step.
            rows = [self.targets[k] for k in prey]
            configure(
                self.env,
                0,
                [self.prices[t.index] for t in rows],
                [(t.color, t.ttl > 0, t.index >= 3, t.life == 1) for t in rows],
            )
        return pending

    def step(self, actions):
        """Advance one simultaneous turn. Missing actions default to stay.

        The native engine resolves hits before movement. Commit new marks
        afterwards, remove departed agents, then admit any new evaders.
        """
        if not self.agents:
            return {}, {}, {}, {}, {}
        previous = self.agents[:]
        commands = {name: actions.get(name, 2) for name in previous}
        for name, a in commands.items():
            if isinstance(a, (bool, np.bool_)) or not self.action_space(name).contains(
                a
            ):
                raise ValueError(f"Invalid action for {name}: {a}")
        hunters = self._positions(1)
        prey = self._positions(0)
        if not self.options["control_evaders"]:
            occupied = set(hunters.values()) | set(prey.values())
            for uid, pos in prey.items():
                commands[self.names[uid]] = self._policy(
                    pos, hunters.values(), occupied
                )
        pending = self._prepare(commands, hunters, prey)
        for h, positions in zip(self.handles, (prey, hunters)):
            self.env.set_action(
                h, np.array([commands[self.names[i]] for i in positions], np.int32)
            )
        self.env.step()
        self.frames += 1
        self.events = self._new_events()
        rewards = {}
        dead = set()
        for h, positions in zip(self.handles, (prey, hunters)):
            for uid, alive, reward in zip(
                positions, self.env.get_alive(h), self.env.get_reward(h)
            ):
                rewards[self.names[uid]] = float(reward)
                if not alive:
                    dead.add(uid)
        killed = (
            self.events.attacks(self.env, self.handles[1], self.names, self.targets)
            if self.event_stats
            else set()
        )
        # Decrement old timers before assigning new ones so the full mark
        # duration is available starting with the next joint action.
        for uid, t in self.targets.items():
            t.life = max(0, t.life - 1)
            t.ttl = max(0, t.ttl - 1)
            if uid in pending:
                first = t.marked_at is None
                t.markers = tuple(name for _, name in pending[uid])
                t.marked_at = self.frames
                t.ttl = self.duration
                if self.event_stats:
                    self.events.record(
                        t.kind,
                        self.names[uid],
                        dict(
                            valid_marks=1,
                            first_marks=int(first),
                            renewed_marks=int(not first),
                        ),
                        markers=t.markers,
                        required_mark=t.color,
                        marked_at=t.marked_at,
                    )
                    for name in t.markers:
                        self.events.individual[name]["valid_marks"] += 1
            if self.event_stats and uid in dead and uid not in killed:
                self.events.record(
                    t.kind,
                    self.names[uid],
                    dict(expired_evaders=1),
                    required_mark=t.color,
                )
        self.env.clear_dead()
        departed = {self.names.pop(i) for i in dead}
        for uid in dead:
            self.targets.pop(uid, None)
        # A temporarily empty target group does not end a continuous episode.
        done = not self.env.get_num(self.handles[1]) or (
            not self.targets and not self.options["continuous"]
        )
        limit = self.frames >= self.max_cycles
        if not done and not limit and self.options["continuous"]:
            self._populate()
        self.team_sizes = [self.env.get_num(h) for h in self.handles]
        self.agents = [] if done or limit else self._active()
        observations = self._observe()
        for name in departed.intersection(previous):
            observations[name] = np.zeros(
                self.observation_space(name).shape, dtype=np.float32
            )
        names = list(observations)
        infos = {
            name: (
                {"events": self.events.individual[name].copy()}
                if self.event_stats
                else {}
            )
            for name in names
        }
        if not self.options["marking"]:
            for name, info in infos.items():
                info["action_mask"] = self.action_mask(name)
        if self.render_mode == "human":
            self.render()
        return (
            observations,
            {a: rewards.get(a, 0.0) for a in names},
            {a: bool(done or a in departed) for a in names},
            {a: bool(limit and not done and a not in departed) for a in names},
            infos,
        )


def raw_env(**kwargs):
    return parallel_to_aec_wrapper(parallel_env(**kwargs))


env = make_env(raw_env)
