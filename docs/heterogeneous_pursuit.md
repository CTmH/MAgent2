# Heterogeneous Pursuit v1

Pursuers must coordinate **when** to act, **which evader** to target and
**which mode** to use. Every pursuer can use both modes, A and B. A
pursuer's color determines which evaders it can mark. Some evaders also
require participation from the opposite color.

Build this version of MAgent2 from the repository root with
`python -m pip install .` using a C++ compiler with OpenMP support. Rebuild
the native library after changing the engine. The environment uses the
PettingZoo Parallel and AEC APIs.

## Run an episode

```python
from magent2.environments import heterogeneous_pursuit_v1 as hp

env = hp.parallel_env()
observations, infos = env.reset(seed=42)
captures = 0
while env.agents:
    actions = {name: env.action_space(name).sample() for name in env.agents}
    observations, rewards, terminated, truncated, infos = env.step(actions)
    captures += env.get_event_stats()["team"]["captures"]
env.close()
```

The example samples actions to demonstrate the API. Random actions rarely
produce simultaneous cooperation. Seeding the environment controls its
random processes. Seed action spaces separately for repeatable random actions.

- By default, only `pursuer_black_0`, `pursuer_white_0` and their teammates
  take external actions. Each color has its own zero-based numbering.
- With `control_evaders=True`, also supply actions for live `evader_0`,
  `evader_1`, etc. Names do not encode subtype. IDs are never reused within
  an episode. Read `env.agents` each step because agents can enter or leave.
  Missing parallel actions default to stay.
- For scripted evaders, choose `evader_policy="random"` (default),
  `"stationary"` or `"escape"`. Escape favors distance from the nearest
  visible pursuer. `move_probability=0.5` controls movement attempts.
  A chosen action can still be stay.
- For turn-by-turn input use `hp.env()`, iterate over `env.agent_iter()`,
  and pass `None` for a terminated or truncated agent. The environment
  resolves a joint step after the live agents have submitted their actions.

## Actions and capture rules

| Action | Who can use it | Meaning |
| --- | --- | --- |
| 0–4 | Both teams | North, west, stay, east, south |
| 5–16 | Pursuers | Mode A at offset indexed by action minus 5 |
| 17–28 | Pursuers | Mode B at offset indexed by action minus 17 |
| 29 | Pursuers | Mark one eligible evader automatically |

Coordinates increase eastward in x and southward in y. Both modes use these
relative offsets in the same order, at Manhattan distance one or two.

```text
                   (0,-2)
          (-1,-1)  (0,-1)  (1,-1)
(-2, 0)   (-1, 0)          (1, 0)   (2, 0)
          (-1, 1)  (0, 1)  (1, 1)
                   (0, 2)
```

Read from top to bottom and left to right. For example, actions 5 and 17
both target the cell two rows north of the acting pursuer.

| Evader subtype | Conditions for an effective hit in one step |
| --- | --- |
| `ordinary` | At least one A and one B on this evader |
| `exclusive_black`, `exclusive_white` | A and B plus an active mark of the named color |
| `heterogeneous_black`, `heterogeneous_white` | All of the above plus at least one attacker of the opposite color |

For example, a black pursuer can mark a `heterogeneous_black` evader.
On the next step, two white pursuers can complete the hit together using
A and B. Two black pursuers alone cannot. The marker can participate in
a later hit. No particular color is tied to A or B.

### Order of events

1. Use positions at the start of the step. Action 29 selects the nearest
   visible, unmarked evader requiring the marker's color within
   `mark_radius=3` (Manhattan distance). Break ties by increasing dy, then dx.
   Marking consumes the turn. Simultaneous markers can choose the same evader.
2. Resolve all hits on each evader together using **previously active**
   marks. An evader takes damage at most once per step. Invalid combinations
   deal zero damage. Zero HP means capture before recovery or movement.
3. Apply new marks to surviving evaders. A mark made at step t follows the
   evader and is active from t+1 through t+`mark_duration` (default 8).
   An active mark cannot be refreshed. After expiry the evader can be marked again.
4. Remove departed agents. A capture on the last lifetime step counts as
   a capture. Expiry alone earns no capture credit. New arrivals first act
   on the following step.

With `marking=False`, use only ordinary targets. Action 29 remains in the
action space and is disabled in `infos[agent]["action_mask"]`. The mask
does not reveal nearby evaders.

## Rewards

| Parameter | Default | Allocation |
| --- | ---: | --- |
| `mark_reward_pool` | 0.05 | Split immediately among simultaneous successful markers of one evader |
| `invalid_mark_reward` | 0 | Per unsuccessful mark attempt |
| `effective_attack_reward_pool` | 0.2 | Per effective hit |
| `critical_contribution_reward_pool` | 0.2 | Split equally among indispensable attackers on an effective hit |
| `kill_reward_pool` | 1.0 | Additional reward on capture |
| `kill_hp_pool` | 8.0 | HP restored on capture, shared equally and capped individually |

By default only the first mark on an evader pays. Set `reward_remark=True`
to reward valid renewals. `capture_prices` overrides the kill pool by family
or subtype, with the subtype taking precedence.

An attacker is **critical** if removing that one attacker would invalidate
the hit. Count an attacker only once even if they satisfy two unique
requirements. In an ordinary AAB hit only B is critical. In a heterogeneous
AAB hit the sole opposite-color attacker can also be critical.

Both pursuit environments accept `critical_attack_reward_ratio` and
`critical_kill_reward_ratio` in [0, 1], both zero by default. Each fraction
reserves part of its respective reward pool for critical attackers. Split
the rest equally among all attackers, including the critical ones. If no
one is critical, divide both full pools equally and omit the separate
critical-contribution bonus. These ratios never affect HP.

Default `effective_damage=10` exceeds `evader_hp=5`. To require several hits,
choose damage below initial HP and above `evader_step_recover` (0.2).
Pursuers start with `pursuer_hp=10` and `pursuer_step_recover=0`.
The environment accepts the step rewards, death penalties and missed
attack penalty of Complementary Pursuit. It requires zero
`ineffective_damage` and `ineffective_attack_reward_pool`.

## Population and placement

The default board is `map_size=21` with `black=3`, `white=3`,
`obstacle_density=0.02` and `max_cycles=100`. The border is reserved.
Finite episodes end when the last evader leaves. Continuous episodes can
remain empty between arrivals. Losing all pursuers ends either mode.
Reaching the time limit without termination truncates the episode.

Use the following subtype order for all vectors and matrix rows.

```text
ordinary, exclusive_black, exclusive_white, heterogeneous_black, heterogeneous_white
```

- **Fixed counts.** Set `counts` to five nonnegative integers. Their sum
  replaces `initial_count`. Subsequent arrivals replenish missing subtypes
  up to their individual counts.
- **Random assignment.** Otherwise draw `initial_count=10` evaders using
  `probabilities=(0.4, 0.15, 0.15, 0.15, 0.15)`. The same weights apply
  to arrivals unless a phase overrides them.
- **Scheduled demand.** Supply `phases` with strictly increasing `start`
  values in completed steps, beginning at zero. A phase can supply `rate`
  and `probabilities`, or a nonnegative `rates` matrix of shape (5, number
  of regions). The matrix sum sets the Poisson mean. Its relative entries
  set subtype and region weights when positive. A zero sum pauses arrivals.
  Omit fixed counts to let the schedule control subtype frequencies.

With `continuous=True` and `waves=None`, draw arrivals from a Poisson distribution
with mean `arrival_rate=0.5` unless overridden. Admit at most the number of
vacancies below `max_targets` (default initial population, at least one).
`evader_lifetime` accepts `None` (unlimited), a positive integer, an
inclusive pair of integers or a dictionary keyed by family or subtype.

### Spatial distribution

- `regions` is an integer array indexed by [x, y] with consecutive labels
  starting at zero. Default region order is northwest, northeast, southwest,
  southeast.
- `layouts` maps subtypes to spatial specifications. A phase can override
  individual specifications. Use `regions` for regional weights, `hotspots`
  for Gaussian components (x, y, standard deviation, mass), `uniform` for
  a uniform background fraction and `cells` for a map-sized weight or mask
  array. Without a layout, interior cells start with equal weight.
  `pursuer_layouts` takes one hotspot or cell specification per color or
  a list of specifications for individual members of that color.
- On each arrival, count live evaders of that subtype in each region.
  For desired regional fraction p, current total N and regional count n,
  the deficit is `max(0, (N + 1) * p - n)`. Mix normalized deficits with
  the planned distribution using `recovery_strength=0.8` as the deficit
  weight. Recompute after every placement. This corrects regional counts
  over time without moving live evaders. Within a region, sample a free
  cell from its spatial weights.
- With `strict_regions=True`, draw the requested region in advance and
  skip cross-region correction. Unplaceable arrivals are dropped and counted.
  Impossible initial placements raise an error.
- To specify a board directly, pass `options` to `reset()` with `walls`
  and `pursuers` as lists of (x, y) cells, black pursuers first, and
  `targets` as (x, y, subtype) rows with an optional fourth field for
  remaining mark duration. The target list must match the initial count.
  Use `walls=[]` to disable random obstacles.

### Scheduled waves

Use `waves` with `continuous=True` and an explicit `max_targets` (the limit on
live evaders) to schedule all arrivals, including the initial population.
This example requests two evaders after four joint steps. The first pursuer
stays at (8, 7), so the first evader appears at (8, 8).

```python
from magent2.environments import heterogeneous_pursuit_v1 as hp

schedule = [
    {
        "start": 4,
        "targets": [
            {
                "type": "heterogeneous_black",
                "positions": [(8, 7), (8, 8)],
                "lifetime": 6,
            },
            {"type": "ordinary", "positions": [(12, 7)]},
        ],
    }
]
env = hp.parallel_env(
    waves=[], continuous=True, max_targets=4, max_cycles=16,
    obstacle_density=0, evader_policy="stationary",
)
starts = [(8, 7), (5, 5), (6, 5), (11, 8), (12, 8), (13, 8)]
observations, infos = env.reset(
    seed=42, options={"pursuers": starts, "waves": schedule}
)
for _ in range(4):
    observations, rewards, terminated, truncated, infos = env.step(
        {name: 2 for name in env.agents}
    )
print(env.get_event_stats()["wave"])
env.close()
```

Pass `waves=schedule` at construction to reuse a schedule. A list in
`reset(options={"waves": ...})` replaces it for one episode. Omitting the
override restores the constructor schedule. An empty list enables wave
mode with no scheduled arrivals. Empty intervals do not end a continuous
episode, even after the final wave.

- **Timing.** Each wave has an integer `start` in `[0, max_cycles)` and a list
  of `targets`. Start times must strictly increase. Group simultaneous requests
  in one list. Step zero is the initial observation. Subsequent waves arrive
  after movement and departures, before the next observation. A target with
  start 4 and lifetime 6 can act on steps 5 through 10. Each AEC cycle counts
  as one joint step. No arrivals occur after termination or truncation.
- **Placement.** Use a `type` from the five subtypes above and one or more
  ordered `positions` as integer (x, y) pairs inside the border. With
  `marking=False`, use only `ordinary`. Requests are processed in list order.
  While capacity remains, the first cell free of walls, live agents and
  earlier reservations wins. Requests with no free candidate or no remaining
  capacity are skipped permanently. No cell is reserved before the scheduled
  step. Different policies can produce different placements on the same schedule.
- **Lifetime.** Omit `lifetime` to use `evader_lifetime` for the subtype.
  An explicit lifetime must be a positive integer at most the larger of
  `max_cycles` and the maximum configured `evader_lifetime`. This fixed bound
  normalizes remaining life throughout wave mode, including reset overrides.
  Skipped requests still draw inherited lifetimes to keep later draws aligned.
  Capture prices follow the existing family and subtype rules.
- **Compatibility.** Omit `initial_count` and `arrival_rate` or set them to
  zero. Wave mode rejects nonzero values, `counts`, `phases` and reset-time
  `targets`. The `walls` and `pursuers` options still apply. Regional weights
  do not redirect scheduled arrivals. With `waves=None` (the default), the
  original population settings apply and reset-time waves are unavailable.

## Observations and global state

Local observations are float32 arrays indexed by **[y, x, channel]**.
The default view radii are `pursuer_view=4` and `evader_view=3`. Only visible
entities contribute local attributes. Channel blocks appear in this order.

| Block | Width | Contents |
| --- | ---: | --- |
| Native grid | 5 or 7 | Wall, then presence and HP for each team, with one density channel per team in minimap mode |
| Entity attributes | 12 | Black, white, ordinary, exclusive, heterogeneous, needs black, needs white, marked black, marked white, remaining mark fraction, finite lifetime flag, remaining life divided by the configured lifetime bound (see Scheduled waves for wave mode) |
| Own mark, all pursuers | 1 | This visible target carries an active mark made by the observer |
| `extra_features=True` | 35 | 24 ID bits, 5 movement indicators, 2 mode indicators, 2 normalized offsets, mark indicator, previous reward |
| `minimap_mode=True` | 2 | Visible entities' x and y coordinates divided by map size |

The default pursuer observation has shape (9, 9, 18). With minimap mode
the shape is (9, 9, 22). Enabling both options gives (9, 9, 57).
The ownership channel is always present for pursuers, independent of
`extra_features`. It precedes the 35 optional extra features. With minimap mode off it is channel 17, otherwise
channel 19 (zero-based). It is 1 for each simultaneous marker observing the
target from the next action until expiry, and 0 for other observers. Preset
marks have no owner. The channel is absent from evader views and global state.
Models trained on the previous layout without ownership can drop this channel.

Both pursuit environments support
`include_global_density=False` to zero density channels and self highlights
while keeping minimap coordinates and tensor shape. The default is True.
With minimap mode off, neither density nor coordinates are present.

`env.state()` uses **[x, y, channel]**, evaders first, with no density or
coordinate channels. Treat the state and team events as privileged information
when training policies that must act on local observations.

## Event statistics

With `event_stats=True` (default here), `env.get_event_stats()` returns a
copy of the last completed transition's `step`, `team`, `by_type` and
`details`. In AEC read `env.unwrapped.get_event_stats()` once per joint
cycle. The counters reset each step, independently of reward weights.

- `effective_attacks`, `ineffective_attacks`, `captures` and `valid_marks`
  count target events. A missed action with no target is not a hit.
- `critical_contributions` counts indispensable participants.
  `attacks_with_critical` counts targets with at least one such participant.
- `first_marks`, `renewed_marks`, `mark_assisted_captures`, `expired_evaders`,
  `spawns` and `unplaced` track the mark and population lifecycle.
- `by_type` groups events by family. Details include target identity and,
  where applicable, participants, critical attackers and marker history.
  Required color codes are 0 (none), 1 (black) and 2 (white).
- `infos[agent]["events"]` counts individual participation. Summing it over
  agents can count one team event several times.

In wave mode the same snapshot includes a `wave` list for the current step,
empty when no requests were due. Read it immediately after reset for step zero.
Each entry has a `start`, zero-based `index` within the wave, `type`, resolved
`lifetime` (`None` for unlimited), `requested_position` (first candidate),
actual `position`, `target` name and `status`. Failed requests have no position
or name and consume no ID. Keep this diagnostic data out of policy inputs.

| Status | Result |
| --- | --- |
| `primary` | The first candidate was free. |
| `fallback` | A later candidate was used. |
| `blocked` | No listed cell was available. |
| `capacity` | The live limit was reached before checking cells. |

Step-zero requests leave transition counters at zero. On later steps,
`spawns` counts successful arrivals and `unplaced` counts blocked requests.
Read `capacity` failures separately from the wave list.
