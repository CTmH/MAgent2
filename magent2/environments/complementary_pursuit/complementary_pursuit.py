"""Complementary Pursuit: capture evaders with simultaneous A/B attacks.

Attacks target one of the 12 cells at Manhattan distance 1 or 2. Pursuers
have Discrete(29) actions: movement 0..4, mode A 5..16, mode B 17..28.
Targets are ordered by local dy, then dx, excluding the origin. Movement 2
is stay. Offsets use the same local coordinate frame as observations.
Walls block movement, but intermediate walls do not block attacks.

Each evader receives one damage event per step. Both modes present means
an effective attack; otherwise the hit is ineffective. Damage is resolved
before recovery and movement. Zero HP is lethal in this environment.
Rewards and capture HP are pools shared by that target's current attackers.
A critical attacker is one whose removal would make the attack ineffective.
Capture rewards and HP apply to both effective and ineffective captures.
A full-HP participant's unused share of HP is not redistributed.

Visible entities provide their own ID, action features and transition reward.
Pursuer action history uses five movement one-hot slots, two attack-mode slots,
and two local target offsets normalized as (offset + 2) / 4. All nine values
are in [0, 1]. Movement zeros the attack slots; attacks zero movement slots.
All groups use a common feature width, with zero padding before reward and
optional position fields. Observations and state use the same reward snapshot.
"""

import math
from numbers import Real

import numpy as np
from gymnasium.utils import EzPickle
from pettingzoo.utils.conversions import parallel_to_aec_wrapper

from magent2 import gridworld as gw
from magent2.environments._pursuit import EventAccess, Events, configure
from magent2.environments.magent_env import magent_parallel_env, make_env


def _get_config(
    map_size,
    minimap_mode,
    seed,
    settings,
    pursuer_view=4,
    evader_view=1,
    embedding_size=10,
):
    cfg = gw.Config()
    cfg.set(
        dict(
            map_width=map_size,
            map_height=map_size,
            minimap_mode=minimap_mode,
            embedding_size=embedding_size,
        )
    )
    if seed is not None:
        cfg.set({"seed": seed})
    evader = cfg.register_agent_type(
        "evader",
        dict(
            width=1,
            length=1,
            hp=settings["evader_hp"],
            speed=1,
            view_range=gw.CircleRange(evader_view),
            attack_range=gw.CircleRange(0),
            step_recover=settings["evader_step_recover"],
            step_reward=settings["evader_step_reward"],
            dead_penalty=settings["evader_dead_penalty"],
            attacked_penalty=settings["evader_attacked"],
            kill_reward=settings["kill_reward_pool"],
            kill_supply=settings["kill_hp_pool"],
        ),
    )
    pursuer = cfg.register_agent_type(
        "pursuer",
        dict(
            width=1,
            length=1,
            hp=settings["pursuer_hp"],
            speed=1,
            view_range=gw.CircleRange(pursuer_view),
            complementary_attack=True,
            damage=settings["effective_damage"],
            ineffective_damage=settings["ineffective_damage"],
            effective_attack_reward_pool=settings["effective_attack_reward_pool"],
            ineffective_attack_reward_pool=settings["ineffective_attack_reward_pool"],
            critical_contribution_reward_pool=settings[
                "critical_contribution_reward_pool"
            ],
            attack_penalty=settings["missed_attack_reward"],
            step_recover=settings["pursuer_step_recover"],
            step_reward=settings["pursuer_step_reward"],
            dead_penalty=settings["pursuer_dead_penalty"],
        ),
    )
    cfg.add_group(evader)
    cfg.add_group(pursuer)
    return cfg


class parallel_env(EventAccess, magent_parallel_env, EzPickle):
    """Create the environment; pool values and damage must be nonnegative.

    All numeric settings must be finite. HP must be positive and evader
    recovery nonnegative. Negative pursuer recovery models starvation.
    Unspecified actions default to stay; out-of-range actions raise ValueError.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "complementary_pursuit_v1",
        "render_fps": 5,
    }

    def __init__(
        self,
        map_size=45,
        max_cycles=300,
        minimap_mode=False,
        extra_features=False,
        render_mode=None,
        seed=None,
        num_threads=1,
        *,
        include_global_density=True,
        event_stats=False,
        critical_attack_reward_ratio=0.0,
        critical_kill_reward_ratio=0.0,
        effective_damage=10.0,
        ineffective_damage=0.2,
        effective_attack_reward_pool=0.2,
        ineffective_attack_reward_pool=0.02,
        critical_contribution_reward_pool=0.2,
        kill_reward_pool=1.0,
        kill_hp_pool=8.0,
        missed_attack_reward=0.0,
        pursuer_hp=10.0,
        evader_hp=5.0,
        pursuer_step_recover=-0.1,
        evader_step_recover=0.2,
        pursuer_step_reward=0.0,
        pursuer_dead_penalty=0.0,
        evader_step_reward=0.0,
        evader_dead_penalty=-1.0,
        evader_attacked=-0.1,
    ):
        if not isinstance(include_global_density, bool) or not isinstance(
            event_stats, bool
        ):
            raise ValueError("Expected boolean density and event flags")
        self.include_global_density = include_global_density
        self.event_stats = event_stats
        self.events = Events(0)
        for ratio in (critical_attack_reward_ratio, critical_kill_reward_ratio):
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, Real)
                or not 0 <= ratio <= 1
            ):
                raise ValueError("Critical reward ratios must be in [0, 1]")
        settings = dict(
            effective_damage=effective_damage,
            ineffective_damage=ineffective_damage,
            effective_attack_reward_pool=effective_attack_reward_pool,
            ineffective_attack_reward_pool=ineffective_attack_reward_pool,
            critical_contribution_reward_pool=critical_contribution_reward_pool,
            kill_reward_pool=kill_reward_pool,
            kill_hp_pool=kill_hp_pool,
            missed_attack_reward=missed_attack_reward,
            pursuer_hp=pursuer_hp,
            evader_hp=evader_hp,
            pursuer_step_recover=pursuer_step_recover,
            evader_step_recover=evader_step_recover,
            pursuer_step_reward=pursuer_step_reward,
            pursuer_dead_penalty=pursuer_dead_penalty,
            evader_step_reward=evader_step_reward,
            evader_dead_penalty=evader_dead_penalty,
            evader_attacked=evader_attacked,
        )
        for name, value in settings.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or abs(value) > np.finfo(np.float32).max
            ):
                raise ValueError(f"{name} must be a finite float32-compatible number")
            if (
                name.endswith("_pool")
                or name.endswith("_damage")
                or name == "evader_step_recover"
            ) and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            if name.endswith("_hp") and value < np.finfo(np.float32).tiny:
                raise ValueError(
                    f"{name} must be positive and representable as float32"
                )
        if isinstance(map_size, bool) or not isinstance(map_size, int) or map_size < 10:
            raise ValueError("map_size must be an integer >= 10")
        if (
            isinstance(max_cycles, bool)
            or not isinstance(max_cycles, int)
            or max_cycles < 1
        ):
            raise ValueError("max_cycles must be a positive integer")
        reward_values = [
            value
            for name, value in settings.items()
            if "reward" in name or "penalty" in name or name == "evader_attacked"
        ]
        reward_range = (
            sum(min(v, 0) for v in reward_values),
            sum(max(v, 0) for v in reward_values),
        )
        if max(abs(v) for v in reward_range) > np.finfo(np.float32).max:
            raise ValueError("combined rewards exceed the float32 range")
        if not getattr(gw._LIB, "env_complementary_pursuit_enabled", lambda: 0)():
            raise RuntimeError(
                "Rebuild MAgent2's native library to use Complementary Pursuit"
            )
        EzPickle.__init__(
            self,
            map_size,
            max_cycles,
            minimap_mode,
            extra_features,
            render_mode,
            seed,
            num_threads,
            include_global_density=include_global_density,
            event_stats=event_stats,
            critical_attack_reward_ratio=critical_attack_reward_ratio,
            critical_kill_reward_ratio=critical_kill_reward_ratio,
            **settings,
        )
        engine = gw.GridWorld(
            _get_config(
                map_size,
                minimap_mode,
                seed,
                settings,
                *getattr(self, "_view_config", ()),
            ),
            num_threads=num_threads,
        )
        if (
            event_stats
            or critical_attack_reward_ratio
            or critical_kill_reward_ratio
            or not include_global_density
            or hasattr(self, "_view_config")
        ):
            configure(
                engine,
                -1,
                [
                    critical_attack_reward_ratio,
                    critical_kill_reward_ratio,
                    include_global_density,
                ],
            )
        self.reward_range = reward_range
        super().__init__(
            engine,
            engine.get_handles(),
            ["evader", "pursuer"],
            map_size,
            max_cycles,
            reward_range,
            minimap_mode,
            extra_features,
            render_mode,
        )

    def reset(self, seed=None, return_info=False, options=None):
        self.events = Events(0)
        return super().reset(seed, return_info, options)

    def _compute_rewards(self, group_ids):
        # Native row indices still include this step's terminal entities.
        if self.event_stats:
            self.events = Events(self.frames)
            self.events.attacks(self.env, self.handles[1], self.possible_agents)
        return super()._compute_rewards(group_ids)

    def generate_map(self):
        evader, pursuer = self.env.get_handles()
        self.env.add_walls(method="random", n=self.map_size**2 * 0.04)
        self.env.add_agents(evader, method="random", n=self.map_size**2 * 0.05)
        self.env.add_agents(pursuer, method="random", n=self.map_size**2 * 0.01)

    def step(self, actions):
        # Validate before crossing the C boundary; missing actions mean stay.
        complete = {}
        for agent in self.agents:
            action = actions.get(agent, 2)
            if isinstance(action, (bool, np.bool_)) or not self.action_space(
                agent
            ).contains(action):
                raise ValueError(f"Invalid action for {agent}: {action!r}")
            complete[agent] = action
        transition = super().step(complete)
        if self.event_stats:
            for name, info in transition[-1].items():
                info["events"] = self.events.individual[name].copy()
        return transition


def raw_env(**kwargs):
    return parallel_to_aec_wrapper(parallel_env(**kwargs))


env = make_env(raw_env)
