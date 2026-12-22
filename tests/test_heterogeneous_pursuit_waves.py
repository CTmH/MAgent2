"""Scheduled arrivals in heterogeneous pursuit, including the AEC interface."""

import pickle

import numpy as np
import pytest
from pettingzoo.test import api_test, parallel_api_test

from magent2.environments import heterogeneous_pursuit_v1 as hp


BOARD = {"walls": [(3, 3)], "pursuers": [(7, 5), (5, 7), (9, 7)]}
BLACK, WHITE = "pursuer_black_0", "pursuer_white_0"


def target(*positions, kind="ordinary", **options):
    return dict(type=kind, positions=list(positions), **options)


def wave(start, *targets):
    return dict(start=start, targets=list(targets))


def settings(waves, **options):
    config = dict(
        black=2,
        white=1,
        max_cycles=6,
        continuous=True,
        max_targets=3,
        evader_policy="stationary",
        waves=waves,
    )
    config.update(options)
    return config


@pytest.fixture
def make_env():
    opened = []

    def create(waves, **options):
        env = hp.parallel_env(**settings(waves, **options))
        opened.append(env)
        return env

    yield create
    for env in opened:
        env.close()


@pytest.mark.parametrize(
    "options, field",
    [
        ({"initial_count": 10}, "initial_count"),
        ({"arrival_rate": 0.5}, "arrival_rate"),
        ({"counts": [0] * 5}, "counts"),
        ({"phases": [{"start": 0}]}, "phases"),
        ({"continuous": False}, "continuous"),
        ({"max_targets": None}, "max_targets"),
        ({"max_cycles": 2**24}, "capacity"),
    ],
)
def test_conflicting_population_settings(make_env, options, field):
    with pytest.raises(ValueError, match=field):
        make_env([], **options)


@pytest.mark.parametrize(
    "schedule, field",
    [
        ({}, "waves"),
        ([wave(True)], "waves[0].start"),
        ([wave(6)], "waves[0].start"),
        ([wave(2), wave(2)], "waves[1].start"),
        ([wave(2), wave(1)], "waves[1].start"),
        ([{"start": 0}], "waves[0].targets"),
        ([wave(1, target((2, 2), kind="missing"))], "targets[0].type"),
        ([wave(0, target())], "targets[0].positions"),
        ([wave(0, target((2, 2), (0, 3)))], "positions[1]"),
        ([wave(0, target((4, 20)))], "positions[0]"),
        ([wave(0, target((1.2, 5)))], "positions[0]"),
        ([wave(1, target((2, 2), lifetime=0))], "targets[0].lifetime"),
        ([wave(1, target((2, 2), lifetime=7))], "targets[0].lifetime"),
        ([wave(1, target((2, 2), price=8))], "targets[0].price"),
    ],
)
def test_schedule_validation(make_env, schedule, field):
    with pytest.raises(ValueError) as error:
        make_env(schedule)
    assert field in str(error.value)


def test_reset_is_local_and_validated_before_mutation(make_env):
    default = [wave(0, target((7, 7)))]
    env = make_env(default, marking=False, initial_count=0, arrival_rate=0)
    default.clear()
    env.reset(seed=9, options=BOARD)
    assert env.get_event_stats()["wave"][0]["position"] == (7, 7)
    before = env.state()
    invalid = [wave(2, target((6, 6), kind="exclusive_black"))]
    with pytest.raises(ValueError, match="marking"):
        env.reset(options={"waves": invalid})
    with pytest.raises(ValueError, match="targets"):
        env.reset(options={"targets": []})
    np.testing.assert_array_equal(before, env.state())

    override = [wave(1, target((6, 6)))]
    env.reset(options={**BOARD, "waves": override})
    override[0]["targets"][0]["positions"].clear()
    assert env.get_event_stats()["wave"] == []
    env.step({})
    assert env.get_event_stats()["wave"][0]["position"] == (6, 6)

    rebuilt = pickle.loads(pickle.dumps(env))
    try:
        for instance in (env, rebuilt):
            instance.reset(seed=9, options=BOARD)
            np.testing.assert_array_equal(before, instance.state())
            instance.reset(options={**BOARD, "waves": []})
            for _ in range(6):
                _, _, terminated, truncated, _ = instance.step({})
                assert not instance.targets
                assert instance.get_event_stats()["wave"] == []
            assert not any(terminated.values()) and all(truncated.values())
    finally:
        rebuilt.close()


def test_legacy_mode_keeps_explicit_mark_and_rejects_reset_schedule(make_env):
    env = make_env(None, initial_count=1, continuous=False)
    with pytest.raises(ValueError, match="waves"):
        env.reset(options={"waves": []})
    env.reset(options={**BOARD, "targets": [(7, 7, "exclusive_black", 2)]})
    assert "wave" not in env.get_event_stats()
    # The fourth value is the remaining mark duration, not the target lifetime.
    env.step({})
    env.step({})
    assert len(env.targets) == 1
    assert next(iter(env.targets.values())).ttl == 0


def test_ordered_reservations_and_event_accounting(make_env):
    env = make_env(
        [
            wave(0, target((3, 3), (7, 5), (7, 7), lifetime=2)),
            wave(
                1,
                target((7, 7), (5, 7)),
                target((6, 6)),
                target((6, 6), (8, 8), (6, 8)),
                target((8, 8), (6, 8)),
            ),
        ]
    )
    env.reset(seed=9, options=BOARD)
    initial = env.get_event_stats()
    assert not any(initial["team"].values())
    assert initial["wave"] == [
        dict(
            start=0,
            index=0,
            type="ordinary",
            lifetime=2,
            requested_position=(3, 3),
            position=(7, 7),
            target="evader_0",
            status="fallback",
        )
    ]
    env.step({})
    stats = env.get_event_stats()
    assert [r["status"] for r in stats["wave"]] == [
        "blocked",
        "primary",
        "fallback",
        "capacity",
    ]
    assert [r["target"] for r in stats["wave"]] == [None, "evader_1", "evader_2", None]
    assert stats["wave"][2]["position"] == (8, 8)
    assert stats["team"]["spawns"] == 2 and stats["team"]["unplaced"] == 1
    stats["wave"].clear()
    assert len(env.get_event_stats()["wave"]) == 4
    env.step({})
    assert env.get_event_stats()["wave"] == []
    assert len(env.targets) == 2  # No retry after a slot becomes free.


def test_last_hit_frees_cell_and_capacity_before_arrival(make_env):
    env = make_env(
        [
            wave(1, target((7, 7), kind="heterogeneous_black", lifetime=2)),
            wave(3, target((7, 7), lifetime=1)),
            wave(4, target((7, 7))),
        ],
        control_evaders=True,
        max_targets=1,
    )
    env.reset(seed=1, options=BOARD)
    assert "evader_0" not in env.agents
    env.step({})
    assert "evader_0" in env.agents
    env.step({BLACK: 29})
    assert env.get_event_stats()["team"]["valid_marks"] == 1
    # Both attack the cell (7, 7) from two cells away, in modes A and B.
    _, _, done, _, _ = env.step({"pursuer_black_1": 12, WHITE: 21})
    stats = env.get_event_stats()["team"]
    assert stats["captures"] == stats["spawns"] == 1
    assert stats["expired_evaders"] == 0
    assert done["evader_0"] and "evader_1" in env.agents
    env.step({})
    stats = env.get_event_stats()["team"]
    assert stats["expired_evaders"] == stats["spawns"] == 1
    assert "evader_2" in env.agents


def test_every_slot_can_turn_over_each_step(make_env):
    schedule = [wave(i, target((7, 7), lifetime=1)) for i in range(6)]
    env = make_env(schedule, max_targets=1, control_evaders=True)
    env.reset(options=BOARD)
    for i in range(6):
        name = f"evader_{i}"
        assert name in env.agents and name in env.possible_agents
        assert env.action_space(name).contains(2)
        _, _, done, truncated, _ = env.step({})
        assert done[name]
    assert truncated[BLACK] and not env.agents
    assert env.get_event_stats()["wave"] == []


def test_skips_do_not_shift_lifetime_draws(make_env):
    env = make_env([], evader_lifetime=(1, 100))
    draws = []
    for point in [(3, 3), (7, 7)]:
        schedule = [wave(0, target(point), target((8, 8)))]
        env.reset(seed=42, options={**BOARD, "waves": schedule})
        draws.append([r["lifetime"] for r in env.get_event_stats()["wave"]])
    assert draws[0] == draws[1]


def test_future_waves_and_diagnostics_do_not_affect_visible_history(make_env):
    def history(future, enabled):
        env = make_env(
            [wave(0, target((7, 7), lifetime=4)), wave(3, *future)],
            minimap_mode=True,
            extra_features=True,
            event_stats=enabled,
        )
        obs, infos = env.reset(seed=12, options=BOARD)
        assert obs[BLACK].shape == (9, 9, 57)
        assert env.state()[7, 7, 16] == np.float32(4 / 6)
        frames, diagnostics = [], []
        rewards, done, cut = {}, {}, {}
        for step in range(4):
            if enabled:
                diagnostics.append((env.get_event_stats(), infos))
            views = {name: view.tobytes() for name, view in obs.items()}
            masks = {name: env.action_mask(name).tobytes() for name in obs}
            frames.append((env.state().tobytes(), views, masks, rewards, done, cut))
            if step < 3:
                obs, rewards, done, cut, infos = env.step({})
        if not enabled:
            with pytest.raises(RuntimeError):
                env.get_event_stats()
        return frames, diagnostics

    first = [target((8, 7), lifetime=1)]
    other = [target((9, 6), lifetime=6), target((8, 6))]
    a, events_a = history(first, True)
    b, events_b = history(other, True)
    assert a[:3] == b[:3] and a[3] != b[3]
    assert events_a[:3] == events_b[:3]
    assert a == history(first, False)[0]


@pytest.mark.parametrize("dual", [False, True])
def test_wave_interfaces(dual):
    options = settings(
        [wave(1, target((7, 7), lifetime=1)), wave(3, target((6, 6)))],
        control_evaders=dual,
        obstacle_density=0,
    )
    parallel = hp.parallel_env(**options)
    try:
        # PettingZoo sets the parallel environment's max_cycles to num_cycles.
        parallel_api_test(parallel, num_cycles=options["max_cycles"])
        for factory in (hp.raw_env, hp.env):
            aec = factory(**options)
            try:
                api_test(aec, num_cycles=options["max_cycles"])
                parallel.reset(seed=4, options=BOARD)
                aec.reset(seed=4, options=BOARD)
                while parallel.agents:
                    for agent in parallel.agents:
                        assert aec.agent_selection == agent
                        aec.step(2)
                    obs, rewards, done, cut, infos = parallel.step({})
                    assert (rewards, done, cut, infos) == (
                        aec.rewards,
                        aec.terminations,
                        aec.truncations,
                        aec.infos,
                    )
                    for name, view in obs.items():
                        np.testing.assert_array_equal(view, aec.observe(name))
                    np.testing.assert_array_equal(parallel.state(), aec.state())
                    assert parallel.get_event_stats() == aec.unwrapped.get_event_stats()
                    while aec.agents and any(aec.last()[2:4]):
                        aec.step(None)
                assert not aec.agents
            finally:
                aec.close()
    finally:
        parallel.close()
