"""Run with PYTHONPATH=. python tests/test_heterogeneous_pursuit.py."""

import pickle
from itertools import product

import numpy as np
from pettingzoo.test import api_test, parallel_api_test

from magent2.environments import complementary_pursuit_v1 as cp
from magent2.environments import heterogeneous_pursuit_v1 as hp

OFFSETS = [
    (x, y) for y in range(-2, 3) for x in range(-2, 3) if 0 < abs(x) + abs(y) <= 2
]
P0, P1, P2 = "pursuer_black_0", "pursuer_black_1", "pursuer_white_0"
ATTACK = {
    P0: 5 + OFFSETS.index((0, 2)),
    P1: 17 + OFFSETS.index((2, 0)),
    P2: 5 + OFFSETS.index((-2, 0)),
}


def setup_scene(kind="heterogeneous_black", **kw):
    e = hp.parallel_env(black=2, white=1, initial_count=1, control_evaders=True, **kw)
    e.reset(
        seed=1,
        options=dict(
            walls=[], pursuers=[(7, 5), (5, 7), (9, 7)], targets=[(7, 7, kind)]
        ),
    )
    return e


def test_mark_credit():
    e = setup_scene(evader_lifetime=2, critical_attack_reward_ratio=0.6)
    obs, rewards, *_ = e.step({P0: 29, P1: 29, P2: 29})
    np.testing.assert_allclose(
        [rewards[P0], rewards[P1], rewards[P2]], [0.025, 0.025, 0]
    )
    assert e.get_event_stats()["team"]["valid_marks"] == 1
    _, rewards, terminated, _, infos = e.step(ATTACK)
    assert all(terminated.values())
    np.testing.assert_allclose(
        [rewards[P0], rewards[P1], rewards[P2]], [0.36, 0.52, 0.52], atol=1e-6
    )
    stats = e.get_event_stats()["team"]
    assert (
        stats["captures"]
        == stats["mark_assisted_captures"]
        == stats["effective_attacks"]
        == 1
    )
    assert stats["expired_evaders"] == 0 and stats["critical_contributions"] == 2
    assert infos[P0]["events"]["critical_contributions"] == 0
    e.close()


def test_own_active_mark():
    for mini, extra in product((False, True), repeat=2):
        idx = 19 if mini else 17
        e = setup_scene(extra_features=extra, minimap_mode=mini, mark_duration=2)
        assert e.state().shape[-1] == 17 + 35 * extra
        obs, rewards, *_ = e.step({P0: 29, P1: 29})
        assert obs[P0][6, 4, idx] == obs[P1][4, 6, idx] == 1
        assert not obs[P2][..., idx].any()
        assert obs["evader_0"].shape[-1] == idx + 35 * extra + 2 * mini
        assert obs[P0].shape[-1] == idx + 1 + 35 * extra + 2 * mini
        assert all(e.observation_space(k).contains(x) for k, x in obs.items())
        if extra:
            np.testing.assert_allclose(obs[P0][4, 4, -1 - 2 * mini], rewards[P0])
        obs = e.step({"evader_0": 4})[0]
        assert obs[P0][7, 4, idx] == 1 and obs[P0][6, 4, idx] == 0
        obs = e.step({})[0]
        assert not any(obs[a][..., idx].any() for a in (P0, P1, P2))
        obs = e.step({P1: 29})[0]
        assert obs[P1][5, 6, idx] == 1 and not obs[P0][..., idx].any()
        obs = e.reset(seed=82)[0]
        assert not any(obs[a][..., idx].any() for a in (P0, P1, P2))
        e.close()

    e = setup_scene(extra_features=True)
    e.step({P0: 29})
    for _ in range(3):
        obs = e.step({P0: 0})[0]
    assert not obs[P0][..., 17].any()
    assert e.step({P0: 4})[0][P0][8, 4, 17] == 1
    e.close()


def test_mark_timing():
    e = setup_scene(mark_duration=1)
    e.step({**ATTACK, P0: 29})
    assert e.get_event_stats()["team"]["effective_attacks"] == 0
    e.step({P0: ATTACK[P0], P1: ATTACK[P1]})
    assert e.get_event_stats()["team"]["captures"] == 0
    assert e.step({P0: 29})[1][P0] == 0
    assert e.get_event_stats()["team"]["renewed_marks"] == 1
    e.step({P1: ATTACK[P1], P2: ATTACK[P2]})
    assert e.get_event_stats()["team"]["captures"] == 1
    e.close()
    e = setup_scene(
        "exclusive_black",
        kill_reward_pool=0,
        effective_attack_reward_pool=0,
        critical_contribution_reward_pool=0,
    )
    e.step({P0: 29})
    result = e.step({P0: ATTACK[P0], P1: ATTACK[P1]})
    assert result[1][P0] == 0 and e.get_event_stats()["team"]["captures"] == 1
    e.close()


def test_dynamic():
    e = setup_scene(
        "ordinary",
        continuous=True,
        evader_lifetime=1,
        max_cycles=4,
        phases=[
            dict(start=0, rate=0),
            dict(start=2, rate=100, probabilities=[0, 0, 0, 1, 0]),
        ],
    )
    assert e.step({})[2]["evader_0"]
    assert e.get_event_stats()["team"]["expired_evaders"] == 1
    assert list(e.agents) == [P0, P1, P2]
    e.step({})
    assert "evader_1" in e.agents
    assert next(iter(e.targets.values())).life == 1
    e.step({})
    stats = e.get_event_stats()["team"]
    assert stats["spawns"] == stats["expired_evaders"] == 1 and not stats["captures"]
    assert "evader_2" in e.agents
    assert e.step({})[3][P0] and not e.agents
    e.reset(seed=3)
    assert not any(e.get_event_stats()["team"].values())
    e.close()


def test_density():
    for module, mini, extra in product((hp, cp), (False, True), (False, True)):
        snapshots = []
        for density in (None, True, False):
            args = {} if density is None else dict(include_global_density=density)
            env = module.parallel_env(
                map_size=21, minimap_mode=mini, extra_features=extra, **args
            )
            obs, _ = env.reset(seed=77)
            snapshots.append(obs)
            assert all(env.observation_space(a).contains(x) for a, x in obs.items())
            env.close()
        for a, value in snapshots[0].items():
            np.testing.assert_array_equal(value, snapshots[1][a])
            if mini:
                assert value[..., 3].any()
                value[..., [3, 6]] = 0
            np.testing.assert_array_equal(value, snapshots[2][a])
    e = setup_scene(minimap_mode=True, include_global_density=False)
    obs = e.step({})[0][P0]
    np.testing.assert_allclose(obs[4, 4, -2:], [7 / 21, 5 / 21])
    np.testing.assert_allclose(obs[6, 4, -2:], [7 / 21, 7 / 21])
    e.close()


def test_serialization_and_seeded_reset():
    for continuous in (False, True):
        original = hp.parallel_env(
            continuous=continuous,
            minimap_mode=True,
            extra_features=True,
            include_global_density=False,
        )
        serialized = pickle.dumps(original)
        original.close()
        env = pickle.loads(serialized)
        first = env.reset(seed=9)[0]
        again = env.reset(seed=9)[0]
        assert first[P0].shape == (9, 9, 57)
        for name in first:
            np.testing.assert_array_equal(first[name], again[name])
        assert env.state_space.contains(env.state())
        env.close()


def test_recovery_and_full_region():
    from magent2.environments.heterogeneous_pursuit.layout import Layout

    regions = np.zeros((12, 12), int)
    regions[6:] = 1
    layout = Layout(
        12, regions, {"ordinary": {"regions": [0.7, 0.3]}}, None, 1, [1, 0, 0, 0, 0]
    )
    rng = np.random.default_rng(7)

    def draw(strength, blocked=False):
        counts = np.zeros((5, 2), int)
        counts[0] = [2, 3]
        free = np.ones_like(regions, bool)
        if blocked:
            free[:6] = False
        _, pos = next(layout.place(1, [(0, None)], free, counts, strength, rng))
        return regions[pos]

    assert draw(1) == 0
    assert draw(1, True) == 1
    assert 0.02 < np.mean([draw(0.8) for _ in range(1000)]) < 0.1
    assert 0.24 < np.mean([draw(0) for _ in range(1000)]) < 0.36


def test_moving_targets_and_seed():
    env = hp.parallel_env(
        continuous=True,
        max_targets=14,
        control_evaders=False,
        evader_policy="escape",
        evader_lifetime=(1, 5),
        max_cycles=32,
        extra_features=True,
    )

    def rollout():
        env.reset(seed=7)
        trajectory = []
        while env.agents:
            before = len(env.targets)
            env.step({})
            step = env.get_event_stats()
            counts = step["team"]
            assert (
                len(env.targets)
                == before
                + counts["spawns"]
                - counts["captures"]
                - counts["expired_evaders"]
            )
            for key, total in counts.items():
                assert sum(x[key] for x in step["by_type"].values()) == total
            trajectory.append((env.state().tobytes(), step))
        return trajectory

    assert rollout() == rollout()
    env.close()


def test_apis():
    for dual in (True, False):
        kw = dict(
            continuous=True,
            extra_features=True,
            minimap_mode=True,
            evader_lifetime=2,
            control_evaders=dual,
            max_cycles=12,
        )
        parallel_api_test(hp.parallel_env(**kw), num_cycles=20)
        api_test(hp.env(**kw), num_cycles=20)


if __name__ == "__main__":
    for test in (
        test_mark_credit,
        test_mark_timing,
        test_own_active_mark,
        test_dynamic,
        test_density,
        test_serialization_and_seeded_reset,
        test_moving_targets_and_seed,
        test_recovery_and_full_region,
        test_apis,
    ):
        test()
        print(test.__name__, "PASS")
