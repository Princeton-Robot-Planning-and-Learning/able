"""Tests for belief_updaters/range_of_motion.py."""

import dataclasses

import numpy as np
import pytest
from pybullet_helpers.geometry import SE2Pose

from able.belief_updaters.range_of_motion import RangeOfMotionBeliefUpdater
from able.beliefs.range_of_motion import RangeOfMotionBelief
from able.envs.limb.human import RangeOfMotionPrior, get_variant
from able.envs.limb.model import LimbState
from able.envs.limb.person import PersonModel
from able.envs.limb.query import LimbQuery, QueryModel, QueryOutcome
from able.envs.limb.sim import CoupledState
from able.structs import QueryResponse

VARIANT = get_variant("human-left-arm")
MAGNITUDES = VARIANT.default_magnitudes
MODEL = QueryModel()


def _prior() -> RangeOfMotionBelief:
    prior = RangeOfMotionPrior()
    return RangeOfMotionBelief.from_prior(
        prior.mean, prior.stddev, prior.low, prior.high, 3
    )


def _state(max_reach, signalled=(None, None, None), resistance=()) -> LimbState:
    coupled = CoupledState(SE2Pose(0.0, 0.0, 0.0), (), (), (0.0,) * 6, (), None)
    return LimbState(
        coupled,
        np.zeros(6),
        tuple(max_reach),
        tuple(signalled),
        (),
        resistance=tuple(resistance),
    )


def _response(motion, answer, reached_target=False, settled=True, peak=0.5):
    outcome = QueryOutcome(motion, 2.0, answer, reached_target, 4.0, settled, peak)
    return QueryResponse(LimbQuery(motion, 2.0), outcome)


def test_update_from_queries():
    """Tests that settled answers measure, reaching the target raises the floor
    (under the old mean_short_fall rule), and other answers show nothing."""
    updater = RangeOfMotionBeliefUpdater(VARIANT, MODEL, reach_update="mean_short_fall")
    belief = _prior()
    after = updater.update_from_queries(belief, [_response(0, 0.8 * MAGNITUDES[0])])
    assert after.stddev[0] < belief.stddev[0]
    assert np.array_equal(after.stddev[1:], belief.stddev[1:])
    expected = (0.8 * MAGNITUDES[0] + MODEL.short_fall) / MAGNITUDES[0]
    exact = RangeOfMotionBeliefUpdater(VARIANT, QueryModel(short_fall_stddev=1e-6))
    exact_after = exact.update_from_queries(belief, [_response(0, 0.8 * MAGNITUDES[0])])
    assert exact_after.mean[0] == pytest.approx(expected, abs=1e-6)

    censored = updater.update_from_queries(
        belief, [_response(1, MAGNITUDES[1], reached_target=True)]
    )
    assert censored.lower[1] == pytest.approx(1.0 + MODEL.short_fall / MAGNITUDES[1])
    assert np.array_equal(censored.mean, belief.mean)

    ignored = [
        _response(0, 0.8 * MAGNITUDES[0], settled=False),
        _response(0, 0.8 * MAGNITUDES[0], peak=MODEL.max_velocity),
    ]
    assert updater.update_from_queries(belief, ignored) == belief


def test_update_from_transition():
    """Tests that reach raises the floor and a signal measures the limit once."""
    updater = RangeOfMotionBeliefUpdater(VARIANT, QueryModel(short_fall_stddev=1e-6))
    belief = _prior()
    start = _state([0.2, 0.0, 0.0])
    inside = _state([0.75, 0.0, 0.0])
    after = updater.update_from_transition(belief, start, np.zeros(7), inside)
    assert after.lower[0] == pytest.approx(0.75)
    assert np.array_equal(after.mean, belief.mean)
    # Reaching the same angle again changes nothing.
    again = _state([0.7505, 0.0, 0.0])
    assert updater.update_from_transition(after, inside, np.zeros(7), again) == after

    signalled = _state([0.82, 0.0, 0.0], (0.81 * MAGNITUDES[0], None, None))
    crossed = updater.update_from_transition(belief, start, np.zeros(7), signalled)
    assert crossed.mean[0] == pytest.approx(0.81, abs=1e-3)
    assert crossed.stddev[0] < 1e-3
    assert np.array_equal(crossed.floor, belief.floor)
    # A signal that was already seen is not counted again.
    later = updater.update_from_transition(crossed, signalled, np.zeros(7), signalled)
    assert later == crossed


def test_random_motion_never_excludes_the_person():
    """Tests that floors from motion inside the person's range stay below it."""
    updater = RangeOfMotionBeliefUpdater(VARIANT, MODEL)
    theta = np.array([0.85, 1.05, 0.95])
    rng = np.random.default_rng(0)
    belief = _prior()
    state = _state([0.0, 0.0, 0.0])
    for _ in range(100):
        reach = np.maximum(state.max_reach, rng.uniform(0.0, theta))
        next_state = _state(reach)
        belief = updater.update_from_transition(belief, state, np.zeros(7), next_state)
        state = next_state
    assert np.all(belief.lower <= theta)
    assert np.all(belief.lower > RangeOfMotionPrior().low)


def test_update_from_resistance():
    """Tests that a task's farthest resistance counts once, when it ends: little
    resistance raises the floor to where the band could start, more measures the
    limit, unless the belief finds the angle unlikely to be inside the band."""
    person = PersonModel(band_width=0.15, band_stiffness=30.0)
    updater = RangeOfMotionBeliefUpdater(VARIANT, MODEL, person, torque_noise=1.0)
    belief = _prior()
    magnitude = MAGNITUDES[0]
    start = _state([0.0] * 3, resistance=(None,) * 3)

    def moved(angle, torque, speed=0.0, reached=True):
        state = _state([0.0] * 3, resistance=((angle, torque, speed), None, None))
        return dataclasses.replace(state, reached=reached)

    quiet = moved(0.75 * magnitude, 0.5, reached=False)
    assert updater.update_from_transition(belief, start, np.zeros(7), quiet) == belief
    floored = updater.update_from_transition(
        belief, quiet, np.zeros(7), moved(0.75 * magnitude, 0.5)
    )
    expected = (0.75 * magnitude + 0.15 - 2.5 / 30.0) / magnitude
    assert floored.lower[0] == pytest.approx(expected)
    assert np.array_equal(floored.mean, belief.mean)
    # Moving away, the band's damping could hide resistance, so the floor is lower.
    leaving = updater.update_from_transition(
        belief, start, np.zeros(7), moved(0.75 * magnitude, 0.5, -1.0)
    )
    assert leaving.lower[0] == pytest.approx(expected - 1.0 / 30.0 / magnitude)
    done = moved(0.75 * magnitude, 0.5)
    assert updater.update_from_transition(floored, done, np.zeros(7), done) == floored

    measured = updater.update_from_transition(
        floored, start, np.zeros(7), moved(0.8 * magnitude, 3.0)
    )
    once = floored.with_measurement(
        0, (0.8 * magnitude + 0.05) / magnitude, 1.0 / 30.0 / magnitude
    )
    assert measured == once
    # Far below where the belief puts the limit, the same torque is more likely
    # the sensor's error than the band.
    narrow = dataclasses.replace(belief, stddev=np.full(3, 0.02))
    unlikely = updater.update_from_transition(
        narrow, start, np.zeros(7), moved(0.5 * magnitude, 2.5)
    )
    assert np.array_equal(unlikely.mean, narrow.mean)
    assert np.array_equal(unlikely.stddev, narrow.stddev)


def _ask(theta, motion, target, rng):
    """A query answered as the simulator's person would, without the physics."""
    limit = theta[motion] * MAGNITUDES[motion]
    short_fall = MODEL.sample_short_fall(rng)
    reached = target <= limit - short_fall
    answer = target if reached else limit - short_fall
    outcome = QueryOutcome(motion, target, answer, reached, short_fall, True, 0.5)
    return QueryResponse(LimbQuery(motion, target), outcome)


def test_reach_floor_at_answer():
    """Tests that "answer" floors a reached target at the answer itself."""
    updater = RangeOfMotionBeliefUpdater(VARIANT, MODEL, reach_update="answer")
    belief = _prior()
    after = updater.update_from_queries(
        belief, [_response(1, MAGNITUDES[1], reached_target=True)]
    )
    assert after.lower[1] == pytest.approx(1.0)
    assert np.array_equal(after.mean, belief.mean)


def test_reach_soft_update():
    """Tests that "soft" floors at the answer and moves the belief toward larger
    limits, with more weight the nearer the target was to the believed limit."""
    updater = RangeOfMotionBeliefUpdater(VARIANT, MODEL, reach_update="soft")
    belief = _prior()
    mean = belief.truncated_mean[1]
    target = mean * MAGNITUDES[1]
    after = updater.update_from_queries(
        belief, [_response(1, target, reached_target=True)]
    )
    assert after.lower[1] == pytest.approx(mean)
    assert after.truncated_mean[1] > mean
    assert np.array_equal(after.mean[[0, 2]], belief.mean[[0, 2]])


def test_with_moments():
    """Tests that the refit truncated Gaussian has the asked moments."""
    belief = _prior().with_floor(0, 0.8)
    after = belief.with_moments(0, 0.86, 0.03)
    assert after.truncated_mean[0] == pytest.approx(0.86, abs=1e-4)
    assert after.truncated_stddev[0] == pytest.approx(0.03, abs=1e-4)
    assert after.lower[0] == belief.lower[0]


@pytest.mark.parametrize("reach_update", ["answer", "soft"])
def test_reach_never_excludes_the_person(reach_update):
    """Tests that answered queries near the limit never floor above the true limit,
    while flooring at the mean short fall does."""
    theta = np.array([0.85, 1.05, 0.95])
    rng = np.random.default_rng(0)
    fixed = RangeOfMotionBeliefUpdater(VARIANT, MODEL, reach_update=reach_update)
    old = RangeOfMotionBeliefUpdater(VARIANT, MODEL, reach_update="mean_short_fall")
    belief = old_belief = _prior()
    for i in range(60):
        motion = i % 3
        target = theta[motion] * MAGNITUDES[motion] + rng.uniform(-0.3, 0.0)
        datum = _ask(theta, motion, target, rng)
        belief = fixed.update_from_queries(belief, [datum])
        old_belief = old.update_from_queries(old_belief, [datum])
    assert np.all(belief.lower <= theta)
    assert np.any(old_belief.lower > theta)
    assert np.all(np.abs(belief.truncated_mean - theta) < 0.05)
