"""Tests for envs/limb/calendar.py."""

# pylint: disable=no-member  # Domain fields hold their base classes.

import numpy as np
import pytest

from able import approaches
from able.belief_updaters.range_of_motion import RangeOfMotionBeliefUpdater
from able.beliefs.range_of_motion import RangeOfMotionBelief
from able.envs.calendar import ExerciseTask
from able.envs.limb.calendar import (
    LimbCalendarTaskDistribution,
    coupled_from_json,
    coupled_to_json,
    load_person,
    make_limb_calendar_domain,
)
from able.envs.simulated import SimulatedEnvironment
from able.info_gatherers.push_to_limit import PushToLimitGatherer
from able.learners.horizon import RolloutHorizonSource
from able.structs import Budget


def _get_parts(seed=1, **kwargs):
    domain = make_limb_calendar_domain(seed, **kwargs)
    tasks, env = domain.task_distribution, domain.real_env
    assert isinstance(tasks, LimbCalendarTaskDistribution)
    assert isinstance(env, SimulatedEnvironment)
    return domain, tasks, env


@pytest.fixture(name="parts", scope="module")
def fixture_parts():
    """A domain, its tasks, and its environment, closed after the module."""
    parts = _get_parts()
    yield parts
    parts[0].env_model.close()


def test_people_survive_json():
    """A person's exercises load the same state that was stored."""
    person = load_person(1)
    assert len(person.exercises) == 6
    state = person.exercises[0].start
    assert coupled_from_json(coupled_to_json(state)) == state


def test_goals_follow_the_limits(parts):
    """A stiffer day's goals are closer by the change in each limit."""
    _, tasks, env = parts
    scales = env.hidden_params
    change = np.array([0.06, 0.0, 0.03])
    moved = scales - change / tasks._magnitudes  # pylint: disable=protected-access
    goal, stiff_goal = tasks.get_goal(0, scales), tasks.get_goal(0, moved)
    joints = [0, 1, 3]
    assert np.allclose(np.abs(goal - stiff_goal)[joints], change, atol=1e-6)


def test_tasks_and_beliefs_follow_the_calendar(request):
    """Each day's tasks and the predicted belief match the true range of motion, and
    the forecast for a later day matches the belief predicted day by day."""
    domain, tasks, env = _get_parts()
    request.addfinalizer(domain.env_model.close)
    assert domain.predict_belief is not None
    rng = np.random.default_rng(0)
    belief = domain.initial_belief
    assert isinstance(belief, RangeOfMotionBelief)
    forecasts = [tasks.forecast(belief, k) for k in range(4)]
    for day in range(4):
        if day > 0:
            env.start_day(rng)
            tasks.start_day(rng)
            belief = domain.predict_belief(belief)
        assert np.allclose(belief.mean, env.hidden_params)
        assert np.allclose(belief.mean, forecasts[day].mean)
        task = tasks.get_tasks()[0]
        assert isinstance(task, ExerciseTask)
        assert np.allclose(task.goal, tasks.get_goal(0, env.hidden_params))


def test_days_reached_differently_round_to_one_exercise(parts):
    """Beliefs about one day by different arithmetic give one task and belief, close
    to the day's own, while another day's differ."""
    domain, tasks, _ = parts
    belief = domain.initial_belief
    forecast = tasks.forecast(belief, 3)
    halves = RangeOfMotionBelief(
        mean=(forecast.mean * 3 + forecast.mean) / 4 + 1e-15,
        stddev=forecast.stddev,
        low=forecast.low - 1e-15,
        high=forecast.high + 1e-15,
        floor=forecast.floor - 1e-15,
    )
    task, rounded = tasks.round_exercise(2, forecast)
    other_task, other = tasks.round_exercise(2, halves)
    assert isinstance(task, ExerciseTask) and task.exercise == 2
    assert np.array_equal(task.goal, other_task.goal)
    for name in ("mean", "stddev", "low", "high", "floor"):
        assert np.array_equal(getattr(rounded, name), getattr(other, name))
    assert np.allclose(
        tasks.get_midpoint(rounded), tasks.get_midpoint(forecast), atol=5.1e-4
    )
    far, _ = tasks.round_exercise(2, tasks.forecast(belief, 0))
    assert not np.array_equal(task.goal, far.goal) or np.allclose(
        forecast.mean, belief.mean
    )


def test_distance_sums_over_joints(parts):
    """Two days differ by the sum of their limits' differences."""
    _, tasks, _ = parts
    a, b = np.zeros(3), np.array([0.03, 0.0, 0.06])
    assert np.isclose(tasks.get_distance(a, b), 0.09)


def _get_calendar(seed, **kwargs):
    domain, tasks, _ = _get_parts(seed, **kwargs)
    domain.env_model.close()
    return tasks._calendar.stiffness  # pylint: disable=protected-access


def test_other_calendars_and_offsets():
    """Calendar seed 0 with no offset is the person's original calendar, another seed
    gives another calendar, and an offset starts a longer calendar some days in."""
    original = _get_calendar(1, num_days=20)
    assert np.array_equal(_get_calendar(1, num_days=20, calendar_seed=0), original)
    other = _get_calendar(1, num_days=20, calendar_seed=2)
    assert not np.array_equal(other, original)
    longer = _get_calendar(1, num_days=31, calendar_seed=2)
    shifted = _get_calendar(1, num_days=20, calendar_seed=2, max_offset=11)
    assert shifted.shape == other.shape
    assert any(
        np.array_equal(shifted, longer[offset : offset + 20]) for offset in range(12)
    )


def test_query_noise_sets_where_the_person_stops(request):
    """query_noise is the spread of how far short of their limit the person stops,
    and the robot's updater uses the same spread."""
    domain, _, _ = _get_parts(query_noise=0.02)
    request.addfinalizer(domain.env_model.close)
    assert domain.env_model.query_model.noise_stddev == 0.02


def test_hidden_jumps_leave_the_calendar_and_widen_the_belief(request):
    """Jumps move the truth off the known calendar, and the robot's belief widens by
    the jumps' spread a day."""
    domain, tasks, env = _get_parts(drift_step=0.03, drift_prob=1.0, num_days=10)
    request.addfinalizer(domain.env_model.close)
    belief = domain.initial_belief
    rng = np.random.default_rng(0)
    env.start_day(rng)
    tasks.start_day(rng)
    moved = domain.predict_belief(belief)
    magnitudes = tasks._magnitudes  # pylint: disable=protected-access
    off = np.abs(env.hidden_params - moved.mean) * magnitudes
    # A jump past the stiffness range is clipped to it.
    assert np.all(np.isclose(off, 0.03) | np.isclose(off, 0.0)) and off.max() > 0.02
    widened = np.sqrt(belief.stddev**2 + (0.03 / magnitudes) ** 2)
    assert np.allclose(moved.stddev, widened)


def test_population_prior_is_the_same_for_everyone(request):
    """The population prior's spread is the same for each person, and it is not
    centred on them."""
    parts = [_get_parts(seed, prior="population") for seed in (1, 3)]
    for domain, _, _ in parts:
        request.addfinalizer(domain.env_model.close)
    beliefs = [domain.initial_belief for domain, _, _ in parts]
    assert np.allclose(beliefs[0].stddev, beliefs[1].stddev)
    assert np.all(beliefs[0].stddev > 0.01)
    for (_, _, env), belief in zip(parts, beliefs):
        assert not np.allclose(belief.mean, env.hidden_params, atol=1e-3)


def test_days_advance_like_the_calendar(request):
    """Advancing a belief day by day reaches the forecast, and advancing the truth
    without jumps follows the real person."""
    domain, tasks, env = _get_parts()
    request.addfinalizer(domain.env_model.close)
    belief = domain.initial_belief
    stepped = belief
    for day in range(1, 4):
        stepped = tasks.advance(stepped, day - 1, day)
    assert np.allclose(stepped.mean, tasks.forecast(belief, 3).mean)
    truth = tasks.advance_truth(env.hidden_params, 0, 3, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    for _ in range(3):
        env.start_day(rng)
    assert np.allclose(truth, env.hidden_params)


def test_dreams_spread_with_queries(request):
    """Under a population prior, dreams that ask queries land on more than one
    belief, and dreams that ask none are the forecast."""
    domain, tasks, _ = _get_parts(prior="population", drift_step=0.09, drift_prob=0.1)
    request.addfinalizer(domain.env_model.close)
    model = domain.env_model
    updater = RangeOfMotionBeliefUpdater(
        model.variant, model.query_model, model.settings.person, model.torque_noise
    )
    gatherer = PushToLimitGatherer(model.variant, updater)
    rng = np.random.default_rng(0)
    belief = domain.initial_belief

    def make_source(num_queries):
        budget = Budget(max_iterations=num_queries)
        return RolloutHorizonSource(tasks, model, gatherer, updater, budget, 1)

    asking = make_source(1)
    dreams = [asking.draw_day(i, belief, None, rng).belief for i in range(8)]
    assert len({tuple(np.round(d.mean, 4)) for d in dreams}) > 1
    dream = make_source(0).draw_day(1, belief, None, rng).belief
    assert np.allclose(dream.mean, belief.mean)


def test_original_dreams_are_the_forecast(request):
    """Original dreams are the calendar's forecast of the belief, with no sampled
    person and no queries, and rollout dreams are the default."""
    domain, tasks, _ = _get_parts(prior="population")
    request.addfinalizer(domain.env_model.close)
    budget = Budget(max_iterations=1)
    belief = domain.initial_belief
    source = approaches._make_limb_calendar_dreams(  # pylint: disable=protected-access
        domain, tasks, budget, 4, "original"
    )
    rng = np.random.default_rng(0)
    for i in range(8):
        dream = source.draw_day(i, belief, None, rng)
        forecast = tasks.forecast(belief, dream.days_ahead)
        assert np.allclose(dream.belief.mean, forecast.mean)
    rolled = approaches._make_limb_calendar_dreams(  # pylint: disable=protected-access
        domain, tasks, budget, 4, "rollout"
    )
    assert isinstance(rolled, RolloutHorizonSource)
    with pytest.raises(AssertionError):
        approaches._make_limb_calendar_dreams(  # pylint: disable=protected-access
            domain, tasks, budget, 4, "other"
        )
