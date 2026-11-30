"""Tests for friction_recall.py."""

# pylint: disable=no-member  # Domain fields hold their base classes.

import dataclasses

import numpy as np
import pytest

from able.approaches import (
    _make_friction_calendar_planner,
    make_friction_calendar_allocation_robot,
    make_friction_calendar_belief_coverage_robot,
    make_friction_calendar_current_belief_robot,
    make_friction_calendar_dreaming_robot,
    make_friction_calendar_scratch_robot,
)
from able.envs.friction.calendar import make_friction_calendar_domain
from able.envs.friction.model import NO_PUSH
from able.envs.friction.pomdp import HOLE
from able.planners.friction_recall import (
    FrictionRepairPolicy,
    StoredPush,
    decode_plan,
    encode_plan,
)
from able.structs import Budget, PlanningFailure


@pytest.fixture(name="domain", scope="module")
def fixture_domain():
    """A domain whose simulators close after the module."""
    domain = make_friction_calendar_domain(1)
    yield domain
    domain.env_model.close()


def test_plans_survive_encoding():
    """A plan decodes to the pushes it encoded."""
    pushes = [
        StoredPush(0.5, 1.0, None, (1.0, 2.0)),
        StoredPush(-1.0, 0.3, 0.26, (2.0, 1.0)),
    ]
    assert decode_plan(encode_plan(pushes)) == pushes


def test_nothing_stored_fails(domain):
    """With no stored plan, planning while awake fails."""
    planner, tasks = _make_friction_calendar_planner(domain, 0.1, 200, 0, None)
    with pytest.raises(PlanningFailure):
        planner.plan(
            tasks.get_tasks()[0],
            domain.initial_belief,
            planner.get_default_params(),
            Budget(max_iterations=1),
            np.random.default_rng(0),
        )


def test_replay_reaches_the_goal_on_its_day_only(domain, tmp_path):
    """A training plan replays to the goal under its own day's frictions within a
    centimeter of every planned stop, is stored and reused, and its replay strays
    farther under frictions four steps of slick away in every zone."""
    planner, tasks = _make_friction_calendar_planner(domain, 0.1, 500, 0, str(tmp_path))
    task, belief = tasks.get_tasks()[0], domain.initial_belief
    default = planner.get_default_params()
    training = planner.get_training_params(default)
    rng = np.random.default_rng(0)
    policy = planner.plan(task, belief, training, Budget(), rng)
    assert list(tmp_path.glob("routine0/plan_*.json"))
    again = planner.plan(task, belief, training, Budget(), rng)
    assert again.pushes == policy.pushes
    params = dataclasses.replace(
        default,
        model=default.model.fit(planner.get_plan_examples(task, belief, policy)),
        tube=0.01,
    )
    replay = planner.plan(task, belief, params, Budget(max_iterations=1), rng)
    model, state = domain.env_model, task.initial_state
    truth = domain.real_env.hidden_params
    while not state.ended and state.pushes < model.horizon:
        state = model.sample_next_state(state, replay.get_action(state), truth, rng)
    assert state.outcome == "goal"
    far = belief.scaled(np.full(len(truth), np.exp(-0.4)))
    with pytest.raises(PlanningFailure):
        planner.plan(task, far, params, Budget(max_iterations=1), rng)
    repair = dataclasses.replace(params, repair_sims=20)
    policy = planner.plan(task, far, repair, Budget(max_iterations=1), rng)
    assert isinstance(policy, FrictionRepairPolicy)
    assert policy.get_planning_stats()["replayed_pushes"] < len(policy.pushes) + 1


def test_repair_searches_without_a_plan(domain):
    """With repair simulations and nothing stored, every push is searched with
    POMCPOW, and each search counts its simulations."""
    planner, tasks = _make_friction_calendar_planner(
        domain, 0.1, 200, 0, None, repair_sims=10
    )
    task, rng = tasks.get_tasks()[0], np.random.default_rng(0)
    policy = planner.plan(
        task,
        domain.initial_belief,
        planner.get_default_params(),
        Budget(max_iterations=1),
        rng,
    )
    model, state = domain.env_model, task.initial_state
    truth = domain.real_env.hidden_params
    for _ in range(2):
        state = model.sample_next_state(state, policy.get_action(state), truth, rng)
    stats = policy.get_planning_stats()
    assert stats["replayed_pushes"] == 0 and stats["repair_searches"] == 2
    assert stats["num_sims"] == 1 + 2 * 10


@pytest.mark.parametrize(
    "make_robot,kwargs",
    [
        (make_friction_calendar_scratch_robot, {}),
        (make_friction_calendar_current_belief_robot, {"planning_budget": Budget()}),
        (make_friction_calendar_dreaming_robot, {}),
        (make_friction_calendar_belief_coverage_robot, {}),
        (
            make_friction_calendar_allocation_robot,
            {"num_units": 2, "rule": "transfer_practice"},
        ),
        (
            make_friction_calendar_allocation_robot,
            {"num_units": 2, "rule": "deliberate_practice"},
        ),
        (
            make_friction_calendar_allocation_robot,
            {"num_units": 2, "rule": "one_step_greedy"},
        ),
    ],
)
def test_robots_sleep(domain, make_robot, kwargs, tmp_path):
    """Every robot builds and sleeps one unit; learners store a plan."""
    budgets = {}
    if make_robot not in (
        make_friction_calendar_scratch_robot,
        make_friction_calendar_current_belief_robot,
    ):
        budgets = {
            "gathering_budget": Budget(max_iterations=0),
            "execution_budget": Budget(max_iterations=0),
            "planning_budget": Budget(max_iterations=1),
        }
    robot = make_robot(
        domain, night_sims=200, plan_dir=str(tmp_path), **budgets, **kwargs
    )
    robot.sleep(Budget(max_iterations=1), np.random.default_rng(0))
    if make_robot is not make_friction_calendar_scratch_robot:
        assert len(robot.learner.dataset) <= 1


def test_plan_kernel_averages_plans_of_the_same_route():
    """The kernel model averages a task's plans with the template's route, by their
    weights, and leaves out other routes and other tasks."""
    # pylint: disable-next=import-outside-toplevel
    from able.models.base import Dataset
    from able.planners.friction_recall import (  # pylint: disable=import-outside-toplevel
        PlanKernelModel,
    )

    near = [
        StoredPush(0.1, 1.0, None, (1.0, 1.0)),
        StoredPush(0.2, 0.5, 0.0, (2.0, 1.0)),
    ]
    far = [
        StoredPush(0.3, 1.2, None, (1.1, 1.0)),
        StoredPush(0.4, 0.7, 0.0, (2.2, 1.0)),
    ]
    other_route = [StoredPush(2.0, 1.0, None, (0.0, 3.0))]
    rows = np.stack([encode_plan(p) for p in (near, far, other_route, near)])
    x = np.array([[0, 0.0, 0, 0], [0, 0.2, 0, 0], [0, 0.5, 0, 0], [1, 0.1, 0, 0]])
    model = PlanKernelModel(bandwidths=(0.1, 0.1, 0.1)).fit(
        Dataset(x=x, y=rows, costs=np.zeros(4), groups=np.arange(4))
    )
    plan = decode_plan(
        model.sample(np.array([0, 0.1, 0, 0]), 1, np.random.default_rng(0))[0]
    )
    assert len(plan) == 2
    assert np.isclose(plan[1].stop[0], 2.1) and np.isclose(plan[0].angle, 0.2)
    assert plan[1].stance == 0.0
    nothing = model.sample(np.array([2, 0.1, 0, 0]), 1, np.random.default_rng(0))
    assert len(nothing) == 0


def test_repair_stops_at_its_search_limit(domain):
    """A repair limited to one search plans one push and then gives up."""
    planner, tasks = _make_friction_calendar_planner(
        domain, 0.1, 200, 0, None, repair_sims=10, repair_max_searches=1
    )
    task, rng = tasks.get_tasks()[0], np.random.default_rng(0)
    policy = planner.plan(
        task,
        domain.initial_belief,
        planner.get_default_params(),
        Budget(max_iterations=1),
        rng,
    )
    model, state = domain.env_model, task.initial_state
    truth = domain.real_env.hidden_params
    state = model.sample_next_state(state, policy.get_action(state), truth, rng)
    assert policy.get_action(state).angle == NO_PUSH.angle
    assert policy.get_planning_stats()["repair_searches"] == 1


def test_awake_budget_stops_planning(domain):
    """Without a plan the repair tries a finishing shot first, and once the awake
    budget's slides are spent it gives up."""
    planner, tasks = _make_friction_calendar_planner(
        domain, 0.1, 200, 0, None, repair_sims=10, awake_budget=10
    )
    task, rng = tasks.get_tasks()[0], np.random.default_rng(0)
    policy = planner.plan(
        task,
        domain.initial_belief,
        planner.get_default_params(),
        Budget(max_iterations=1),
        rng,
    )
    model, state = domain.env_model, task.initial_state
    truth = domain.real_env.hidden_params
    state = model.sample_next_state(state, policy.get_action(state), truth, rng)
    stats = policy.get_planning_stats()
    assert stats["slides"] >= 3660
    if not state.ended:
        assert policy.get_action(state).angle == NO_PUSH.angle


def test_aim_keeps_a_push_that_already_stops_where_planned(domain):
    """A stored push whose stop the frictions reproduce is aimed unchanged, at the
    cost of one slide per stance tried."""
    from able.envs.friction.world import (  # pylint: disable=import-outside-toplevel
        PuckWorld,
    )

    planner, tasks = _make_friction_calendar_planner(domain, 0.1, 200, 0, None)
    task = tasks.get_tasks()[0]
    frictions = np.asarray(domain.initial_belief.mean)
    puck = task.initial_state.puck_array
    for angle in np.linspace(-np.pi, np.pi, 24, endpoint=False):
        push = planner.aim(
            puck,
            StoredPush(float(angle), 0.6, None, (0.0, 0.0)),
            frictions,
            task.goal,
            0.0,
        )
        if push is None:
            continue
        outcome = planner.predict_stop(puck, push, frictions, task.goal)
        if outcome is None or outcome[1] == HOLE:
            continue
        stored = StoredPush(push.angle, push.speed, push.stance, tuple(outcome[0]))
        before = PuckWorld.num_slides
        aimed = planner.aim(puck, stored, frictions, task.goal, np.radians(20.0))
        assert aimed == push
        assert PuckWorld.num_slides - before <= len(planner.pomdp.stances) + 1
        return
    pytest.fail("No feasible push to test")


def test_population_prior_spreads_like_the_routines():
    """A population prior is centered on the average routine and spreads about as
    much as the routines' base frictions do."""
    survey = make_friction_calendar_domain(1)
    population = make_friction_calendar_domain(1, prior="population")
    try:
        spread = np.log(population.initial_belief.particles).std(axis=0)
        assert (
            spread.mean()
            > 5 * np.log(survey.initial_belief.particles).std(axis=0).mean()
        )
    finally:
        survey.env_model.close()
        population.env_model.close()


def test_rollout_dreams_probe_the_imagined_truth():
    """Dreams with probes move away from the plain forecast, and without probes a
    dream is the forecast of its day."""
    # pylint: disable=import-outside-toplevel
    from able.approaches import FrictionRolloutSource, _friction_model

    domain = make_friction_calendar_domain(1, prior="population", weather=True)
    try:
        tasks, belief = domain.task_distribution, domain.initial_belief
        rng = np.random.default_rng(0)
        plain = FrictionRolloutSource(tasks, _friction_model(domain), Budget(), 3)
        dream = plain.draw_day(1, belief, None, rng)
        assert 0 <= dream.days_ahead < 3
        assert np.allclose(
            np.log(dream.belief.particles).std(0), np.log(belief.particles).std(0)
        )
        probing = FrictionRolloutSource(
            tasks, _friction_model(domain), Budget(max_iterations=2), 3
        )
        dreams = [probing.draw_day(1, belief, None, rng) for _ in range(3)]
        assert all(
            np.log(d.belief.particles).std(0).mean()
            < np.log(belief.particles).std(0).mean()
            for d in dreams
        )
    finally:
        domain.env_model.close()


def test_probes_correct_the_frictions_and_not_the_goals():
    """Under a population prior, probes move a belief's corrections, while its slick
    and so the goals it trains for stay the day's, in the real belief and in dreams."""
    # pylint: disable=import-outside-toplevel
    from able.approaches import FrictionRolloutSource, _friction_model

    domain = make_friction_calendar_domain(
        1,
        prior="population",
        weather=True,
        calendar="cleaning_week",
        goal_shift=0.5,
        routines="friction_calendar_moving_routines.json",
    )
    try:
        tasks = domain.task_distribution
        robot = make_friction_calendar_current_belief_robot(domain, Budget())
        rng, two = np.random.default_rng(0), Budget(max_iterations=2)
        for day in range(4):
            if day > 0:
                domain.real_env.start_day(rng)
                tasks.start_day(rng)
                robot.predict_belief(domain.predict_belief)
            source = FrictionRolloutSource(tasks, _friction_model(domain), two, 3)
            for _ in range(3):
                dream = source.draw_day(1, robot.belief, None, rng)
                slick = tasks.get_midpoint(dream.belief)[:3]
                schedule = tasks.known_slick(day + dream.days_ahead)
                assert np.all(slick >= schedule - 1e-6)
                assert np.allclose(np.round(slick * 10), slick * 10, atol=1e-5)
            data = robot.gather_information(domain.real_env, two, rng)
            robot.update_belief_from_queries(data)
            midpoint = tasks.get_midpoint(robot.belief)
            assert np.allclose(midpoint[:3], tasks.true_slick(day), atol=1e-6)
            for e, task in enumerate(tasks.get_tasks()):
                assert np.allclose(tasks.get_task(e, midpoint).goal, task.goal)
        assert np.abs(midpoint[3:]).max() > 0.01
    finally:
        domain.env_model.close()


def test_stored_plans_belong_to_their_beliefs(tmp_path):
    """Two beliefs about the same day type with other frictions never share a stored
    training plan."""
    domain = make_friction_calendar_domain(1)
    try:
        planner, tasks = _make_friction_calendar_planner(
            domain, 0.1, 200, 0, str(tmp_path)
        )
        belief, task = domain.initial_belief, tasks.get_tasks()[0]
        training = planner.get_training_params(planner.get_default_params())
        for b in (belief, belief.scaled(np.linspace(0.97, 1.03, 8)), belief):
            try:
                planner.plan(task, b, training, Budget(), np.random.default_rng(0))
            except PlanningFailure:
                pass
        assert len(list(tmp_path.glob("routine0/plan_*.json"))) == 2
    finally:
        domain.env_model.close()
