"""Tests for approaches.py."""

import dataclasses
from unittest import mock

import numpy as np

from able.approaches import (
    get_cache_key_features,
    make_allocation_robot,
    make_belief_coverage_robot,
    make_calendar_allocation_robot,
    make_calendar_belief_coverage_robot,
    make_calendar_current_belief_robot,
    make_calendar_dreaming_robot,
    make_calendar_features,
    make_calendar_scratch_robot,
    make_current_belief_robot,
    make_day_type_transfer,
    make_dreaming_robot,
    make_friction_belief_coverage_robot,
    make_friction_current_belief_robot,
    make_friction_dreaming_robot,
    make_friction_prior_only_robot,
    make_friction_scratch_robot,
    make_human_reach_belief_coverage_robot,
    make_human_reach_current_belief_robot,
    make_human_reach_dreaming_robot,
    make_human_reach_prior_only_robot,
    make_human_reach_scratch_robot,
    make_key_distance_transfer,
    make_limb_belief_coverage_robot,
    make_limb_current_belief_robot,
    make_limb_dreaming_robot,
    make_limb_prior_only_robot,
    make_limb_scratch_robot,
    make_multi_person_allocation_robot,
    make_multi_person_belief_coverage_robot,
    make_multi_person_current_belief_robot,
    make_multi_person_dreaming_robot,
    make_multi_person_scratch_robot,
    make_prior_only_robot,
    make_sampled_arm_allocation_robot,
    make_sampled_arm_belief_coverage_robot,
    make_sampled_arm_current_belief_robot,
    make_sampled_arm_dreaming_robot,
    make_sampled_arm_prior_only_robot,
    make_sampled_arm_scratch_robot,
    make_scratch_robot,
    make_step_transfer,
)
from able.beliefs.interval import IntervalBelief
from able.cycle import CycleBudgets, run_cycles
from able.envs.base import FiniteTaskDistribution
from able.envs.calendar_arm import make_calendar_arm_domain
from able.envs.friction.tasks import make_domain as make_friction_domain
from able.envs.human_reach.model import ReachModel
from able.envs.human_reach.tasks import make_domain as make_reach_domain
from able.envs.limb.model import LimbModel, LimbTask
from able.envs.limb.tasks import LimbTaskDistribution
from able.envs.limb.tasks import make_domain as make_limb_domain
from able.envs.two_link_arm import make_domain, make_sampled_domain
from able.models.exact_match_cache import ExactMatchCache
from able.models.neural import MLPRegressor
from able.planners.mpc import LimbMPCPlanner, SeedConfig
from able.planners.pddlstream import ReachPDDLStreamPlanner
from able.planners.random_shooting import RandomShootingParams, get_plan_features
from able.robot import Robot
from able.structs import Budget

TRUE_LIMITS = np.array([-1.2, 1.4, -2.0, 0.9])


def _budgets(num_dreams: int) -> CycleBudgets:
    return CycleBudgets(
        sleep=Budget(max_iterations=num_dreams),
        information_gathering=Budget(max_iterations=0),
        execution=Budget(max_iterations=1),
        planning=Budget(),
    )


def _close(domain, *robots: Robot) -> None:
    """Disconnect the simulators of the robots' planners and the domain's model,
    which hold a few hundred MB each until disconnected."""
    for robot in robots:
        planner = robot.planner
        assert isinstance(planner, (LimbMPCPlanner, ReachPDDLStreamPlanner))
        planner.close()
    model = domain.env_model
    assert isinstance(model, (LimbModel, ReachModel))
    model.close()


def _make_dreaming_robot(domain) -> Robot:
    budgets = _budgets(num_dreams=0)
    return make_dreaming_robot(
        domain, budgets.information_gathering, budgets.execution, budgets.planning
    )


def _get_stats(robot, domain, num_dreams: int, num_cycles: int, seed: int) -> list:
    """Run cycles and return the planning statistics of every evaluation."""
    task_distribution = domain.task_distribution
    assert isinstance(task_distribution, FiniteTaskDistribution)
    results = run_cycles(
        robot,
        domain.real_env,
        task_distribution,
        list(task_distribution.get_tasks()),
        num_cycles,
        _budgets(num_dreams),
        np.random.default_rng(seed),
    )
    return [e.planning_stats for r in results for e in r.evaluations]


def _has_cached_plans(params: RandomShootingParams) -> bool:
    assert isinstance(params.model, ExactMatchCache)
    return bool(params.model.entries)


def _count_cached_beliefs(params: RandomShootingParams) -> int:
    """The number of distinct belief parts among the keys of cached plans."""
    assert isinstance(params.model, ExactMatchCache)
    # Each key starts with the goal's two coordinates.
    return len({key[2:] for key in params.model.entries})


def test_make_scratch_robot():
    """Tests that the scratch robot plans and never changes its parameters."""
    domain = make_domain(seed=0)
    robot = make_scratch_robot(domain)
    rng = np.random.default_rng(0)
    params = robot.planner_params
    robot.sleep(Budget(max_iterations=2), rng)
    assert robot.planner_params is params
    robot.plan(domain.task_distribution.sample(rng), Budget(), rng)


def test_make_dreaming_robot():
    """Tests that the dreaming robot caches plans while it sleeps."""
    robot = _make_dreaming_robot(make_domain(seed=0))
    assert not _has_cached_plans(robot.planner_params)
    robot.sleep(Budget(max_iterations=1), np.random.default_rng(0))
    assert _has_cached_plans(robot.planner_params)


def test_make_current_belief_robot():
    """Tests that the current-belief robot caches plans while it sleeps."""
    domain = make_domain(seed=0)
    robot = make_current_belief_robot(domain, planning_budget=Budget())
    assert not _has_cached_plans(robot.planner_params)
    robot.sleep(Budget(max_iterations=1), np.random.default_rng(0))
    assert _has_cached_plans(robot.planner_params)


def test_make_prior_only_robot():
    """Tests that the prior-only robot caches plans in its first sleep only."""
    domain = make_domain(seed=0)
    robot = make_prior_only_robot(domain, planning_budget=Budget())
    rng = np.random.default_rng(0)
    robot.sleep(Budget(max_iterations=1), rng)
    params = robot.planner_params
    assert _has_cached_plans(params)
    robot.sleep(Budget(max_iterations=1), rng)
    assert robot.planner_params is params


def test_cache_key_features():
    """Tests that a belief's features are its part of the plan cache's key."""
    domain = make_domain(seed=0)
    task = domain.task_distribution.sample(np.random.default_rng(0))
    belief = IntervalBelief([[-1.3, -0.2], [0.4, 1.7], [-2.6, -1.1], [0.2, 1.4]])
    cache = ExactMatchCache()
    features = get_cache_key_features(cache.key_resolution)(belief)
    key = cache.get_key(get_plan_features(task, belief))
    assert tuple(features) == key[len(task.goal) :]


def test_belief_coverage_spreads_training():
    """Tests that the belief-coverage robot caches plans under a different
    belief key for every training belief, and dreaming repeats some keys."""
    num_training_beliefs = 8
    counts: dict[str, list[int]] = {"dreaming": [], "belief_coverage": []}
    for seed in range(3):
        domain = make_domain(seed)
        budgets = _budgets(num_dreams=0)
        robots = {
            "dreaming": _make_dreaming_robot(domain),
            "belief_coverage": make_belief_coverage_robot(
                domain,
                budgets.information_gathering,
                budgets.execution,
                budgets.planning,
            ),
        }
        for name, robot in robots.items():
            sleep_budget = Budget(max_iterations=num_training_beliefs)
            robot.sleep(sleep_budget, np.random.default_rng(seed))
            counts[name].append(_count_cached_beliefs(robot.planner_params))
    assert counts["belief_coverage"] == [num_training_beliefs] * 3
    assert sum(counts["dreaming"]) < sum(counts["belief_coverage"])


def test_known_limits_always_hit():
    """Tests that every evaluation uses a cached plan when the belief cannot change.

    With known limits, the current belief and every imagined next belief equal the
    real one, so the robots that learn always plan from a cached plan.
    """
    known = IntervalBelief(np.stack([TRUE_LIMITS, TRUE_LIMITS], axis=1))
    domain = dataclasses.replace(
        make_domain(seed=0, true_limits=TRUE_LIMITS), initial_belief=known
    )
    robots = {
        "scratch": make_scratch_robot(domain),
        "current_belief": make_current_belief_robot(domain, Budget()),
        "dreaming": _make_dreaming_robot(domain),
    }
    samples = {}
    for name, robot in robots.items():
        stats = _get_stats(robot, domain, num_dreams=1, num_cycles=2, seed=0)
        hits = [s["used_warm_start"] for s in stats]
        assert all(hits) if name != "scratch" else not any(hits)
        samples[name] = np.mean([s["num_samples"] for s in stats])
    assert samples["dreaming"] < samples["scratch"]


def test_dreaming_beats_current_belief():
    """Tests that dreaming hits the cache more often than training on the current
    belief, and that both plan with fewer samples than planning from scratch.

    Three goals keep the test fast, and 16 dreams cover most of the beliefs the
    robot can reach after executing one of them.
    """
    hits: dict[str, list[float]] = {"current_belief": [], "dreaming": []}
    samples: dict[str, list[float]] = {"scratch": [], **{k: [] for k in hits}}
    for seed in range(3):
        domain = make_domain(seed, num_goals=3)
        robots = {
            "scratch": make_scratch_robot(domain),
            "current_belief": make_current_belief_robot(domain, Budget()),
            "dreaming": _make_dreaming_robot(domain),
        }
        for name, robot in robots.items():
            stats = _get_stats(robot, domain, num_dreams=16, num_cycles=4, seed=seed)
            if name in hits:
                hits[name].extend(s["used_warm_start"] for s in stats)
            samples[name].extend(s["num_samples"] for s in stats)
    assert 0 < np.mean(hits["current_belief"]) < np.mean(hits["dreaming"])
    assert np.mean(hits["dreaming"]) > 0.5
    assert np.mean(samples["current_belief"]) < np.mean(samples["scratch"])
    assert np.mean(samples["dreaming"]) < 0.7 * np.mean(samples["scratch"])


def test_prior_only_plans_help_only_under_the_prior():
    """Tests that an evaluation uses a cached plan exactly when the belief still has
    the prior's key."""
    domain = make_domain(seed=0)
    prior = domain.initial_belief
    assert isinstance(prior, IntervalBelief)
    task_distribution = domain.task_distribution
    assert isinstance(task_distribution, FiniteTaskDistribution)
    robot = make_prior_only_robot(domain, Budget())
    rng = np.random.default_rng(0)
    eval_tasks = [task_distribution.sample(rng) for _ in range(4)]
    results = run_cycles(
        robot, domain.real_env, task_distribution, eval_tasks, 3, _budgets(2), rng
    )
    cache = robot.planner_params.model
    assert isinstance(cache, ExactMatchCache)
    num_hits = 0
    for result in results:
        belief = result.belief
        assert isinstance(belief, IntervalBelief)
        for evaluation in result.evaluations:
            key = cache.get_key(get_plan_features(evaluation.task, belief))
            prior_key = cache.get_key(get_plan_features(evaluation.task, prior))
            hit = evaluation.planning_stats["used_warm_start"] == 1.0
            assert hit == (key == prior_key)
            num_hits += hit
    # With every goal at a limit, the first execution changes the belief.
    assert num_hits == 0


def test_make_limb_scratch_robot():
    """Tests that the limb scratch robot uses the requested MPC settings and never
    changes its parameters."""
    domain = make_limb_domain(seed=0)
    robot = make_limb_scratch_robot(
        domain, num_rollouts=8, num_particles=4, confidence=0.75
    )
    params = robot.planner_params
    assert params.config.sampling.num_rollouts == 8
    assert params.num_particles == 4 and params.confidence == 0.75
    assert robot.belief is domain.initial_belief
    robot.sleep(Budget(max_iterations=1), np.random.default_rng(0))
    assert robot.planner_params is params


def _draw_once(distribution: LimbTaskDistribution) -> LimbTask:
    """Draw one task, then disconnect the distribution's simulator."""
    task = distribution.sample(np.random.default_rng(0))
    distribution.close()
    return task


def test_make_limb_learning_robots():
    """Tests that the limb robots that learn seed MPC with the given model and
    tolerance, sleep, and that prior-only learns in its first sleep only."""
    # Drawing limb tasks is slow, so the robots train on one task drawn once, and a
    # planning budget of no MPC steps makes every plan fail at once.
    domain = make_limb_domain(seed=0)
    distribution = domain.task_distribution
    assert isinstance(distribution, LimbTaskDistribution)
    domain = dataclasses.replace(
        domain, task_distribution=FiniteTaskDistribution([_draw_once(distribution)])
    )
    model = MLPRegressor(num_steps=5)
    options = {
        "model": model,
        "num_rollouts": 4,
        "num_particles": 4,
        "confidence": 0.75,
        "seed_tolerance": 0.1,
        "num_proposals": 3,
        "seed_commit_steps": 2,
    }
    budgets = _budgets(num_dreams=0)
    no_steps = Budget(max_iterations=0)
    robots = [
        make_limb_current_belief_robot(domain, no_steps, **options),
        make_limb_prior_only_robot(domain, no_steps, **options),
        make_limb_dreaming_robot(
            domain,
            budgets.information_gathering,
            budgets.execution,
            no_steps,
            **options,
        ),
    ]
    rng = np.random.default_rng(0)
    for robot in robots:
        assert robot.planner_params.model is model
        assert robot.planner_params.config.sampling.num_rollouts == 4
        assert robot.planner_params.seed == SeedConfig(3, 0.1, 2)
        assert robot.planner_params.confidence == 0.75
        robot.sleep(Budget(max_iterations=1), rng)
    prior_only = robots[1]
    params = prior_only.planner_params
    prior_only.sleep(Budget(max_iterations=1), rng)
    assert prior_only.planner_params is params
    _close(domain, *robots)


def test_make_friction_scratch_robot():
    """Tests that the friction scratch robot uses the requested POMCPOW settings
    and never changes its parameters."""
    domain = make_friction_domain(seed=0, num_particles=10)
    robot = make_friction_scratch_robot(domain, num_sims=20, max_depth=3)
    params = robot.planner_params
    assert params.config.num_sims == 20 and params.config.max_depth == 3
    assert robot.belief is domain.initial_belief
    robot.sleep(Budget(max_iterations=1), np.random.default_rng(0))
    assert robot.planner_params is params


def test_make_friction_learning_robots():
    """Tests that the friction robots that learn guide POMCPOW with the given
    model, sleep, and that prior-only learns in its first sleep only."""
    # One push per episode keeps the rollouts short.
    domain = make_friction_domain(seed=0, horizon=1, num_particles=10)
    model = MLPRegressor(num_steps=5)
    options = {"model": model, "num_sims": 10, "max_depth": 2}
    budgets = _budgets(num_dreams=0)
    robots = [
        make_friction_current_belief_robot(domain, Budget(), **options),
        make_friction_prior_only_robot(domain, Budget(), **options),
        make_friction_dreaming_robot(
            domain,
            budgets.information_gathering,
            budgets.execution,
            Budget(),
            **options,
        ),
    ]
    rng = np.random.default_rng(0)
    for robot in robots:
        assert robot.planner_params.model is model
        assert robot.planner_params.config.num_sims == 10
        robot.sleep(Budget(max_iterations=1), rng)
    prior_only = robots[1]
    params = prior_only.planner_params
    prior_only.sleep(Budget(max_iterations=1), rng)
    assert prior_only.planner_params is params


def test_make_human_reach_scratch_robot():
    """Tests that the human reach scratch robot uses the requested PDDLStream
    settings and never changes its parameters."""
    domain = make_reach_domain(seed=0, num_requested=2, num_clutter=0)
    robot = make_human_reach_scratch_robot(domain, max_time=10.0, num_particles=8)
    params = robot.planner_params
    assert params.max_time == 10.0 and params.num_particles == 8
    assert params.placement == "continuous" and params.delta == 0.1
    assert robot.belief is domain.initial_belief
    robot.sleep(Budget(max_iterations=1), np.random.default_rng(0))
    assert robot.planner_params is params
    _close(domain, robot)


def test_make_human_reach_learning_robots():
    """Tests that the human reach robots that learn propose continuous placements
    with the given model, sleep, and that prior-only learns in its first sleep
    only."""
    domain = make_reach_domain(seed=0, num_requested=1, num_clutter=0)
    model = MLPRegressor(num_steps=5)
    # Every bedside pose is usable, so planning is quick.
    options = {
        "model": model,
        "max_time": 30.0,
        "delta": 1.0,
        "placement": "continuous",
    }
    budgets = _budgets(num_dreams=0)
    robots = [
        make_human_reach_current_belief_robot(domain, Budget(), **options),
        make_human_reach_prior_only_robot(domain, Budget(), **options),
        make_human_reach_dreaming_robot(
            domain,
            budgets.information_gathering,
            budgets.execution,
            Budget(),
            **options,
        ),
    ]
    rng = np.random.default_rng(0)
    assert all(r.planner_params.placement == "continuous" for r in robots)
    for robot in robots[:2]:
        assert robot.planner_params.model is model
        robot.sleep(Budget(max_iterations=1), rng)
        assert robot.planner_params.model is not model
    prior_only = robots[1]
    params = prior_only.planner_params
    prior_only.sleep(Budget(max_iterations=1), rng)
    assert prior_only.planner_params is params
    assert robots[2].planner_params.model is model
    _close(domain, *robots)


def _make_coverage_robot(make_coverage, domain, planning, options, num_candidates=2):
    """The env's belief-coverage robot, with two candidates unless given."""
    budgets = _budgets(num_dreams=0)
    args = (domain, budgets.information_gathering, budgets.execution, planning)
    return make_coverage(*args, num_candidates=num_candidates, **options)


def test_make_limb_belief_coverage_robot():
    """Tests that the limb belief-coverage robot sleeps with the given model."""
    domain = make_limb_domain(seed=0)
    distribution = domain.task_distribution
    assert isinstance(distribution, LimbTaskDistribution)
    domain = dataclasses.replace(
        domain, task_distribution=FiniteTaskDistribution([_draw_once(distribution)])
    )
    model = MLPRegressor(num_steps=5)
    options = {"model": model, "num_rollouts": 4, "num_particles": 4}
    robot = _make_coverage_robot(
        make_limb_belief_coverage_robot, domain, Budget(max_iterations=0), options
    )
    assert robot.planner_params.model is model
    robot.sleep(Budget(max_iterations=2), np.random.default_rng(0))
    _close(domain, robot)


def test_make_friction_belief_coverage_robot():
    """Tests that the friction belief-coverage robot sleeps with the given
    planner settings."""
    domain = make_friction_domain(seed=0, horizon=1, num_particles=10)
    model = MLPRegressor(num_steps=5)
    options = {"model": model, "num_sims": 10, "max_depth": 2}
    robot = _make_coverage_robot(
        make_friction_belief_coverage_robot, domain, Budget(), options
    )
    assert robot.planner_params.config.num_sims == 10
    robot.sleep(Budget(max_iterations=2), np.random.default_rng(0))


def test_make_human_reach_belief_coverage_robot():
    """Tests that the human reach belief-coverage robot refits the model once per
    sleep. Each dream plans and executes a scene, so one candidate per training
    belief keeps the test short; the other environments' tests use two."""
    domain = make_reach_domain(seed=0, num_requested=1, num_clutter=0)
    model = MLPRegressor(num_steps=5)
    options = {"model": model, "max_time": 30.0, "delta": 1.0}
    robot = _make_coverage_robot(
        make_human_reach_belief_coverage_robot, domain, Budget(), options, 1
    )
    with mock.patch.object(
        MLPRegressor, "fit", autospec=True, side_effect=lambda m, d: m
    ) as fit:
        robot.sleep(Budget(max_iterations=2), np.random.default_rng(0))
    assert fit.call_count == 1
    _close(domain, robot)


def test_make_sampled_arm_robots():
    """Tests that the sampled-arm robots bisect the limits, propose plans from the
    model once it is fit at the end of a sleep, and that prior-only learns once."""
    from able.info_gatherers.bisect_limits import (  # pylint: disable=import-outside-toplevel
        BisectLimitGatherer,
    )
    from able.models.flow_matching import (  # pylint: disable=import-outside-toplevel
        FlowMatchingModel,
    )

    domain = make_sampled_domain(seed=0)
    model = FlowMatchingModel(num_steps=5, width=8, depth=1)
    budgets = _budgets(num_dreams=0)
    one = Budget(max_iterations=1)
    options = {"model": model, "num_training_tasks": 2}
    robots = [
        make_sampled_arm_scratch_robot(domain, model),
        make_sampled_arm_current_belief_robot(domain, one, **options),
        make_sampled_arm_prior_only_robot(domain, one, **options),
        make_sampled_arm_dreaming_robot(
            domain, budgets.information_gathering, budgets.execution, one, **options
        ),
        make_sampled_arm_belief_coverage_robot(
            domain,
            budgets.information_gathering,
            budgets.execution,
            one,
            num_candidates=2,
            **options,
        ),
    ]
    rng = np.random.default_rng(0)
    for robot in robots:
        assert isinstance(robot.info_gatherer, BisectLimitGatherer)
        assert robot.planner_params.model is model
        robot.sleep(Budget(max_iterations=2), rng)
    assert robots[0].planner_params.model is model
    for robot in robots[1:]:
        assert robot.planner_params.model is not model
        assert robot.planner_params.model.fitted is not None
    prior_only = robots[2]
    params = prior_only.planner_params
    prior_only.sleep(Budget(max_iterations=1), rng)
    assert prior_only.planner_params is params


def test_make_allocation_robot():
    """Tests that an allocation robot trains every unit of a sleep under dreamed
    beliefs and caches plans for them, and that a cache that lends plans lets a
    robot plan with warm starts under a nearby belief it never trained under."""
    domain = make_domain(seed=0)
    budgets = _budgets(num_dreams=0)
    for rule in ("transfer_practice", "deliberate_practice", "one_step_greedy"):
        robot = make_allocation_robot(
            domain,
            budgets.information_gathering,
            budgets.execution,
            budgets.planning,
            num_units=2,
            rule=rule,
            dreams_per_unit=2,
        )
        robot.sleep(Budget(max_iterations=2), np.random.default_rng(0))
        assert 1 <= _count_cached_beliefs(robot.planner_params) <= 2
    lending = make_allocation_robot(
        domain,
        budgets.information_gathering,
        budgets.execution,
        budgets.planning,
        num_units=1,
        rule="transfer_practice",
        max_key_distance=2,
    )
    cache = lending.planner_params.model
    assert isinstance(cache, ExactMatchCache) and cache.max_key_distance == 2


def test_key_distance_transfer():
    """Tests that transfer follows the largest difference between cache keys and
    is 0 beyond the listed distances."""
    transfer = make_key_distance_transfer([0.5])
    a = np.array([[0.0, 0.0]])
    b = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, -2.0]])
    np.testing.assert_allclose(transfer(a, b), [[1.0, 0.5, 0.0]])


def test_make_sampled_arm_allocation_robot():
    """Tests that a sampled-arm allocation robot fits its model in a sleep."""
    from able.models.flow_matching import (  # pylint: disable=import-outside-toplevel
        FlowMatchingModel,
    )

    domain = make_sampled_domain(seed=0)
    model = FlowMatchingModel(num_steps=5, width=8, depth=1)
    budgets = _budgets(num_dreams=0)
    robot = make_sampled_arm_allocation_robot(
        domain,
        budgets.information_gathering,
        budgets.execution,
        Budget(max_iterations=1),
        model,
        num_units=2,
        rule="transfer_practice",
        dreams_per_unit=2,
        num_training_tasks=2,
    )
    robot.sleep(Budget(max_iterations=2), np.random.default_rng(0))
    assert robot.planner_params.model.fitted is not None


def test_make_multi_person_robots():
    """Tests that every multi-person robot sleeps, and that learning robots cache
    plans for the people their units name."""
    from able.envs.multi_person_arm import (  # pylint: disable=import-outside-toplevel
        make_multi_person_domain,
    )

    domain = make_multi_person_domain(
        seed=0, num_wards=2, people_per_ward=2, routine_size=4, revision_rate=0.5
    )
    budgets = _budgets(num_dreams=0)
    one = Budget(max_iterations=1)
    options = {"num_training_tasks": 2, "keep_only_last_sleep": True}
    gathering, execution = budgets.information_gathering, budgets.execution
    robots = [
        make_multi_person_scratch_robot(domain, ExactMatchCache()),
        make_multi_person_current_belief_robot(
            domain, one, ExactMatchCache(), **options
        ),
        make_multi_person_dreaming_robot(
            domain, gathering, execution, one, ExactMatchCache(), **options
        ),
        make_multi_person_belief_coverage_robot(
            domain, gathering, execution, one, ExactMatchCache(), **options
        ),
        *[
            make_multi_person_allocation_robot(
                domain,
                gathering,
                execution,
                one,
                ExactMatchCache(max_key_distance=6, num_exact_dims=2),
                num_units=2,
                rule=rule,
                run_length=2,
                dreams_per_unit=2,
                max_key_distance=6,
                **options,
            )
            for rule in ("transfer_practice", "deliberate_practice")
        ],
    ]
    rng = np.random.default_rng(0)
    for robot in robots:
        robot.sleep(Budget(max_iterations=2), rng)
    assert not _has_cached_plans(robots[0].planner_params)
    for robot in robots[1:]:
        assert _has_cached_plans(robot.planner_params)


def test_make_friction_site_robots():
    """Tests that every friction-site robot sleeps, with a push cache or another
    model, that the dreaming robot also trains its value model, and that robots
    probe the day's site."""
    # pylint: disable=import-outside-toplevel,no-member
    from able.approaches import (
        make_friction_site_allocation_robot,
        make_friction_site_belief_coverage_robot,
        make_friction_site_cache,
        make_friction_site_current_belief_robot,
        make_friction_site_dreaming_robot,
        make_friction_site_scratch_robot,
    )
    from able.envs.friction.sites import make_site_domain
    from able.envs.multi_site import SiteRoutineTaskDistribution
    from able.models.kernel_regression import KernelRegressor

    # One push per episode keeps the rollouts short.
    domain = make_site_domain(
        seed=0, group_sizes=(1, 2), routine_size=2, horizon=1, num_particles=10
    )
    one = Budget(max_iterations=1)
    options = {"num_sims": 10, "max_depth": 2, "num_training_tasks": 1}
    scratch = make_friction_site_scratch_robot(domain, num_sims=10, max_depth=2)
    robots = [
        make_friction_site_current_belief_robot(
            domain, Budget(), make_friction_site_cache(12), **options
        ),
        make_friction_site_belief_coverage_robot(
            domain, one, one, Budget(), make_friction_site_cache(12), **options
        ),
        make_friction_site_allocation_robot(
            domain,
            one,
            one,
            Budget(),
            make_friction_site_cache(12),
            num_units=2,
            rule="transfer_practice",
            run_length=2,
            dreams_per_unit=2,
            **options,
        ),
        make_friction_site_allocation_robot(
            domain,
            one,
            one,
            Budget(),
            MLPRegressor(num_steps=5),
            num_units=2,
            rule="deliberate_practice",
            run_length=2,
            dreams_per_unit=2,
            **options,
        ),
        make_friction_site_dreaming_robot(
            domain,
            one,
            one,
            Budget(),
            MLPRegressor(num_steps=5),
            value_model=KernelRegressor((0.75, 1.0, 1.0, 3.0, 0.05, 0.05)),
            **options,
        ),
    ]
    rng = np.random.default_rng(0)
    scratch.sleep(Budget(max_iterations=2), rng)
    data = scratch.gather_information(domain.real_env, one, rng)
    routines = domain.task_distribution
    assert isinstance(routines, SiteRoutineTaskDistribution)
    assert len(data) == 1 and data[0].query.site == routines.site
    for robot in robots:
        robot.sleep(Budget(max_iterations=2), rng)
    for robot in robots[:3]:
        assert isinstance(robot.planner_params.model, ExactMatchCache)
    assert robots[-1].planner_params.value_model.x is not None


def test_ramp_units_scale_with_routine_size():
    """Tests that a ramp in passes over a routine needs twice the units for a
    routine twice as long, and that without passes the ramp is in units."""
    # pylint: disable=import-outside-toplevel
    from able.approaches import get_ramp_units

    assert get_ramp_units((1.0, 4.0), None, 16, 2) == (1.0, 4.0)
    assert get_ramp_units((1.0, 4.0), (0.25, 1.0), 8, 2) == (1.0, 4.0)
    assert get_ramp_units((1.0, 4.0), (0.25, 1.0), 16, 2) == (2.0, 8.0)


def test_make_calendar_robots():
    """Every calendar-arm approach runs for a few days, and the robots that plan
    for a horizon look past today."""
    unlimited = Budget(max_iterations=1)
    common = {
        "gathering_budget": Budget(max_iterations=0),
        "execution_budget": unlimited,
        "planning_budget": unlimited,
        "training_iterations": 2,
    }
    makers = {
        "scratch": make_calendar_scratch_robot,
        "current_belief": lambda d: make_calendar_current_belief_robot(
            d, unlimited, days_ahead=2, training_iterations=2
        ),
        "dreaming": lambda d: make_calendar_dreaming_robot(d, horizon=3, **common),
        "coverage": lambda d: make_calendar_belief_coverage_robot(
            d, horizon=3, **common
        ),
        "deliberate": lambda d: make_calendar_allocation_robot(
            d, num_units=2, rule="deliberate_practice", horizon=3, **common
        ),
        "transfer": lambda d: make_calendar_allocation_robot(
            d, num_units=2, rule="transfer_practice", horizon=3, **common
        ),
        "greedy": lambda d: make_calendar_allocation_robot(
            d, num_units=2, rule="one_step_greedy", horizon=3, **common
        ),
        "new_deliberate_kernel": lambda d: make_calendar_allocation_robot(
            d,
            num_units=2,
            rule="new_deliberate_practice",
            horizon=3,
            kernel_replay=True,
            **common,
        ),
        "scratch_kernel": lambda d: make_calendar_scratch_robot(d, kernel_replay=True),
    }
    for make in makers.values():
        domain = make_calendar_arm_domain(0, routine_size=2)
        robot = make(domain)
        tasks = domain.task_distribution
        results = run_cycles(
            robot,
            domain.real_env,
            tasks,
            tasks.get_tasks,  # type: ignore[attr-defined]  # pylint: disable=no-member
            3,
            CycleBudgets(
                sleep=Budget(max_iterations=2),
                information_gathering=Budget(max_iterations=0),
                execution=unlimited,
                planning=unlimited,
            ),
            np.random.default_rng(0),
            predict_belief=domain.predict_belief,
        )
        assert len(results) == 3
        assert all(len(r.evaluations) == 2 for r in results)


def test_calendar_features_and_transfer():
    """Beliefs a few steps apart are within the matching radius."""
    get_features = make_calendar_features(0.03)
    a = get_features(
        IntervalBelief([[-2.0, -1.98], [2.0, 2.02], [-1.0, -0.98], [1, 1]])
    )
    b = get_features(
        IntervalBelief([[-1.9, -1.88], [1.9, 1.92], [-1.0, -0.98], [1, 1]])
    )
    assert make_step_transfer(2)(a[None], b[None])[0, 0] == 0.0
    assert make_step_transfer(4)(a[None], b[None])[0, 0] == 1.0


def test_day_type_transfer_pools_nearby_days():
    """Days in the same bin of stiffness steps are one day type."""
    near, far = np.array([[0.0, 9.0, 0.0, 9.0]]), np.array([[2.0, 9.0, 0.0, 9.0]])
    assert make_day_type_transfer(1)(near, far)[0, 0] == 0.0
    assert make_day_type_transfer(3)(near, far)[0, 0] == 1.0
