"""A learner that trains a planner's model on plans for chosen beliefs."""

import time
from typing import Any, Generic, Sequence

import numpy as np

from able.beliefs.base import Belief
from able.envs.base import FiniteTaskDistribution, TaskDistribution
from able.learners.base import Learner
from able.learners.belief_sources import BeliefSource
from able.models.base import Dataset
from able.parallel import WorkerContext, WorkerPool
from able.planners.base import TrainablePlanner
from able.structs import (
    Budget,
    HiddenParamsType,
    PlannerParamsType,
    PlanningFailure,
)

REFIT_TIMINGS = ("per_iteration", "per_sleep")


class ModelLearner(
    Learner[HiddenParamsType, PlannerParamsType],
    Generic[HiddenParamsType, PlannerParamsType],
):
    """Trains the planner's model on plans for training tasks under beliefs from a
    belief source.

    Each iteration of a sleep gets a belief from the belief source, plans for the
    training tasks under it, and adds the plans to the training data. By default
    the data accumulates across sleeps. One iteration of the budget is one
    training belief. The training tasks of a finite task distribution are all of
    its tasks. Other distributions draw num_training_tasks new tasks in each
    iteration.

    The model is fit to all of the data either after every iteration, so later
    iterations plan with what earlier ones learned, or once at the end of each
    sleep. Fitting always trains on all of the data, so the timing only changes
    which model each iteration plans with.

    The learner never sees the real environment: all of its data comes from
    planning. After max_sleeps sleeps, if set, the learner stops changing the
    parameters. With keep_only_last_sleep, each sleep starts from no data, as
    for a robot that can store only one night's plans.

    Given a pool, a sleep that refits once at its end and has a fixed number of
    iterations runs in parallel: the pool's workers make every draw of the belief
    source at once, this process chooses each iteration's training belief in
    order, and the workers then plan every iteration's training tasks at once.
    Each draw and each iteration's training tasks get their own random generator,
    spawned from the sleep's, so the result does not depend on the number of
    workers.
    """

    def __init__(
        self,
        planner: TrainablePlanner[Any, Any, Any, HiddenParamsType, PlannerParamsType],
        task_distribution: TaskDistribution[Any],
        belief_source: BeliefSource[HiddenParamsType, PlannerParamsType],
        planning_budget: Budget,
        refit: str = "per_iteration",
        max_sleeps: int | None = None,
        num_training_tasks: int = 8,
        keep_only_last_sleep: bool = False,
    ) -> None:
        assert refit in REFIT_TIMINGS, f"refit must be one of {REFIT_TIMINGS}"
        assert num_training_tasks > 0, "Need at least one training task"
        self._num_training_tasks = num_training_tasks
        self._planner = planner
        self._task_distribution = task_distribution
        self._belief_source = belief_source
        self._planning_budget = planning_budget
        self._refit = refit
        self._max_sleeps = max_sleeps
        self._dataset = Dataset.empty()
        self._num_sleeps = 0
        self._keep_only_last_sleep = keep_only_last_sleep

    @property
    def dataset(self) -> Dataset:
        """All of the training data so far."""
        return self._dataset

    @property
    def belief_source(self) -> BeliefSource[HiddenParamsType, PlannerParamsType]:
        """The source of the beliefs the learner trains under."""
        return self._belief_source

    def learn(
        self,
        belief: Belief[HiddenParamsType],
        params: PlannerParamsType,
        budget: Budget,
        rng: np.random.Generator,
        pool: WorkerPool | None = None,
    ) -> PlannerParamsType:
        """Train until the budget runs out and return parameters with the new
        model."""
        assert (
            budget.max_iterations is not None or budget.max_wall_time is not None
        ), "Learning needs a finite budget"
        if self._max_sleeps is not None and self._num_sleeps >= self._max_sleeps:
            return params
        self._num_sleeps += 1
        if self._keep_only_last_sleep:
            self._dataset = Dataset.empty()
        if (
            pool is not None
            and self._refit == "per_sleep"
            and budget.max_iterations is not None
            and budget.max_wall_time is None
        ):
            return self._learn_in_parallel(
                belief, params, budget.max_iterations, rng, pool
            )
        start_time = time.perf_counter()
        num_iterations = 0
        units = []
        while not budget.is_exhausted(time.perf_counter() - start_time, num_iterations):
            num_iterations += 1
            training_belief = self._belief_source.get_training_belief(
                num_iterations, belief, params, rng
            )
            tasks = self.draw_training_tasks(training_belief, rng)
            units.append((tasks, training_belief))
            examples = self.plan_tasks(tasks, training_belief, params, rng)
            self._dataset = Dataset.concatenate([self._dataset, examples])
            if self._refit == "per_iteration":
                params = self._fit(params)
        if self._refit == "per_sleep":
            params = self._fit(params)
        self._report_competence(units, params, rng)
        return params

    def _learn_in_parallel(
        self,
        belief: Belief[HiddenParamsType],
        params: PlannerParamsType,
        num_iterations: int,
        rng: np.random.Generator,
        pool: WorkerPool,
    ) -> PlannerParamsType:
        """One sleep of num_iterations iterations, with the training plans, and
        the draws if the belief source allows, made in the pool's workers. The
        training tasks are drawn here, so they come from this process's task
        distribution, which may change between days."""
        source = self._belief_source
        draw_rngs = rng.spawn(num_iterations * source.num_draws)
        draw_jobs = [(i + 1, belief, params, r) for i, r in enumerate(draw_rngs)]
        if source.draws_in_workers:
            draws = pool.map(_draw_in_worker, draw_jobs)
        else:
            draws = [source.draw(*job) for job in draw_jobs]
        training_beliefs = source.choose_all(draws, num_iterations, belief)
        plan_rngs = rng.spawn(num_iterations)
        tasks = [
            self.draw_training_tasks(b, r) for b, r in zip(training_beliefs, plan_rngs)
        ]
        examples = pool.map(
            _plan_tasks_in_worker,
            [
                (t, b, params, r)
                for t, b, r in zip(tasks, training_beliefs, plan_rngs, strict=True)
            ],
        )
        self._dataset = Dataset.concatenate([self._dataset, *examples])
        params = self._fit(params)
        self._report_competence(list(zip(tasks, training_beliefs)), params, rng, pool)
        return params

    def _report_competence(
        self,
        units: Sequence[tuple[list[Any], Belief[HiddenParamsType]]],
        params: PlannerParamsType,
        rng: np.random.Generator,
        pool: WorkerPool | None = None,
    ) -> None:
        """Tell the belief source the share of each unit's training tasks that
        the refit planner solves, if it checks."""
        if not self._belief_source.checks_competence or not units:
            return
        jobs = [(t, b, params, r) for (t, b), r in zip(units, rng.spawn(len(units)))]
        if pool is None:
            successes = [self.check_tasks(*job) for job in jobs]
        else:
            successes = pool.map(_check_tasks_in_worker, jobs)
        self._belief_source.observe_competence([b for _, b in units], successes)

    def check_tasks(
        self,
        tasks: Sequence[Any],
        belief: Belief[HiddenParamsType],
        params: PlannerParamsType,
        rng: np.random.Generator,
    ) -> float:
        """The share of the tasks the planner plans within the planning budget
        under the belief, with the parameters it plans with when awake."""
        solved = 0
        for task in tasks:
            try:
                self._planner.plan(task, belief, params, self._planning_budget, rng)
            except PlanningFailure:
                continue
            solved += 1
        return solved / max(len(tasks), 1)

    def _fit(self, params: PlannerParamsType) -> PlannerParamsType:
        if len(self._dataset) == 0:
            return params
        model = self._planner.get_model(params)
        return self._planner.set_model(params, model.fit(self._dataset))

    def _get_training_tasks(self, rng: np.random.Generator) -> list[Any]:
        if isinstance(self._task_distribution, FiniteTaskDistribution):
            return list(self._task_distribution.get_tasks())
        return [
            self._task_distribution.sample(rng) for _ in range(self._num_training_tasks)
        ]

    def draw_training_tasks(
        self, belief: Belief[HiddenParamsType], rng: np.random.Generator
    ) -> list[Any]:
        """The tasks to plan for under a training belief. Tasks that depend on the
        hidden parameters are drawn given parameters sampled from the belief."""
        if self._task_distribution.depends_on_hidden_params:
            return [
                self._task_distribution.given(belief.sample(rng)).sample(rng)
                for _ in range(self._num_training_tasks)
            ]
        return self._get_training_tasks(rng)

    def plan_training_tasks(
        self,
        belief: Belief[HiddenParamsType],
        params: PlannerParamsType,
        rng: np.random.Generator,
    ) -> Dataset:
        """Plan for the training tasks under the belief (see
        draw_training_tasks()), with the planner's training parameters, and
        return the planner's rows."""
        return self.plan_tasks(
            self.draw_training_tasks(belief, rng), belief, params, rng
        )

    def plan_tasks(
        self,
        tasks: Sequence[Any],
        belief: Belief[HiddenParamsType],
        params: PlannerParamsType,
        rng: np.random.Generator,
    ) -> Dataset:
        """Plan for the tasks under the belief, with the planner's training
        parameters, and return the planner's rows."""
        params = self._planner.get_training_params(params)
        examples = []
        for task in tasks:
            try:
                policy = self._planner.plan(
                    task, belief, params, self._planning_budget, rng
                )
            except PlanningFailure:
                continue
            examples.append(self._planner.get_plan_examples(task, belief, policy))
        return Dataset.concatenate(examples)


def _draw_in_worker(
    context: WorkerContext,
    index: int,
    belief: Belief[Any],
    params: Any,
    rng: np.random.Generator,
) -> Belief[Any]:
    """A worker's draw from its own copy of the learner's belief source."""
    learner = context.learner
    assert isinstance(learner, ModelLearner), "The worker's learner trains a model"
    return learner.belief_source.draw(index, belief, params, rng)


def _plan_tasks_in_worker(
    context: WorkerContext,
    tasks: Sequence[Any],
    belief: Belief[Any],
    params: Any,
    rng: np.random.Generator,
) -> Dataset:
    """A worker's training plans for the tasks under one training belief, with
    its own copy of the learner."""
    learner = context.learner
    assert isinstance(learner, ModelLearner), "The worker's learner trains a model"
    return learner.plan_tasks(tasks, belief, params, rng)


def _check_tasks_in_worker(
    context: WorkerContext,
    tasks: Sequence[Any],
    belief: Belief[Any],
    params: Any,
    rng: np.random.Generator,
) -> float:
    """A worker's check_tasks(), with its own copy of the learner."""
    learner = context.learner
    assert isinstance(learner, ModelLearner), "The worker's learner trains a model"
    return learner.check_tasks(tasks, belief, params, rng)
