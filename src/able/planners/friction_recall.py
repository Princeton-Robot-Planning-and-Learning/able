"""A friction planner that replays stored push plans while awake."""

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from able.belief_updaters.friction import FrictionBeliefUpdater
from able.beliefs.base import Belief
from able.beliefs.particles import ParticleBelief
from able.envs.calendar import ExerciseTask
from able.envs.friction.model import NO_PUSH, FrictionModel, FrictionState, FrictionTask
from able.envs.friction.pomdp import GOAL, HOLE, PuckPushingModel
from able.envs.friction.world import PuckWorld, Push
from able.models.base import ConditionalModel, Dataset
from able.models.exact_match_cache import ExactMatchCache
from able.planners.base import TrainablePlanner
from able.planners.pomcpow import FrictionPOMCPOWPlanner, POMCPOWConfig
from able.policies.base import Policy
from able.structs import Budget, PlanningFailure

# Stored plans are padded with NaN to this many pushes.
MAX_PLAN_PUSHES = 15
# Each push: heading, speed, stance, and where the puck stopped (x, y).
PUSH_DIM = 5


@dataclass(frozen=True, eq=False)
class RecallParams:
    """The plan cache, whether to search for a training plan instead of replaying a
    stored one, and how: POMCPOW simulations per push and attempts with new random
    numbers. A replayed push may turn by up to max_turn (rad) to aim at where its
    puck stopped when it was planned. With a tube (m), the plan is followed only
    while each push leaves the puck within the tube of where it stopped when
    planned. Robust training plans search each push under the whole training
    belief, rather than its mean frictions alone. With finish, a training plan
    takes a finishing shot (see finishing_shot()) whenever one stops the puck in
    the goal, and searches otherwise. With repair_sims, a replay that would stray
    more than repair_tol (m) from the plan's stops, hit a hole or end outside the
    goal is finished by POMCPOW with repair_sims simulations a push, a share
    repair_mix of its proposals aimed at the plan's remaining stops, searching at
    most repair_max_searches pushes, if it is given, before giving up. With no
    stored plan, the repair takes a finishing shot when one stops in the goal, as
    training plans do, and searches without aimed proposals otherwise. With
    awake_budget, planning a task while awake may use that many slides (see
    PuckWorld.num_slides), counting checks of the plan, before it gives up."""

    model: ConditionalModel = field(default_factory=ExactMatchCache)
    training: bool = False
    night_sims: int = 500
    night_attempts: int = 3
    max_turn: float = math.radians(20.0)
    tube: float | None = None
    robust: bool = False
    finish: bool = False
    repair_sims: int = 0
    repair_tol: float = 0.1
    repair_mix: float = 0.5
    repair_max_searches: int | None = None
    awake_budget: int | None = None


@dataclass(frozen=True)
class StoredPush:
    """A push of a stored plan, and where its puck stopped when it was planned."""

    angle: float
    speed: float
    stance: float | None
    stop: tuple[float, float]


def encode_plan(pushes: list[StoredPush]) -> NDArray[np.float64]:
    """The plan as one row, padded with NaN."""
    row = np.full((MAX_PLAN_PUSHES, PUSH_DIM), np.nan)
    for i, p in enumerate(pushes[:MAX_PLAN_PUSHES]):
        stance = np.nan if p.stance is None else p.stance
        row[i] = [p.angle, p.speed, stance, p.stop[0], p.stop[1]]
    return row.reshape(-1)


def decode_plan(row: NDArray[np.float64]) -> list[StoredPush]:
    """The plan that encode_plan() made."""
    pushes = []
    for angle, speed, stance, x, y in row.reshape(MAX_PLAN_PUSHES, PUSH_DIM):
        if np.isnan(angle):
            break
        pushes.append(
            StoredPush(
                float(angle),
                float(speed),
                None if np.isnan(stance) else float(stance),
                (float(x), float(y)),
            )
        )
    return pushes


@dataclass(frozen=True, eq=False)
class PlanKernelModel(ConditionalModel):
    """Predicts a task's plan as a kernel-weighted mean of its stored plans for
    similar days.

    The input's first num_exact_dims entries (the task) must match a stored plan's.
    Among those plans, each weighs exp(-d^2 / 2), where d is its distance to the
    input with every other entry scaled by its bandwidth. The heaviest plan is the
    template, and the mean is over the plans with as many pushes as it whose every
    stop lies within max_stop_gap (m) of the template's: speeds and stops by their
    weights, headings on the circle, and stances from the template. So plans that
    take another route never mix.
    """

    bandwidths: tuple[float, ...] = ()
    num_exact_dims: int = 1
    max_stop_gap: float = 0.4
    x: NDArray[np.float64] | None = None
    y: NDArray[np.float64] | None = None

    def fit(self, dataset: Dataset) -> "PlanKernelModel":
        """Keep the dataset's rows."""
        assert len(dataset) > 0, "Need at least one row"
        assert len(self.bandwidths) == dataset.x.shape[1] - self.num_exact_dims
        return replace(self, x=dataset.x.copy(), y=dataset.y.copy())

    def sample(
        self, x: NDArray[np.float64], num_samples: int, rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """The predicted plan for x as one row, or no rows if no plan matches."""
        del rng  # unused because the prediction is deterministic
        if self.x is None or self.y is None or num_samples < 1:
            return np.zeros((0, 0))
        k = self.num_exact_dims
        same = np.all(np.isclose(self.x[:, :k], x[:k]), axis=1)
        if not same.any():
            return np.zeros((0, 0))
        xs, ys = self.x[same], self.y[same]
        scaled = (xs[:, k:] - x[k:]) / np.asarray(self.bandwidths)
        weights = np.exp(-0.5 * np.einsum("ij,ij->i", scaled, scaled))
        plans = ys.reshape(len(ys), MAX_PLAN_PUSHES, PUSH_DIM)
        template = plans[int(np.argmax(weights))]
        num_pushes = int((~np.isnan(template[:, 0])).sum())
        lengths = (~np.isnan(plans[:, :, 0])).sum(axis=1)
        gaps = np.linalg.norm(
            plans[:, :num_pushes, 3:5] - template[None, :num_pushes, 3:5], axis=2
        )
        compatible = (lengths == num_pushes) & np.all(
            np.nan_to_num(gaps, nan=np.inf) <= self.max_stop_gap, axis=1
        )
        w = weights[compatible] / weights[compatible].sum()
        chosen = plans[compatible][:, :num_pushes]
        mean = template.copy()
        angles = chosen[:, :, 0]
        mean[:num_pushes, 0] = np.arctan2(w @ np.sin(angles), w @ np.cos(angles))
        mean[:num_pushes, 1] = w @ chosen[:, :, 1]
        mean[:num_pushes, 3] = w @ chosen[:, :, 3]
        mean[:num_pushes, 4] = w @ chosen[:, :, 4]
        return mean.reshape(1, -1)


class FrictionReplayPolicy(Policy[FrictionState, Push]):
    """Replays a stored plan: push k goes at its stored speed, turned to stop as
    near as the believed frictions predict to where it stopped when planned. After
    the plan's pushes, or once the puck stops farther than the tube from where the
    plan's last push left it, it does nothing."""

    def __init__(
        self,
        planner: "FrictionRecallPlanner",
        pushes: list[StoredPush],
        frictions: NDArray[np.float64],
        goal: tuple[float, float],
        max_turn: float,
        tube: float | None = None,
        budget: "_SlideBudget | None" = None,
    ) -> None:
        self.pushes = pushes
        self._planner = planner
        self._frictions = frictions
        self._goal = goal
        self._max_turn = max_turn
        self._tube = tube
        self._budget = _SlideBudget(None) if budget is None else budget

    def get_action(self, state: FrictionState) -> Push:
        with self._budget:
            return self._get_action(state)

    def _get_action(self, state: FrictionState) -> Push:
        if state.ended or state.pushes >= len(self.pushes) or self._budget.spent_out:
            return NO_PUSH
        if self._tube is not None and state.pushes > 0:
            planned = np.array(self.pushes[state.pushes - 1].stop)
            if np.linalg.norm(state.puck_array - planned) > self._tube:
                return NO_PUSH
        push = self._planner.aim(
            state.puck_array,
            self.pushes[state.pushes],
            self._frictions,
            self._goal,
            self._max_turn,
        )
        return NO_PUSH if push is None else push

    def get_planning_stats(self) -> dict[str, float]:
        return {
            "num_sims": 1.0,
            "plan_pushes": float(len(self.pushes)),
            "slides": float(self._budget.spent),
            "plan_steps": float(self._budget.plan_steps),
        }


class _SlideBudget:
    """Slides spent planning a task, counted while it is entered, against a limit
    (None for none)."""

    def __init__(self, limit: int | None, spent: int = 0) -> None:
        self.limit = limit
        self.spent = spent
        self.plan_steps = math.nan
        self._start = 0

    @property
    def spent_out(self) -> bool:
        """Whether the slides are used up."""
        return self.limit is not None and self.spent >= self.limit

    def __enter__(self) -> "_SlideBudget":
        self._start = PuckWorld.num_slides
        return self

    def __exit__(self, *args: Any) -> None:
        self.spent += PuckWorld.num_slides - self._start


def _nearest_steps(model: ConditionalModel, x: NDArray[np.float64]) -> float:
    """Grid steps, summed over the other entries, from x to the nearest stored plan
    of the same task, or NaN if there is none."""
    if isinstance(model, ExactMatchCache):
        k = model.num_exact_dims
        key = model.get_key(x)
        steps = [
            sum(abs(a - b) for a, b in zip(other[k:], key[k:]))
            for other in model.entries
            if other[:k] == key[:k]
        ]
        return float(min(steps)) if steps else math.nan
    if isinstance(model, PlanKernelModel) and model.x is not None:
        k = model.num_exact_dims
        same = np.all(np.isclose(model.x[:, :k], x[:k]), axis=1)
        if not same.any():
            return math.nan
        scaled = (model.x[same, k:] - x[k:]) / np.asarray(model.bandwidths)
        return float(np.abs(np.round(scaled)).sum(axis=1).min())
    return math.nan


class _PlanProposer:
    """POMCPOW proposals that, with probability mix, aim at one of a plan's stops
    with that push's speed, jittered, and otherwise come from the POMDP's sampler."""

    def __init__(
        self, pomdp: PuckPushingModel, pushes: list[StoredPush], mix: float
    ) -> None:
        self._pomdp = pomdp
        self._pushes = pushes
        self._mix = mix

    def __call__(
        self,
        state: Any,
        states: Any,
        tried: Any,
        rng: np.random.Generator,
    ) -> Push | None:
        del states  # unused because proposals depend on the sampled state
        phys = self._pomdp.world.physics
        if self._pushes and rng.random() < self._mix:
            puck = state.puck_array
            for _ in range(4):
                stored = self._pushes[int(rng.integers(len(self._pushes)))]
                angle = math.atan2(stored.stop[1] - puck[1], stored.stop[0] - puck[0])
                angle = math.remainder(angle + rng.normal(0.0, 0.05), math.tau)
                stance = self._pomdp._sample_stance(puck, angle, rng)
                if stance is None:
                    continue
                speed = stored.speed * math.exp(rng.normal(0.0, 0.15))
                speed = min(max(speed, phys.min_speed), phys.max_speed)
                limit = phys.max_stance
                push = Push(
                    round(angle, 4),
                    round(speed, 4),
                    min(max(round(stance, 4), -limit), limit),
                )
                if push not in tried:
                    return push
        return self._pomdp.propose(state, tried, rng)


class FrictionRepairPolicy(Policy[FrictionState, Push]):
    """Replays the first keep pushes of a stored plan, each aimed as in aim(), then
    searches each later push with POMCPOW under the believed frictions."""

    def __init__(
        self,
        planner: "FrictionRecallPlanner",
        pushes: list[StoredPush],
        keep: int,
        frictions: NDArray[np.float64],
        goal: tuple[float, float],
        params: RecallParams,
        rng: np.random.Generator,
        budget: _SlideBudget | None = None,
    ) -> None:
        self.pushes = pushes
        self._keep = keep
        self._budget = _SlideBudget(None) if budget is None else budget
        self._planner = planner
        self._frictions = frictions
        self._goal = goal
        self._params = params
        self._rng = rng
        self._belief = ParticleBelief(frictions[None], frictions * 0.5, frictions * 2.0)
        self._proposer = (
            _PlanProposer(
                planner.pomdp, pushes[keep:] or pushes[-1:], params.repair_mix
            )
            if pushes
            else None
        )
        self._searches = 0
        self._shots = 0

    def get_action(self, state: FrictionState) -> Push:
        with self._budget:
            return self._get_action(state)

    def _get_action(self, state: FrictionState) -> Push:
        horizon = self._planner.pomdp.max_pushes
        if state.ended or state.pushes >= horizon or self._budget.spent_out:
            return NO_PUSH
        if state.pushes < self._keep:
            push = self._planner.aim(
                state.puck_array,
                self.pushes[state.pushes],
                self._frictions,
                self._goal,
                self._params.max_turn,
            )
            return NO_PUSH if push is None else push
        cap = self._params.repair_max_searches
        if cap is not None and self._searches >= cap:
            return NO_PUSH
        if not self.pushes:
            shot = self._planner.finishing_shot(
                state.puck_array, self._frictions, self._goal
            )
            if shot is not None:
                self._shots += 1
                return shot
        config = POMCPOWConfig(
            num_sims=self._params.repair_sims, max_depth=horizon - state.pushes
        )
        self._searches += 1
        try:
            push, _ = self._planner.searcher.search(
                state, self._belief, config, self._rng, proposer=self._proposer
            )
        except PlanningFailure:
            return NO_PUSH
        return NO_PUSH if push is None else push

    def get_planning_stats(self) -> dict[str, float]:
        return {
            "num_sims": 1.0 + self._searches * self._params.repair_sims,
            "plan_pushes": float(len(self.pushes)),
            "replayed_pushes": float(self._keep),
            "repair_searches": float(self._searches),
            "finishing_shots": float(self._shots),
            "slides": float(self._budget.spent),
            "plan_steps": float(self._budget.plan_steps),
        }


class FrictionRecallPlanner(
    TrainablePlanner[
        FrictionState, Push, FrictionTask, NDArray[np.float64], RecallParams
    ]
):
    """Plans by replaying the stored plan for the same task whose day is nearest.

    While awake it looks up the plan for the task's exercise and the belief's
    features and replays it under the believed frictions (their mean), each push
    turned toward where it stopped when planned. It returns the replay if the puck
    stops in the goal, which counts as one iteration of the budget. Otherwise
    planning fails, since nothing else is cheap enough.

    Training plans (see get_training_params()) run POMCPOW one push at a time under
    the training belief's mean frictions alone, and keep the pushes and where the
    puck stopped if they reach the goal and their replay does too, trying again
    with new random numbers up to night_attempts times. The random numbers come
    from the exercise and the belief's features, so a training plan does not depend
    on when it is made or on who makes it. With plan_dir, plans are stored there and
    reused for the same features and believed frictions.

    get_features gives the model's input for a task under a belief, and starts with
    the exercise.
    """

    def __init__(
        self,
        model: FrictionModel,
        get_features: Callable[
            [FrictionTask, Belief[NDArray[np.float64]]], NDArray[np.float64]
        ],
        default_params: RecallParams,
        seed: int = 0,
        plan_dir: str | Path | None = None,
    ) -> None:
        self._model = model
        self._get_features = get_features
        self._default_params = default_params
        self._seed = seed
        self._plan_dir = None if plan_dir is None else Path(plan_dir)
        self.pomdp = PuckPushingModel(
            model.world, rewards=model.rewards, max_pushes=model.horizon
        )
        self._searcher = FrictionPOMCPOWPlanner(
            model, FrictionBeliefUpdater(model.world)
        )

    @property
    def searcher(self) -> FrictionPOMCPOWPlanner:
        """The POMCPOW planner that training plans and repairs search with."""
        return self._searcher

    def get_default_params(self) -> RecallParams:
        return self._default_params

    def get_model(self, params: RecallParams) -> ConditionalModel:
        return params.model

    def set_model(self, params: RecallParams, model: ConditionalModel) -> RecallParams:
        return replace(params, model=model)

    def get_training_params(self, params: RecallParams) -> RecallParams:
        return replace(params, training=True)

    def get_plan_examples(
        self,
        task: FrictionTask,
        belief: Belief[NDArray[np.float64]],
        policy: Policy[FrictionState, Push],
    ) -> Dataset:
        assert isinstance(policy, FrictionReplayPolicy), "Need a plan from plan()"
        return Dataset(
            x=self._get_features(task, belief)[None],
            y=encode_plan(policy.pushes)[None],
            costs=np.zeros(1),
            groups=np.zeros(1, dtype=np.int64),
        )

    def plan(
        self,
        task: FrictionTask,
        belief: Belief[NDArray[np.float64]],
        params: RecallParams,
        budget: Budget,
        rng: np.random.Generator,
    ) -> Policy[FrictionState, Push]:
        assert isinstance(belief, ParticleBelief), "Need a ParticleBelief"
        assert isinstance(task, ExerciseTask), "Need an exercise"
        if params.training:
            return self._plan_for_training(task, belief, params)
        return self._recall(task, belief, params, rng)

    def predict_stop(
        self,
        puck: NDArray[np.float64],
        push: Push,
        frictions: NDArray[np.float64],
        goal: tuple[float, float],
    ) -> tuple[NDArray[np.float64], int] | None:
        """Where a push leaves the puck under the frictions, and whether it ends in
        the goal (GOAL), a hole (HOLE) or neither (0), or None if it is infeasible."""
        world = self._model.world
        if not world.push_feasible(puck, push.angle, push.stance):
            return None
        station = world.push_station(puck, push.angle, push.stance)
        result = world.slide(
            world.release_point(puck, push.angle),
            push.speed,
            push.angle,
            frictions,
            robot=world.strike_end(station, puck, push.angle),
        )
        if result.hole is not None:
            return result.stop, HOLE
        if world.in_goal(result.stop, goal):
            return result.stop, GOAL
        return world.shed(result.stop, goal), 0

    def aim(
        self,
        puck: NDArray[np.float64],
        stored: StoredPush,
        frictions: NDArray[np.float64],
        goal: tuple[float, float],
        max_turn: float,
    ) -> Push | None:
        """The stored push at its speed, turned by up to max_turn so that the
        frictions stop the puck nearest where it stopped when planned, keeping clear
        of holes; or None if no turn is feasible."""
        target = np.array(stored.stop)
        stances = [stored.stance] + sorted(
            (float(s) for s in self.pomdp.stances),
            key=lambda s: abs(s - (stored.stance or 0.0)),
        )

        def score(turn: float) -> tuple[float, Push | None]:
            angle = stored.angle + turn
            for stance in stances:
                push = Push(angle, stored.speed, stance)
                outcome = self.predict_stop(puck, push, frictions, goal)
                if outcome is None:
                    continue
                stop, kind = outcome
                if kind == HOLE:
                    return math.inf, push
                return float(np.linalg.norm(stop - target)), push
            return math.inf, None

        def rank(cost: float, turn: float) -> tuple[float, float]:
            # Stops within a centimeter are equally good, and smaller turns better.
            return (round(cost, 2) if math.isfinite(cost) else math.inf, abs(turn))

        # The stored push itself, if it already stops where planned, is the best any
        # turn can do, so the search is skipped.
        cost, push = score(0.0)
        if push is not None and rank(cost, 0.0) == (0.0, 0.0):
            return push
        best: tuple[tuple[float, float], Push | None, float] = (
            (math.inf, math.inf),
            None,
            0.0,
        )
        coarse = np.radians(2.0)
        turns = np.arange(0.0, max_turn + 1e-9, coarse)
        for turn in np.concatenate([turns, -turns[1:]]):
            cost, push = score(float(turn))
            if push is not None and rank(cost, turn) < best[0]:
                best = (rank(cost, turn), push, float(turn))
        if best[1] is None:
            return None
        center = best[2]
        for turn in center + np.radians(np.arange(-2.0, 2.0 + 1e-9, 0.1)):
            if abs(turn) > max_turn + 1e-9:
                continue
            cost, push = score(float(turn))
            if push is not None and rank(cost, turn) < best[0]:
                best = (rank(cost, turn), push, float(turn))
        return best[1]

    def _recall(
        self,
        task: FrictionTask,
        belief: ParticleBelief,
        params: RecallParams,
        rng: np.random.Generator,
    ) -> Policy[FrictionState, Push]:
        """The stored plan for the nearest day, if it replays to the goal; with
        repair_sims, otherwise its pushes up to the first that strays, then a
        repair (see FrictionRepairPolicy)."""
        x = self._get_features(task, belief)
        proposals = params.model.sample(x, 1, rng)
        pushes = decode_plan(proposals[0]) if len(proposals) else []
        frictions = np.asarray(belief.mean)
        budget = _SlideBudget(params.awake_budget)
        budget.plan_steps = _nearest_steps(params.model, x)
        with budget:
            replays = bool(pushes) and self.replays(task, pushes, frictions, params)
        if replays:
            return FrictionReplayPolicy(
                self,
                pushes,
                frictions,
                task.goal,
                params.max_turn,
                params.tube,
                budget,
            )
        if params.repair_sims <= 0:
            if not pushes:
                raise PlanningFailure(
                    "No stored plan for the exercise", {"num_sims": 1.0}
                )
            raise PlanningFailure(
                "The stored plan does not reach the goal", {"num_sims": 1.0}
            )
        with budget:
            keep = self._replayable(task, pushes, frictions, params)
        return FrictionRepairPolicy(
            self, pushes, keep, frictions, task.goal, params, rng, budget
        )

    def _replayable(
        self,
        task: FrictionTask,
        pushes: list[StoredPush],
        frictions: NDArray[np.float64],
        params: RecallParams,
    ) -> int:
        """How many of the plan's pushes, each aimed, stop within repair_tol of
        where they stopped when planned, without a hole, before the first that
        does not."""
        puck = task.initial_state.puck_array
        for k, stored in enumerate(pushes):
            push = self.aim(puck, stored, frictions, task.goal, params.max_turn)
            outcome = (
                None
                if push is None
                else self.predict_stop(puck, push, frictions, task.goal)
            )
            if outcome is None or outcome[1] == HOLE:
                return k
            if np.linalg.norm(outcome[0] - np.array(stored.stop)) > params.repair_tol:
                return k
            puck = outcome[0]
        return len(pushes)

    def replays(
        self,
        task: FrictionTask,
        pushes: list[StoredPush],
        frictions: NDArray[np.float64],
        params: RecallParams,
    ) -> bool:
        """Whether the plan, each push aimed (see aim()), stops the puck in the goal
        under the frictions, staying within the tube if there is one."""
        puck = task.initial_state.puck_array
        for stored in pushes:
            push = self.aim(puck, stored, frictions, task.goal, params.max_turn)
            outcome = (
                None
                if push is None
                else self.predict_stop(puck, push, frictions, task.goal)
            )
            if outcome is None or outcome[1] == HOLE:
                return False
            puck = outcome[0]
            if outcome[1] == GOAL:
                return True
            off = np.linalg.norm(puck - np.array(stored.stop))
            if params.tube is not None and off > params.tube:
                return False
        return False

    def _plan_path(
        self, key: tuple[int, ...], frictions: NDArray[np.float64]
    ) -> Path | None:
        """Where the plan for a task and day type under these frictions is stored."""
        if self._plan_dir is None:
            return None
        digest = hashlib.sha1(frictions.tobytes()).hexdigest()[:12]
        return self._plan_dir / f"plan_{'_'.join(str(k) for k in key)}_{digest}.json"

    def _plan_for_training(
        self, task: ExerciseTask, belief: ParticleBelief, params: RecallParams
    ) -> FrictionReplayPolicy:
        frictions = np.asarray(np.round(belief.mean, 6), dtype=np.float64)
        features = self._get_features(task, belief)
        key = tuple(int(v) for v in np.round(features * 1000))
        # Days whose frictions are as first believed keep the random numbers they
        # had before corrections were part of the features.
        num_zones = (len(key) - 1) // 2
        if not any(key[1 + num_zones :]):
            key = key[: 1 + num_zones]
        path = self._plan_path(key, frictions)
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["pushes"] is None:
                raise PlanningFailure("No training plan reached the goal")
            pushes = [
                StoredPush(p[0], p[1], p[2], (p[3], p[4])) for p in data["pushes"]
            ]
            return FrictionReplayPolicy(
                self, pushes, frictions, task.goal, params.max_turn
            )
        found: list[StoredPush] | None = None
        for attempt in range(params.night_attempts):
            rng = np.random.default_rng(
                [self._seed, attempt, *(v + 10**6 for v in key)]
            )
            found = self._search(
                task,
                frictions,
                params.night_sims,
                rng,
                belief if params.robust else None,
                params.finish,
            )
            if found is not None and self.replays(task, found, frictions, params):
                break
            found = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = (
                None
                if found is None
                else [[p.angle, p.speed, p.stance, p.stop[0], p.stop[1]] for p in found]
            )
            tmp = path.with_suffix(f".{np.random.default_rng().integers(2**31)}.tmp")
            tmp.write_text(json.dumps({"pushes": rows}), encoding="utf-8")
            tmp.replace(path)
        if found is None:
            raise PlanningFailure("No training plan reached the goal")
        return FrictionReplayPolicy(self, found, frictions, task.goal, params.max_turn)

    def finishing_shot(
        self,
        puck: NDArray[np.float64],
        frictions: NDArray[np.float64],
        goal: tuple[float, float],
    ) -> Push | None:
        """The push that the frictions stop nearest the goal's center, among those
        within 30 degrees of the goal's direction, if any stops in the goal."""
        phys = self._model.world.physics
        toward = math.atan2(goal[1] - puck[1], goal[0] - puck[0])
        best: tuple[float, Push | None] = (math.inf, None)
        for turn in np.radians(np.arange(-30.0, 30.0 + 1e-9, 1.0)):
            for speed in np.linspace(phys.min_speed, phys.max_speed, 60):
                push = Push(round(toward + float(turn), 4), round(float(speed), 4))
                outcome = self.predict_stop(puck, push, frictions, goal)
                if outcome is None or outcome[1] != GOAL:
                    continue
                miss = float(np.linalg.norm(outcome[0] - np.asarray(goal)))
                if miss < best[0]:
                    best = (miss, push)
        return best[1]

    def _search(
        self,
        task: FrictionTask,
        frictions: NDArray[np.float64],
        num_sims: int,
        rng: np.random.Generator,
        belief: ParticleBelief | None = None,
        finish: bool = False,
    ) -> list[StoredPush] | None:
        """POMCPOW's feasible pushes under the frictions alone, or under the belief
        if it is given, and where the analytic slide (predict_stop()) says each
        leaves the puck under the frictions, if they reach the goal within the
        horizon. With finish, a finishing shot replaces the search when there is
        one. A push planned from a measured position may be infeasible from the true
        one and is left out."""
        horizon = self._model.horizon
        config = POMCPOWConfig(num_sims=num_sims, max_depth=horizon)
        if belief is None:
            belief = ParticleBelief(frictions[None], frictions * 0.5, frictions * 2.0)
        state = task.initial_state
        pushes: list[StoredPush] = []
        try:
            while not state.ended and state.pushes < horizon:
                push = None
                if finish:
                    push = self.finishing_shot(
                        np.array(state.true_puck), frictions, task.goal
                    )
                if push is None:
                    push, _ = self._searcher.search(state, belief, config, rng)
                if push is None:
                    return None
                predicted = self.predict_stop(
                    np.array(state.true_puck), push, frictions, task.goal
                )
                state = self._model.sample_next_state(state, push, frictions, rng)
                record = state.last_push
                if predicted is not None and record is not None and record.feasible:
                    stop = (float(predicted[0][0]), float(predicted[0][1]))
                    pushes.append(StoredPush(push.angle, push.speed, push.stance, stop))
        except PlanningFailure:
            return None
        return pushes if state.outcome == "goal" else None
