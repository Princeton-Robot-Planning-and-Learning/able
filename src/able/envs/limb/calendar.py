"""A person whose limb is stiffer on some days than on others, following a calendar
that the robot knows.

Each day, each active motion has a stiffness, and its range of motion shrinks by it.
The person's routine is a list of exercises. An exercise starts from the same posture
every day and moves the limb to a goal that lies a fixed distance short of each of
the day's limits, so its goal moves with the range of motion, and a plan for one day
reaches another day's goal only if the days are alike.

People come from limb_calendar_people.json. Their exercises were drawn and checked
offline: the robot plans and completes each of them with the limits at their loosest,
at their stiffest, and with each motion at its stiffest.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from pybullet_helpers.geometry import Pose, SE2Pose

from able.beliefs.base import Belief
from able.beliefs.range_of_motion import RangeOfMotionBelief
from able.envs.base import Domain, FiniteTaskDistribution, TaskDistribution
from able.envs.calendar import (
    ExerciseTask,
    ExerciseTaskDistribution,
    StiffnessCalendar,
    sample_calendar,
)
from able.envs.limb.human import LimbVariant, get_variant
from able.envs.limb.model import LimbModel, LimbState, LimbTask
from able.envs.limb.query import LimbQuery, QueryModel, QueryOutcome
from able.envs.limb.sim import CoupledState, GraspFrame
from able.envs.simulated import SimulatedEnvironment

PEOPLE_PATH = Path(__file__).with_name("limb_calendar_people.json")

LimbCalendarDomain = Domain[
    LimbState,
    NDArray[np.float64],
    LimbTask,
    NDArray[np.float64],
    LimbQuery,
    QueryOutcome,
]


@dataclass(frozen=True, eq=False)
class LimbExercise:
    """An exercise: the state the limb and robot start from, and how far short of
    each motion's limit the goal lies (rad)."""

    start: CoupledState
    short_of_limit: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class LimbPerson:
    """A person's loosest range of motion, as a scale per active motion, and their
    exercises."""

    variant: str
    loosest: NDArray[np.float64]
    exercises: tuple[LimbExercise, ...]


def coupled_to_json(state: CoupledState) -> dict[str, Any]:
    """The state as JSON data."""
    frame = state.grasp_frame
    return {
        "base": [state.base_pose.x, state.base_pose.y, state.base_pose.rot],
        "robot_positions": list(state.robot_positions),
        "robot_velocities": list(state.robot_velocities),
        "limb_positions": list(state.limb_positions),
        "limb_velocities": list(state.limb_velocities),
        "grasp": (
            None
            if frame is None
            else {
                "parent": [*frame.parent.position, *frame.parent.orientation],
                "child": [*frame.child.position, *frame.child.orientation],
                "max_force": frame.max_force,
                "erp": frame.erp,
            }
        ),
    }


def coupled_from_json(data: dict[str, Any]) -> CoupledState:
    """The state that coupled_to_json() made."""

    def pose(values: Sequence[float]) -> Pose:
        x, y, z, a, b, c, d = values
        return Pose((x, y, z), (a, b, c, d))

    grasp = data["grasp"]
    return CoupledState(
        base_pose=SE2Pose(*data["base"]),
        robot_positions=tuple(data["robot_positions"]),
        robot_velocities=tuple(data["robot_velocities"]),
        limb_positions=tuple(data["limb_positions"]),
        limb_velocities=tuple(data["limb_velocities"]),
        grasp_frame=(
            None
            if grasp is None
            else GraspFrame(
                pose(grasp["parent"]),
                pose(grasp["child"]),
                grasp["max_force"],
                grasp["erp"],
            )
        ),
    )


@lru_cache(maxsize=1)
def _load_people(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def load_person(index: int, path: Path = PEOPLE_PATH) -> LimbPerson:
    """The person with the index."""
    people = _load_people(path)
    if str(index) not in people:
        raise KeyError(f"No person {index} in {path.name}; have {sorted(people)}")
    data = people[str(index)]
    return LimbPerson(
        variant=data["variant"],
        loosest=np.array(data["loosest"]),
        exercises=tuple(
            LimbExercise(coupled_from_json(e["start"]), np.array(e["short_of_limit"]))
            for e in data["exercises"]
        ),
    )


class LimbCalendarTaskDistribution(ExerciseTaskDistribution):
    """The person's routine on a calendar of stiffness, whose tasks are one per
    exercise under today's range of motion, which get_true_scales() gives the
    harness. Beliefs are RangeOfMotionBeliefs over today's scales, and a midpoint
    is each limit's angle (rad)."""

    def __init__(
        self,
        model: LimbModel,
        person: LimbPerson,
        calendar: StiffnessCalendar,
        get_true_scales: Callable[[], NDArray[np.float64]],
        drift_step: float = 0.0,
        drift_prob: float = 0.0,
    ) -> None:
        self._model = model
        self._person = person
        self._calendar = calendar
        # Each day, each motion's stiffness moves off the calendar by drift_step
        # (rad) with probability drift_prob, without the robot being told.
        self._drift_step = drift_step
        self._drift_prob = drift_prob
        self._drift_stddev = drift_step * np.sqrt(drift_prob)
        self._get_true_scales = get_true_scales
        self._day = 0
        self._variant: LimbVariant = model.variant
        self._magnitudes = self._variant.default_magnitudes
        # The inactive joints rest where the first exercise starts.
        self._nominal = np.array(person.exercises[0].start.limb_positions)
        super().__init__(self._make_tasks(get_true_scales()))

    @property
    def num_exercises(self) -> int:
        return len(self._person.exercises)

    @property
    def day(self) -> int:
        """The current day, counted from 0."""
        return self._day

    def get_goal(
        self, exercise: int, scales: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """The goal of an exercise under a range of motion: each active joint its
        distance short of the limit, and the others where the exercise starts."""
        spec = self._person.exercises[exercise]
        positions = np.array(spec.start.limb_positions, dtype=np.float64)
        low, high = self._variant.get_joint_limits(scales)
        for i, (joint, sign) in enumerate(
            zip(self._variant.active_joints, self._variant.active_signs, strict=True)
        ):
            limit = high[joint] if sign > 0 else low[joint]
            positions[joint] = limit - sign * spec.short_of_limit[i]
        return positions

    def _make_task(self, exercise: int, scales: NDArray[np.float64]) -> LimbTask:
        goal = self.get_goal(exercise, scales)
        state = self._model.get_initial_state(
            self._person.exercises[exercise].start, goal
        )
        return ExerciseTask(initial_state=state, goal=goal, exercise=exercise)

    def _make_tasks(self, scales: NDArray[np.float64]) -> list[LimbTask]:
        return [self._make_task(e, scales) for e in range(len(self._person.exercises))]

    def given(self, hidden_params: Any) -> TaskDistribution[Any]:
        """The routine's tasks under this range of motion."""
        return FiniteTaskDistribution(self._make_tasks(np.asarray(hidden_params)))

    def get_distance(self, a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        # The limb's distance to a goal sums over its joints.
        return float(np.abs(a - b).sum())

    def get_midpoint(self, belief: Belief[Any]) -> NDArray[np.float64]:
        assert isinstance(belief, RangeOfMotionBelief), "Need a RangeOfMotionBelief"
        return np.asarray(belief.mean * self._magnitudes)

    def get_task(self, exercise: int, midpoint: NDArray[np.float64]) -> LimbTask:
        return self._make_task(exercise, midpoint / self._magnitudes)

    def round_exercise(
        self, exercise: int, belief: Belief[Any]
    ) -> tuple[LimbTask, RangeOfMotionBelief]:
        """The exercise under a belief whose midpoint limits are rounded to a
        milliradian, and that belief. Beliefs about the same day reached by different
        arithmetic differ in their last digits, which are enough to change a search
        through contact, and round to the same belief here."""
        assert isinstance(belief, RangeOfMotionBelief), "Need a RangeOfMotionBelief"
        midpoint = np.round(self.get_midpoint(belief), 3)
        mean = midpoint / self._magnitudes

        def move(bound: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(mean + np.round(bound - belief.mean, 6))

        rounded = RangeOfMotionBelief(
            mean=mean,
            stddev=np.round(belief.stddev, 6),
            low=move(belief.low),
            high=move(belief.high),
            floor=move(belief.floor),
        )
        return self.get_task(exercise, midpoint), rounded

    def start_day(self, rng: np.random.Generator) -> None:
        self._day += 1
        super().__init__(self._make_tasks(self._get_true_scales()))

    def _shift_belief(
        self, belief: Belief[Any], change: NDArray[np.float64], days: int
    ) -> RangeOfMotionBelief:
        """The belief after every limit moves inward by a change (rad), widened by
        days of drift off the calendar."""
        assert isinstance(belief, RangeOfMotionBelief), "Need a RangeOfMotionBelief"
        delta = change / self._magnitudes
        widening = days * (self._drift_stddev / self._magnitudes) ** 2
        return RangeOfMotionBelief(
            mean=belief.mean - delta,
            stddev=np.sqrt(belief.stddev**2 + widening),
            low=belief.low - delta,
            high=belief.high - delta,
            floor=belief.floor - delta,
        )

    def forecast(self, belief: Belief[Any], days_ahead: int) -> RangeOfMotionBelief:
        return self.advance(belief, 0, days_ahead)

    def advance(self, belief: Belief[Any], start: int, end: int) -> RangeOfMotionBelief:
        """A belief about the day start days from now, moved to the day end days
        from now."""
        change = self._calendar.get(self._day + end) - self._calendar.get(
            self._day + start
        )
        return self._shift_belief(belief, change, end - start)

    def advance_truth(
        self,
        scales: NDArray[np.float64],
        start: int,
        end: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """The scales of the day start days from now, moved to the day end days
        from now by the calendar and by jumps off it, drawn as the person makes
        them."""
        scales = np.array(scales, dtype=np.float64)
        for day in range(self._day + start + 1, self._day + end + 1):
            change = self._calendar.get(day) - self._calendar.get(day - 1)
            moves = rng.random(len(scales)) < self._drift_prob
            signs = rng.choice([-1.0, 1.0], size=len(scales))
            change = change + moves * signs * self._drift_step
            scales = scales - change / self._magnitudes
        return scales

    def predict_today(self, belief: Belief[Any]) -> RangeOfMotionBelief:
        """What a belief about yesterday's range of motion becomes today."""
        assert self._day > 0, "The first day has no yesterday"
        change = self._calendar.get(self._day) - self._calendar.get(self._day - 1)
        return self._shift_belief(belief, change, 1)


class _LimbCalendarDrift:
    """Moves the true scales to the next day's, counting its own days."""

    def __init__(
        self, calendar: StiffnessCalendar, magnitudes: NDArray[np.float64]
    ) -> None:
        self._calendar = calendar
        self._magnitudes = magnitudes
        self._day = 0

    def __call__(
        self, scales: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        del rng  # unused because the calendar is fixed
        before = self._calendar.get(self._day)
        self._day += 1
        change = self._calendar.get(self._day) - before
        return np.asarray(scales - change / self._magnitudes)


def _wander(
    calendar: StiffnessCalendar,
    step: float,
    prob: float,
    max_stiffness: float,
    rng: np.random.Generator,
) -> StiffnessCalendar:
    """The calendar with each motion wandering off it from day 1 on: each day it
    moves by step up or down with probability prob, and stays there, within the
    range."""
    stiffness = calendar.stiffness
    off = np.zeros(stiffness.shape[1])
    days = [stiffness[0]]
    for known in stiffness[1:]:
        moves = rng.random(len(off)) < prob
        off = off + moves * step * rng.choice([-1.0, 1.0], size=len(off))
        true = np.clip(known + off, 0.0, max_stiffness)
        off = true - known
        days.append(true)
    return StiffnessCalendar(np.array(days))


def make_limb_calendar_domain(
    seed: int,
    calendar: str = "uneven",
    step: float = 0.06,
    max_stiffness: float = 0.3,
    num_days: int = 60,
    survey_stddev: float = 0.02,
    grid: float | None = 0.03,
    horizon: int = 300,
    people_path: Path = PEOPLE_PATH,
    calendar_seed: int = 0,
    max_offset: int = 0,
    drift_step: float = 0.0,
    drift_prob: float = 0.0,
    prior: str = "survey",
    query_noise: float = 0.05,
    reach_update: str = "mean_short_fall",
) -> LimbCalendarDomain:
    """Person number seed (see PEOPLE_PATH) with a random calendar of the kind.

    The stiffness of each of the three motions stays within max_stiffness (rad) and
    moves by step a day (see sample_calendar()), on a grid if it is given. The robot
    starts knowing today's
    range of motion to within survey_stddev, as a scale.

    calendar_seed draws another calendar for the same person (0 gives the person's
    original one). With max_offset, the person starts the calendar a random number
    of days from 0 to max_offset into it, so that people's regimes start on
    different days.

    With drift_prob, the person's stiffness also wanders off the calendar without
    the robot being told: each day, each motion moves by drift_step (rad) up or
    down with probability drift_prob, and stays there, within the stiffness range.
    The robot knows how much it may wander, so its belief widens each day.

    The robot's first belief is a "survey" of the person, centred on their true range
    of motion to within survey_stddev, or a "population" prior: every person's
    loosest range, averaged over the people in people_path, with their spread as its
    standard deviation, moved by the calendar's first day like the person's own.

    In a query, the person stops short of their limit by a distance whose standard
    deviation is query_noise (rad). reach_update is how the robot reads a query whose
    target was reached (see RangeOfMotionBeliefUpdater).
    """
    assert prior in ("survey", "population"), "prior is survey or population"
    person = load_person(seed, people_path)
    rng = np.random.default_rng([seed, 7] + ([calendar_seed] if calendar_seed else []))
    variant = get_variant(person.variant)
    model = LimbModel(
        variant,
        horizon=horizon,
        query_model=QueryModel(short_fall_stddev=query_noise),
        reach_update=reach_update,
    )
    num_motions = len(variant.active_motions)
    days = sample_calendar(
        calendar, num_days + max_offset, step, max_stiffness, rng, num_motions, grid
    )
    if max_offset > 0:
        offset_rng = np.random.default_rng([seed, 11, calendar_seed])
        offset = int(offset_rng.integers(0, max_offset + 1))
        days = StiffnessCalendar(days.stiffness[offset : offset + num_days])
    true_days = days
    if drift_prob > 0.0:
        true_days = _wander(
            days,
            drift_step,
            drift_prob,
            max_stiffness,
            np.random.default_rng([seed, 13, calendar_seed]),
        )
    scales = person.loosest - days.get(0) / variant.default_magnitudes
    real_env = SimulatedEnvironment(
        model,
        scales,
        rng,
        drift=_LimbCalendarDrift(true_days, variant.default_magnitudes),
    )
    tasks = LimbCalendarTaskDistribution(
        model,
        person,
        days,
        lambda: real_env.hidden_params,
        drift_step=drift_step,
        drift_prob=drift_prob,
    )
    mean, stddev = scales, np.full(num_motions, survey_stddev)
    if prior == "population":
        loosest = np.array([p["loosest"] for p in _load_people(people_path).values()])
        mean = loosest.mean(axis=0) - days.get(0) / variant.default_magnitudes
        stddev = loosest.std(axis=0)
    # Wide bounds, so that the truncation plays no part.
    belief = RangeOfMotionBelief.from_prior(
        mean,
        stddev,
        np.full(num_motions, 0.3),
        np.full(num_motions, 1.5),
        num_motions,
    )
    return Domain(
        env_model=model,
        task_distribution=tasks,
        initial_belief=belief,
        real_env=real_env,
        predict_belief=tasks.predict_today,
    )
