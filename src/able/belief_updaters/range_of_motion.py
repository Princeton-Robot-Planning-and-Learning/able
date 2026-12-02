"""Belief updates for the person's range of motion."""

from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import truncnorm

from able.belief_updaters.base import BeliefUpdater
from able.beliefs.base import Belief
from able.beliefs.range_of_motion import RangeOfMotionBelief
from able.envs.limb.human import LimbVariant
from able.envs.limb.model import LimbState
from able.envs.limb.person import PersonModel
from able.envs.limb.query import LimbQuery, QueryModel, QueryOutcome
from able.structs import QueryResponse

# How much a floor must rise, as a scale, to count; repeated motions reach the same
# angle up to numerical noise.
FLOOR_STEP = 1e-3
_GRID_SIZE = 400
REACH_UPDATES = ("mean_short_fall", "answer", "soft")


def _has_ended(state: LimbState) -> bool:
    return state.reached or bool(state.failure)


class RangeOfMotionBeliefUpdater(
    BeliefUpdater[
        LimbState, NDArray[np.float64], NDArray[np.float64], LimbQuery, QueryOutcome
    ]
):
    """Updates the belief from query responses and from the limb's motion.

    Responses: where a settled person stopped measures their limit, short of it by
    the query model's mean short fall and with its noise. Reaching the target shows
    the limit lies beyond it. How that counts is reach_update:
    "mean_short_fall" raises the floor to the answer plus the mean short fall (can
    land above the true limit, since only small short falls let the person reach);
    "answer" raises the floor to the answer, the only sure bound; "soft" does that
    and also weighs the belief by the chance of reaching, P(short fall <= limit -
    target), refitting the truncated Gaussian to the result. A push that never
    settled or hit the speed cap shows nothing.

    Motion: when the person signals that the limb passed their limit, the signalled
    angle measures the limit. Until then, the farthest the limb has gone raises the
    floor. When a task ends, the resistance sensed at its farthest angle counts
    once. If it is at least num_stddevs times the sensor noise and the belief finds
    the angle more likely inside the band than not, it measures the limit;
    otherwise it raises the floor to where the band could start, allowing for
    num_stddevs of noise.
    """

    def __init__(
        self,
        variant: LimbVariant,
        query_model: QueryModel = QueryModel(),
        person: PersonModel = PersonModel(),
        torque_noise: float = 1.0,
        num_stddevs: float = 2.0,
        reach_update: str = "mean_short_fall",
    ) -> None:
        assert torque_noise > 0.0, "Need noisy torque sensing"
        assert reach_update in REACH_UPDATES, f"reach_update is one of {REACH_UPDATES}"
        self._reach_update = reach_update
        self._magnitudes = variant.default_magnitudes
        self._query_model = query_model
        self._person = person
        self._torque_noise = torque_noise
        self._num_stddevs = num_stddevs

    def update_from_transition(
        self,
        belief: Belief[NDArray[np.float64]],
        state: LimbState,
        action: NDArray[np.float64],
        next_state: LimbState,
    ) -> RangeOfMotionBelief:
        assert isinstance(belief, RangeOfMotionBelief), "Need a RangeOfMotionBelief"
        noise = self._query_model.noise_stddev
        ended = not _has_ended(state) and _has_ended(next_state)
        for motion, magnitude in enumerate(self._magnitudes):
            signalled = next_state.signalled[motion]
            if signalled is None:
                reach = next_state.max_reach[motion]
                if reach > belief.lower[motion] + FLOOR_STEP:
                    belief = belief.with_floor(motion, reach)
                farthest = next_state.resistance[motion] if ended else None
                if farthest is not None:
                    belief = self._update_from_resistance(belief, motion, *farthest)
            elif state.signalled[motion] is None:
                belief = belief.with_measurement(
                    motion, signalled / magnitude, noise / magnitude
                )
        return belief

    def _update_from_resistance(
        self,
        belief: RangeOfMotionBelief,
        motion: int,
        angle: float,
        torque: float,
        speed: float,
    ) -> RangeOfMotionBelief:
        magnitude = self._magnitudes[motion]
        threshold = self._num_stddevs * self._torque_noise
        if torque >= threshold and (
            self._get_band_probability(belief, motion, angle, torque, speed) >= 0.5
        ):
            noise = self._torque_noise / self._person.band_stiffness
            return belief.with_measurement(
                motion,
                self._get_limit(angle, torque, speed) / magnitude,
                noise / magnitude,
            )
        limit = self._get_limit(angle, torque + threshold, speed)
        floor = min(limit, angle + self._person.band_width) / magnitude
        if floor > belief.lower[motion] + FLOOR_STEP:
            belief = belief.with_floor(motion, floor)
        return belief

    def _get_limit(self, angle: float, torque: float, speed: float) -> float:
        """The limit where the band would resist with the torque at the angle and
        speed toward the limit."""
        person = self._person
        depth = (torque - person.band_damping * speed) / person.band_stiffness
        return angle + person.band_width - depth

    def _get_band_probability(
        self,
        belief: RangeOfMotionBelief,
        motion: int,
        angle: float,
        torque: float,
        speed: float,
    ) -> float:
        """The belief's probability, given the sensed torque, that the angle was
        inside the band."""
        person = self._person
        scales = np.linspace(belief.lower[motion], belief.high[motion], _GRID_SIZE)
        depth = np.maximum(
            angle + person.band_width - scales * self._magnitudes[motion], 0.0
        )
        inside = depth > 0.0
        expected = person.band_stiffness * depth + person.band_damping * speed * inside
        expected = np.clip(expected, -person.band_max_torque, person.band_max_torque)
        log_weights = belief.get_log_density(motion, scales)
        log_weights -= 0.5 * ((torque - expected) / self._torque_noise) ** 2
        weights = np.exp(log_weights - log_weights.max())
        return float(weights[inside].sum() / weights.sum())

    def update_from_queries(
        self,
        belief: Belief[NDArray[np.float64]],
        data: Sequence[QueryResponse[LimbQuery, QueryOutcome]],
    ) -> RangeOfMotionBelief:
        assert isinstance(belief, RangeOfMotionBelief), "Need a RangeOfMotionBelief"
        model = self._query_model
        for datum in data:
            outcome = datum.response
            magnitude = self._magnitudes[outcome.motion]
            if outcome.peak_velocity >= model.max_velocity:
                continue
            if outcome.reached_target:
                belief = self._update_from_reach(belief, outcome)
            elif outcome.settled:
                belief = belief.with_measurement(
                    outcome.motion,
                    (outcome.answer + model.short_fall) / magnitude,
                    model.noise_stddev / magnitude,
                )
        return belief

    def _update_from_reach(
        self, belief: RangeOfMotionBelief, outcome: QueryOutcome
    ) -> RangeOfMotionBelief:
        model = self._query_model
        motion = outcome.motion
        magnitude = self._magnitudes[motion]
        if self._reach_update == "mean_short_fall":
            return belief.with_floor(
                motion, (outcome.answer + model.short_fall) / magnitude
            )
        belief = belief.with_floor(motion, outcome.answer / magnitude)
        if self._reach_update == "answer":
            return belief
        return self._weigh_by_reach(belief, motion, outcome.target / magnitude)

    def _weigh_by_reach(
        self, belief: RangeOfMotionBelief, motion: int, target: float
    ) -> RangeOfMotionBelief:
        """The belief weighed by P(reach | scale) = F(scale - target), with F the
        short fall's CDF in scale units, refit as a truncated Gaussian with the same
        bounds."""
        model = self._query_model
        magnitude = self._magnitudes[motion]
        lower, high = belief.lower[motion], belief.high[motion]
        if high - lower <= FLOOR_STEP:
            return belief
        scales = np.linspace(lower, high, _GRID_SIZE)
        a = -model.short_fall_mean / model.short_fall_stddev
        b = (model.max_short_fall - model.short_fall_mean) / model.short_fall_stddev
        reach = truncnorm.cdf(
            (scales - target) * magnitude,
            a,
            b,
            loc=model.short_fall_mean,
            scale=model.short_fall_stddev,
        )
        log_weights = belief.get_log_density(motion, scales) + np.log(
            np.maximum(reach, 1e-300)
        )
        weights = np.exp(log_weights - log_weights.max())
        weights /= weights.sum()
        mean = float(weights @ scales)
        stddev = float(np.sqrt(weights @ (scales - mean) ** 2))
        if stddev <= 0.0:
            return belief
        return belief.with_moments(motion, mean, stddev)
