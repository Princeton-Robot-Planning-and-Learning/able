"""How well a stored limb plan serves another day: for random plan days, train every
exercise's plan as a night does, then plan each exercise awake, as the robot does,
on days whose limits are 0 to max_steps grid steps away (summed over motions), and
run it in the simulator with that day's true limits. Writes one row per replay.

    python experiments/limb_calendar/probe_replay.py --people 1 3 4 6 7 --out p.csv
"""

# pylint: disable=no-member,protected-access,use-dict-literal  # Domain fields hold base classes.

import argparse
import csv
import dataclasses
from multiprocessing import Pool

import numpy as np

from able.approaches import _make_limb_calendar_planner
from able.beliefs.range_of_motion import RangeOfMotionBelief
from able.cycle import _plan_and_run
from able.envs.limb.calendar import make_limb_calendar_domain
from able.envs.simulated import SimulatedEnvironment
from able.models.base import Dataset
from able.structs import Budget, PlanningFailure


def _day_at(rng, day, steps, top, max_tries=1000):
    """A random grid day exactly steps steps from day, summed over motions."""
    for _ in range(max_tries):
        other = day.copy()
        for _ in range(steps):
            other[rng.integers(len(day))] += rng.choice([-1, 1])
        if np.abs(other - day).sum() == steps and np.all((other >= 0) & (other <= top)):
            return other
    return None


def probe(job):
    """The replays of one person's plans for one random plan day."""
    person, plan_index, args = job
    domain = make_limb_calendar_domain(person, max_stiffness=args.max_stiffness)
    tasks = domain.task_distribution
    mag = tasks._magnitudes
    loosest = tasks._person.loosest
    top = round(args.max_stiffness / args.grid)

    def belief_at(day):
        scales = loosest - day * args.grid / mag
        return RangeOfMotionBelief.from_prior(
            scales, args.survey_stddev, 0.3, 1.5, len(scales)
        )

    rng = np.random.default_rng([person, plan_index, 5])
    plan_day = rng.integers(0, top + 1, size=len(mag))
    planner, _ = _make_limb_calendar_planner(domain, 0.03, 0.5, person)
    params = planner.get_default_params()
    plan_belief = belief_at(plan_day)
    rows, examples = [], []
    for exercise in range(tasks.num_exercises):
        task = tasks.get_task(exercise, plan_belief.mean * mag)
        try:
            policy = planner.plan(
                task,
                plan_belief,
                dataclasses.replace(params, training=True),
                Budget(max_iterations=args.train_rollouts),
                np.random.default_rng([person, plan_index, exercise]),
            )
            examples.append(planner.get_plan_examples(task, plan_belief, policy))
        except PlanningFailure:
            pass
    if not examples:
        domain.env_model.close()
        return rows
    model = params.model.fit(
        Dataset(
            x=np.concatenate([e.x for e in examples]),
            y=np.concatenate([e.y for e in examples]),
            costs=np.concatenate([e.costs for e in examples]),
            groups=np.arange(len(examples)),
        )
    )
    awake = dataclasses.replace(params, model=model)
    trained = {int(e.x[0, 0]) for e in examples}
    for steps in range(args.max_steps + 1):
        for target_index in range(args.targets):
            day = _day_at(rng, plan_day, steps, top)
            if day is None:
                continue
            belief = belief_at(day)
            for exercise in range(tasks.num_exercises):
                task = tasks.get_task(exercise, belief.mean * mag)
                env = SimulatedEnvironment(domain.env_model, belief.mean, rng)
                result = _plan_and_run(
                    lambda t, b, r, belief=belief: planner.plan(t, belief, awake, b, r),
                    task,
                    env,
                    Budget(max_iterations=args.awake_rollouts),
                    np.random.default_rng([person, plan_index, steps, target_index]),
                    None,
                )
                rows.append(
                    dict(
                        person=person,
                        plan_index=plan_index,
                        exercise=exercise,
                        trained=int(exercise in trained),
                        steps=steps,
                        target_index=target_index,
                        diff=" ".join(str(int(v)) for v in day - plan_day),
                        success=int(result.success),
                        planning_time=result.planning_wall_time,
                        fell_back=result.planning_stats.get("fell_back", 0.0),
                    )
                )
    domain.env_model.close()
    return rows


def main() -> None:
    """Probe every person's plan days and write the replays."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--people", type=int, nargs="+", default=[1, 3, 4, 6, 7])
    parser.add_argument("--plan_days", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=4)
    parser.add_argument("--targets", type=int, default=2)
    parser.add_argument("--grid", type=float, default=0.03)
    parser.add_argument("--max_stiffness", type=float, default=0.3)
    parser.add_argument("--survey_stddev", type=float, default=0.005)
    parser.add_argument("--train_rollouts", type=int, default=1000)
    parser.add_argument("--awake_rollouts", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    jobs = [(p, i, args) for p in args.people for i in range(args.plan_days)]
    with Pool(args.workers) as pool:
        results = pool.map(probe, jobs, chunksize=1)
    rows = [row for result in results for row in result]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
