"""A fast, planner-free simulation of the limb calendar for tuning allocation.

The robots are the real ones (belief sources, rollout dreams, allocation, and the
learner's choice of exercise per unit), but no plan is computed: a unit only
records the day it trained an exercise for. While awake, each exercise recalls the
stored plan nearest the robot's belief, and succeeds with probability
success[k], where k is the number of grid steps (summed over motions) between
that plan's day and the true day, from experiments/limb_calendar/probe_replay.py.
The person, the queries, and the belief updates are real. One CSV row per day.

    python experiments/limb_calendar/fast_sim.py --success 1 .98 .9 .7 .5 .3 \
        --tiers 0.98 0.9 --out sim.csv
"""

# pylint: disable=no-member,protected-access,use-dict-literal  # Domain fields hold base classes.

import argparse
import csv
from multiprocessing import Pool

import numpy as np

from able.approaches import (
    make_limb_calendar_allocation_robot,
    make_limb_calendar_belief_coverage_robot,
    make_limb_calendar_current_belief_robot,
    make_limb_calendar_dreaming_robot,
)
from able.envs.limb.calendar import make_limb_calendar_domain
from able.structs import Budget

GRID = 0.03


def make_robot(name, domain, args, queries, seed):
    """The robot of a method name: a rule, or rule:whole or rule:<day bonus>."""
    budgets = dict(
        gathering_budget=Budget(max_iterations=queries),
        execution_budget=Budget(max_iterations=0),
        planning_budget=Budget(max_iterations=128),
    )
    if name == "current_belief":
        return make_limb_calendar_current_belief_robot(
            domain, budgets["planning_budget"], seed=seed
        )
    if name == "dreaming":
        return make_limb_calendar_dreaming_robot(
            domain, **budgets, horizon=4, seed=seed
        )
    if name == "belief_coverage":
        return make_limb_calendar_belief_coverage_robot(
            domain, **budgets, horizon=4, seed=seed
        )
    rule, _, config = name.partition(":")
    credit = config != "whole"
    beta = float(config) if credit else 0.0
    return make_limb_calendar_allocation_robot(
        domain,
        **budgets,
        num_units=4,
        rule=rule,
        horizon=4,
        tier_values=tuple(args.tiers) if credit else tuple(args.whole_tiers),
        task_credit=credit,
        day_bonus=beta,
        dreams_per_unit=args.dreams,
        seed=seed,
    )


def simulate(job):
    """One method's days on one person's calendar."""
    name, person, calendar, queries, args = job
    domain = make_limb_calendar_domain(
        person,
        num_days=40,
        max_offset=11,
        survey_stddev=0.005,
        calendar_seed=calendar,
        prior="population",
        drift_step=0.09 if args.jumps else 0.0,
        drift_prob=0.1 if args.jumps else 0.0,
        query_noise=args.noise,
    )
    tasks, env = domain.task_distribution, domain.real_env
    mag = tasks._magnitudes
    robot = make_robot(name, domain, args, queries, person)
    learner, gatherer, updater = (
        robot._learner,
        robot._info_gatherer,
        robot._belief_updater,
    )
    source = learner._belief_source
    success = np.asarray(args.success)
    rng = np.random.default_rng([person, calendar, queries, 17])
    day_rng, sleep_rng, gather_rng = rng.spawn(3)
    belief = domain.initial_belief
    rows = []
    for day in range(args.days):
        if day > 0:
            env.start_day(day_rng)
            tasks.start_day(day_rng)
            belief = domain.predict_belief(belief)
        for iteration in range(1, args.units + 1):
            training = source.get_training_belief(iteration, belief, None, sleep_rng)
            learner.draw_training_tasks(training, sleep_rng)
        if queries:
            data = gatherer.gather(
                belief, env, Budget(max_iterations=queries), gather_rng
            )
            belief = updater.update_from_queries(belief, data)
        truth = np.asarray(env.hidden_params) * mag
        believed = tasks.get_midpoint(belief)
        chances = []
        for exercise in range(tasks.num_exercises):
            plans = learner._planned.get(exercise, [])
            if not plans:
                chances.append(0.0)
                continue
            nearest = min(plans, key=lambda p, b=believed: tasks.get_distance(p, b))
            steps = int(round(np.abs(nearest - truth).sum() / GRID))
            chances.append(float(success[min(steps, len(success) - 1)]))
        rows.append(
            dict(
                method=name,
                person=person,
                calendar=calendar,
                queries=queries,
                day=day,
                sr=float(np.mean(chances)),
                whole_day=float(np.prod(chances)),
                belief_error=float(np.abs(believed - truth).mean()),
            )
        )
    domain.env_model.close()
    return rows


def main() -> None:
    """Simulate every method on every calendar and write the days."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--people", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--calendars", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--queries", type=int, nargs="+", default=[1])
    parser.add_argument("--success", type=float, nargs="+", required=True)
    parser.add_argument("--tiers", type=float, nargs="+", required=True)
    parser.add_argument("--whole_tiers", type=float, nargs="+", default=[1.0, 0.56])
    parser.add_argument("--dreams", type=int, default=16)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--jumps", type=int, default=0)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--units", type=int, default=4)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    jobs = [
        (m, p, c, q, args)
        for m in args.methods
        for p in args.people
        for c in args.calendars
        for q in args.queries
    ]
    with Pool(args.workers) as pool:
        results = pool.map(simulate, jobs, chunksize=1)
    rows = [row for result in results for row in result]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
