"""How well a predicted friction plan replays when two plans are stored: for random
day types A, store every task's plans at A and at C, two grid steps from A in one
zone, then replay at the midpoint of A and C and at random days 0 to max_steps
from A, with the nearest stored plan and with the kernel model's plan. Writes one
row per replay to a CSV.

    python experiments/friction_calendar/probe_kernel.py --routines 8 9 --out k.csv
"""

# pylint: disable=no-member  # Domain fields hold their base classes.

import argparse
import csv
import dataclasses
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from able.approaches import _make_friction_calendar_planner
from able.envs.friction.calendar import (
    ROUTINES_PATH,
    get_frictions,
    load_routine,
    make_friction_calendar_domain,
)
from able.models.base import Dataset
from able.structs import Budget, PlanningFailure


def _day_at(rng, day, steps, top, max_tries=1000):
    """A random grid day exactly steps steps from day, summed over zones."""
    for _ in range(max_tries):
        other = day.copy()
        for _ in range(steps):
            other[rng.integers(len(day))] += rng.choice([-1, 1])
        if (
            np.abs(other - day).sum() == steps
            and np.all(other >= 0)
            and np.all(other <= top)
        ):
            return other
    return None


def probe(job):  # pylint: disable=too-many-locals
    """The replays of one routine's tasks for one random pair of stored days."""
    routine, index, args = job
    domain = make_friction_calendar_domain(
        routine,
        step=args.grid,
        grid=args.grid,
        goal_radius=args.goal_radius,
        goal_shift=args.goal_shift,
        routines=args.routines_file,
    )
    tasks = domain.task_distribution
    model = domain.env_model
    zones = tasks.zones
    top = round(1.0 / args.grid)
    base = load_routine(routine, ROUTINES_PATH.with_name(args.routines_file)).base
    belief0 = domain.initial_belief
    slick0 = tasks.get_midpoint(belief0)

    def belief_at(day):
        return belief0.scaled(np.exp(-(day * args.grid - slick0)[zones]))

    rng = np.random.default_rng([routine, index, 7])
    for _ in range(1000):
        a = rng.integers(0, top + 1, size=len(slick0))
        zone = int(rng.integers(len(slick0)))
        c = a.copy()
        c[zone] += 2
        if c[zone] <= top:
            break
    nearest_planner, _ = _make_friction_calendar_planner(
        domain, args.grid, args.night_sims, routine, args.plan_dir, finish=args.finish
    )
    kernel_planner, _ = _make_friction_calendar_planner(
        domain,
        args.grid,
        args.night_sims,
        routine,
        args.plan_dir,
        finish=args.finish,
        plan_model="kernel",
    )
    rows = []
    for exercise in range(tasks.num_exercises):
        examples = []
        for day in (a, c):
            task = tasks.get_task(exercise, day * args.grid)
            params = nearest_planner.get_training_params(
                nearest_planner.get_default_params()
            )
            try:
                policy = nearest_planner.plan(
                    task, belief_at(day), params, Budget(), rng
                )
            except PlanningFailure:
                continue
            examples.append(
                nearest_planner.get_plan_examples(task, belief_at(day), policy)
            )
        if len(examples) < 2:
            continue
        data = Dataset.concatenate(examples)
        models = {
            name: dataclasses.replace(
                planner.get_default_params(),
                model=planner.get_default_params().model.fit(data),
            )
            for name, planner in (
                ("nearest", nearest_planner),
                ("kernel", kernel_planner),
            )
        }
        days = [("mid", (a + c) // 2)]
        for steps in range(args.max_steps + 1):
            for _ in range(args.replays_per_step):
                day = _day_at(rng, a, steps, top)
                if day is not None:
                    days.append((f"a{steps}", day))
        for label, day in days:
            truth = get_frictions(base, zones, day * args.grid)
            task = tasks.get_task(exercise, day * args.grid)
            nearest = int(min(np.abs(day - a).sum(), np.abs(day - c).sum()))
            for name, planner in (
                ("nearest", nearest_planner),
                ("kernel", kernel_planner),
            ):
                success = 0
                try:
                    replay = planner.plan(
                        task,
                        belief_at(day),
                        models[name],
                        Budget(max_iterations=1),
                        rng,
                    )
                    state = task.initial_state
                    for _ in range(model.horizon):
                        if state.ended:
                            break
                        state = model.sample_next_state(
                            state, replay.get_action(state), truth, rng
                        )
                    success = int(state.outcome == "goal")
                except PlanningFailure:
                    pass
                rows.append(
                    {
                        "routine": routine,
                        "pair": index,
                        "exercise": exercise,
                        "day": label,
                        "nearest_steps": nearest,
                        "model": name,
                        "success": success,
                    }
                )
    return rows


def main() -> None:
    """Probe every routine and pair in parallel and write the replays."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--routines", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--replays-per-step", type=int, default=2)
    parser.add_argument("--grid", type=float, default=0.1)
    parser.add_argument("--goal-radius", type=float, default=0.1)
    parser.add_argument("--goal-shift", type=float, default=0.5)
    parser.add_argument(
        "--routines-file", default="friction_calendar_moving_routines.json"
    )
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--night-sims", type=int, default=500)
    parser.add_argument("--plan-dir", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(r, i, args) for r in args.routines for i in range(args.pairs)]
    with Pool(args.workers) as pool, args.out.open("w", newline="") as f:
        writer = None
        for rows in pool.imap_unordered(probe, jobs):
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
