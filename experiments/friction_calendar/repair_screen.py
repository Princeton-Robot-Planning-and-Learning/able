"""How much a POMCPOW repair adds to replay: for random plan days, plan every task of
a routine, then on days 0 to max_steps grid steps away (summed over zones) run the
replay alone, the replay with a repair of each budget, and POMCPOW alone (scratch)
at each budget, under that day's true frictions. Writes one row per run to a CSV.

    python experiments/friction_calendar/repair_screen.py --budgets 20 50 200 --out r.csv
"""

# pylint: disable=no-member,use-dict-literal  # Domain fields hold base classes.

import argparse
import csv
import dataclasses
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from probe_replay import _day_at, _random_day

from able.approaches import _make_friction_calendar_planner
from able.envs.friction.calendar import (
    ROUTINES_PATH,
    FrictionCalendarTaskDistribution,
    get_frictions,
    load_routine,
    make_friction_calendar_domain,
)
from able.structs import Budget, PlanningFailure


def _run(planner, model, task, belief, params, truth, rng):
    """One episode: success, simulations, replayed pushes, repair searches, time."""
    start = time.perf_counter()
    try:
        policy = planner.plan(task, belief, params, Budget(max_iterations=1), rng)
    except PlanningFailure:
        return 0, 1.0, 0.0, 0.0, time.perf_counter() - start, 0.0, 0.0
    state = task.initial_state
    while not state.ended and state.pushes < model.horizon:
        state = model.sample_next_state(state, policy.get_action(state), truth, rng)
    stats = policy.get_planning_stats()
    return (
        int(state.outcome == "goal"),
        stats["num_sims"],
        stats.get("replayed_pushes", stats.get("plan_pushes", 0.0)),
        stats.get("repair_searches", 0.0),
        time.perf_counter() - start,
        stats.get("slides", 0.0),
        stats.get("finishing_shots", 0.0),
    )


def probe(job):
    """Every run for one routine and random plan day."""
    routine, plan_day_index, args = job
    domain = make_friction_calendar_domain(
        routine,
        step=args.grid,
        grid=args.grid,
        goal_radius=args.goal_radius,
        goal_shift=args.goal_shift,
        routines=args.routines_file,
    )
    tasks = domain.task_distribution
    assert isinstance(tasks, FrictionCalendarTaskDistribution)
    model, zones = domain.env_model, tasks.zones
    num_zones = int(zones.max()) + 1
    top = round(1.0 / args.grid)
    base = load_routine(routine, ROUTINES_PATH.with_name(args.routines_file)).base
    belief0 = domain.initial_belief
    slick0 = tasks.get_midpoint(belief0)

    def belief_at(day):
        return belief0.scaled(np.exp(-(day * args.grid - slick0)[zones]))

    rng = np.random.default_rng([routine, plan_day_index, 7])
    plan_day = _random_day(rng, num_zones, top)
    planner, _ = _make_friction_calendar_planner(
        domain, args.grid, args.night_sims, routine, args.plan_dir, finish=True
    )
    default = planner.get_default_params()
    rows = []
    for exercise in range(tasks.num_exercises):
        task = tasks.get_task(exercise, plan_day * args.grid)
        plan_belief = belief_at(plan_day)
        try:
            plan = planner.plan(
                task, plan_belief, planner.get_training_params(default), Budget(), rng
            )
        except PlanningFailure:
            continue
        cache = default.model.fit(planner.get_plan_examples(task, plan_belief, plan))
        for steps in range(args.max_steps + 1):
            day = _day_at(rng, plan_day, steps, top)
            if day is None:
                continue
            belief = belief_at(day)
            truth = get_frictions(base, zones, day * args.grid)
            task = tasks.get_task(exercise, day * args.grid)
            runs = [("replay", 0, 0, dataclasses.replace(default, model=cache))]
            for b in args.budgets:
                for cap in args.caps:
                    limit = None if cap == 0 else cap
                    awake = None if args.awake_budget == 0 else args.awake_budget
                    runs.append(
                        (
                            "repair",
                            b,
                            cap,
                            dataclasses.replace(
                                default,
                                model=cache,
                                repair_sims=b,
                                repair_max_searches=limit,
                                awake_budget=awake,
                            ),
                        )
                    )
                    runs.append(
                        (
                            "scratch",
                            b,
                            cap,
                            dataclasses.replace(
                                default,
                                repair_sims=b,
                                repair_max_searches=limit,
                                awake_budget=awake,
                            ),
                        )
                    )
            for kind, budget, cap, params in runs:
                ok, sims, replayed, searches, seconds, slides, shots = _run(
                    planner,
                    model,
                    task,
                    belief,
                    params,
                    truth,
                    np.random.default_rng(
                        [routine, plan_day_index, exercise, steps, budget, cap]
                    ),
                )
                rows.append(
                    dict(
                        routine=routine,
                        plan_day=plan_day_index,
                        exercise=exercise,
                        steps=steps,
                        kind=kind,
                        budget=budget,
                        cap=cap,
                        success=ok,
                        sims=sims,
                        replayed=replayed,
                        searches=searches,
                        seconds=round(seconds, 3),
                        slides=slides,
                        shots=shots,
                        plan_pushes=len(plan.pushes),
                    )
                )
    return rows


def main() -> None:
    """Probe every routine and plan day in parallel and write the runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--routines", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--plan-days", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--budgets", type=int, nargs="+", default=[20, 50, 200])
    # Slides a task may use while awake; 0 for no limit.
    parser.add_argument("--awake-budget", type=int, default=0)
    # Most POMCPOW searches per task; 0 for no limit.
    parser.add_argument("--caps", type=int, nargs="+", default=[0])
    parser.add_argument("--grid", type=float, default=0.1)
    parser.add_argument("--goal-radius", type=float, default=0.1)
    parser.add_argument("--goal-shift", type=float, default=0.5)
    parser.add_argument("--night-sims", type=int, default=500)
    parser.add_argument("--plan-dir", type=str, default=None)
    parser.add_argument(
        "--routines-file", default="friction_calendar_moving_routines.json"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(r, i, args) for r in args.routines for i in range(args.plan_days)]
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
