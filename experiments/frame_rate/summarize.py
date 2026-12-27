"""Summarize evaluation runs and compare the two frame-rate settings on matched routes."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median


ARMS = ("5hz-4frames", "10hz-7frames")
KEY_FIELDS = ("training_seed", "test_seed", "case", "task_id")


def finite(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def median_or_none(values):
    measured = [number for value in values if (number := finite(value)) is not None]
    return median(measured) if measured else None


def wall_seconds_per_simulated_second(row):
    wall = finite(row.get("tick_wall_s"))
    simulated = finite(row.get("elapsed_s", row.get("sim_seconds")))
    if wall is None or simulated is None or simulated <= 0:
        return None
    return wall / simulated


def wall_ms_per_tick(row):
    wall = finite(row.get("tick_wall_s"))
    ticks = finite(row.get("tick_calls"))
    if wall is None or ticks is None or ticks <= 0:
        return None
    return 1000 * wall / ticks


def is_timeout(row):
    return row["status"] == "timeout" or row.get("reason") in {
        "timeout", "simulation_time_limit", "sim_time_limit", "wall_time_limit",
    }


def is_false_arrival(row):
    return row["status"] == "false_arrival" or row.get("reason") in {
        "false_arrival", "estimated_arrival_outside_goal",
    }


def outcome_summary(rows):
    reached = sum(row["status"] == "reached" for row in rows)
    return {
        "runs": len(rows),
        "reached": reached,
        "reach_rate": reached / len(rows) if rows else None,
        "reached_without_contact": sum(
            row["status"] == "reached" and row.get("contact") is False for row in rows
        ),
        "timeout": sum(is_timeout(row) for row in rows),
        "false_arrival": sum(is_false_arrival(row) for row in rows),
        "contact": sum(row.get("contact") is True for row in rows),
        "fallen": sum(row.get("fallen") is True for row in rows),
        "failures_by_stage": dict(Counter(row["failure_stage"] for row in rows if row.get("failure_stage"))),
        "median_actual_remaining_m": median_or_none(row.get("actual_remaining_m") for row in rows),
        "median_sim_seconds": median_or_none(row.get("elapsed_s", row.get("sim_seconds")) for row in rows),
        "median_tick_wall_s": median_or_none(row.get("tick_wall_s") for row in rows if row.get("tick_calls", 1)),
        "median_wall_seconds_per_simulated_second": median_or_none(
            wall_seconds_per_simulated_second(row) for row in rows
        ),
        "median_wall_ms_per_tick": median_or_none(wall_ms_per_tick(row) for row in rows),
        "median_max_control_step_s": median_or_none(row.get("max_control_step_s") for row in rows),
        "median_policy_calls": median_or_none(row.get("policy_calls") for row in rows),
        "median_goal_localization_error_m": median_or_none(
            row.get("goal_localization_error_m") for row in rows
        ),
        "goal_localization_error_samples": sum(
            finite(row.get("goal_localization_error_m")) is not None for row in rows
        ),
        "median_initial_localization_error_m": median_or_none(
            row.get("initial_localization_error_m") for row in rows
        ),
        "initial_localization_error_samples": sum(
            finite(row.get("initial_localization_error_m")) is not None for row in rows
        ),
    }


def measured_difference(before, after):
    before, after = finite(before), finite(after)
    return after - before if before is not None and after is not None else None


def paired_summary(pairs):
    both = baseline_only = candidate_only = neither = 0
    for before, after in pairs:
        before_reached = before["status"] == "reached"
        after_reached = after["status"] == "reached"
        both += before_reached and after_reached
        baseline_only += before_reached and not after_reached
        candidate_only += after_reached and not before_reached
        neither += not before_reached and not after_reached
    return {
        "matched_runs": len(pairs),
        "both_reached": both,
        "5hz_only_reached": baseline_only,
        "10hz_only_reached": candidate_only,
        "neither_reached": neither,
        "median_10hz_minus_5hz_actual_remaining_m": median_or_none(
            measured_difference(before.get("actual_remaining_m"), after.get("actual_remaining_m"))
            for before, after in pairs
        ),
        "median_10hz_minus_5hz_wall_seconds_per_simulated_second": median_or_none(
            measured_difference(wall_seconds_per_simulated_second(before), wall_seconds_per_simulated_second(after))
            for before, after in pairs
        ),
    }


def summarize(rows):
    arm_rows = {arm: {} for arm in ARMS}
    seed_rows = {arm: defaultdict(list) for arm in ARMS}
    for row in rows:
        arm = row["arm"]
        if arm not in arm_rows:
            raise ValueError(f"Unknown arm {arm!r}")
        key = tuple(row[field] for field in KEY_FIELDS)
        if key in arm_rows[arm]:
            raise ValueError(f"Duplicate result for {arm} and {key!r}")
        arm_rows[arm][key] = row
        seed_rows[arm][row["training_seed"]].append(row)

    baseline, candidate = (arm_rows[arm] for arm in ARMS)
    matched_keys = sorted(baseline.keys() & candidate.keys())
    pairs_by_seed = defaultdict(list)
    pairs_by_route = defaultdict(list)
    pairs = []
    for key in matched_keys:
        pair = (baseline[key], candidate[key])
        pairs.append(pair)
        pairs_by_seed[key[0]].append(pair)
        pairs_by_route[key[1:]].append(pair)

    observed_seeds = set(seed_rows[ARMS[0]]) | set(seed_rows[ARMS[1]])
    complete_routes = [route_pairs for route_pairs in pairs_by_route.values() if len(route_pairs) == len(observed_seeds)]

    return {
        "arms": {
            arm: {
                "overall": outcome_summary(arm_rows[arm].values()),
                "by_training_seed": [
                    {"training_seed": seed, **outcome_summary(seed_rows[arm][seed])}
                    for seed in sorted(seed_rows[arm])
                ],
            }
            for arm in ARMS
        },
        "paired": {
            "overall": paired_summary(pairs),
            "unmatched_runs": {arm: len(arm_rows[arm]) - len(matched_keys) for arm in ARMS},
            "matched_unique_routes": len(pairs_by_route),
            "unique_routes_matched_on_all_training_seeds": len(complete_routes),
            "unique_routes_reached_on_all_training_seeds": {
                arm: sum(all(pair[index]["status"] == "reached" for pair in route_pairs)
                         for route_pairs in complete_routes)
                for index, arm in enumerate(ARMS)
            },
            "by_training_seed": [
                {"training_seed": seed, **paired_summary(pairs_by_seed[seed])}
                for seed in sorted(pairs_by_seed)
            ],
            "by_route": [
                {
                    "test_seed": route[0], "case": route[1], "task_id": route[2],
                    **paired_summary(pairs_by_route[route]),
                    "runs": [
                        {
                            "training_seed": before["training_seed"],
                            "5hz": {"status": before["status"], "reason": before.get("reason")},
                            "10hz": {"status": after["status"], "reason": after.get("reason")},
                        }
                        for before, after in pairs_by_route[route]
                    ],
                }
                for route in sorted(pairs_by_route)
            ],
        },
    }


def read_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path}:{line_number}: {error.msg}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", type=Path, help="evaluation result JSONL files")
    parser.add_argument("--output", type=Path, help="write summary JSON to this path")
    args = parser.parse_args(argv)
    result = json.dumps(summarize(read_rows(args.input)), indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
