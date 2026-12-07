"""Batch simulation of cycle measurements and next-cycle signal plans."""

from config import (
    ALL_RED_SECONDS,
    CYCLE_LENGTH_SECONDS,
    MAX_GREEN_CHANGE_SECONDS,
    MAX_GREEN_SECONDS,
    MIN_GREEN_SECONDS,
    VEHICLE_WEIGHTS,
    YELLOW_SECONDS,
)
from traffic_control.density import average_vehicle_counts
from traffic_control.signal_optimizer import make_cycle_plan

LANES = ("North", "South", "East", "West")


def plan_video_cycles(
    measurements: list[dict],
    *,
    cycle_length: int = CYCLE_LENGTH_SECONDS,
    minimum_green: int = MIN_GREEN_SECONDS,
    maximum_green: int = MAX_GREEN_SECONDS,
    yellow_seconds: int = YELLOW_SECONDS,
    all_red_seconds: int = ALL_RED_SECONDS,
    max_change_seconds: int = MAX_GREEN_CHANGE_SECONDS,
    vehicle_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Create fixed cycle plans; each new plan uses only the prior cycle's data.

    Measurements have ``time_seconds`` and ``counts`` keys. The initial plan
    distributes time equally; observed counts affect only the following cycle.
    """
    if not measurements:
        return []
    ordered = sorted(measurements, key=lambda row: row["time_seconds"])
    max_time = max(float(row["time_seconds"]) for row in ordered)
    weights = vehicle_weights or VEHICLE_WEIGHTS
    zero_counts = {
        lane: {vehicle: 0.0 for vehicle in weights}
        for lane in LANES
    }

    plan = make_cycle_plan(
        zero_counts,
        cycle_length=cycle_length,
        minimum_green=minimum_green,
        maximum_green=maximum_green,
        yellow_seconds=yellow_seconds,
        all_red_seconds=all_red_seconds,
        max_change_seconds=max_change_seconds,
        vehicle_weights=weights,
    )
    cycles = []
    cycle_start = 0.0
    cycle_index = 0

    while cycle_start <= max_time:
        cycle_end = cycle_start + plan["cycle_length_seconds"]
        rows = [
            row for row in ordered
            if cycle_start <= float(row["time_seconds"]) < cycle_end
        ]
        counts = average_vehicle_counts(
            [row["counts"] for row in rows],
            list(LANES),
        )
        cycles.append({
            "index": cycle_index,
            "start_seconds": cycle_start,
            "end_seconds": cycle_end,
            "measurements": len(rows),
            "average_counts": counts,
            "plan": plan,
        })

        if cycle_end > max_time:
            break
        plan = make_cycle_plan(
            counts,
            previous_green=plan["greens"],
            cycle_length=cycle_length,
            minimum_green=minimum_green,
            maximum_green=maximum_green,
            yellow_seconds=yellow_seconds,
            all_red_seconds=all_red_seconds,
            max_change_seconds=max_change_seconds,
            vehicle_weights=weights,
        )
        cycle_start = cycle_end
        cycle_index += 1

    return cycles
