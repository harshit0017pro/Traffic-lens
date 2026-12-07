"""Short, testable functions for per-video traffic signal recommendations.

Worked example: with demands North=6, South=3 and 90 available green
seconds, their shares are 2/3 and 1/3, so the unclamped greens are 60s/30s.
"""

from config import (
    ALL_RED_SECONDS,
    COMPATIBLE_MOVEMENT_GROUPS,
    CYCLE_LENGTH_MAX_SECONDS,
    CYCLE_LENGTH_MIN_SECONDS,
    CYCLE_LENGTH_SECONDS,
    MAX_GREEN_CHANGE_SECONDS,
    MAX_GREEN_SECONDS,
    MIN_GREEN_SECONDS,
    OPPOSING_COMPATIBILITY_ENABLED,
    VEHICLE_WEIGHTS,
    YELLOW_SECONDS,
)

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")


def calculate_lane_demand(
    counts: dict[str, float],
    weights: dict[str, float] | None = None,
) -> float:
    """Return prototype weighted demand for one lane.

    Example: 2 cars and 1 bus with default weights gives 2*1.0 + 1*2.0 = 4.
    """
    selected_weights = weights if weights is not None else VEHICLE_WEIGHTS
    return sum(
        float(counts.get(vehicle, 0.0)) * weight
        for vehicle, weight in selected_weights.items()
    )


def average_lane_counts(
    sampled_lane_counts: list[dict[str, dict[str, int]]],
    lane_names: list[str],
) -> dict[str, dict[str, float]]:
    """Average each vehicle-class count across sampled frames."""
    frame_count = len(sampled_lane_counts)
    if frame_count == 0:
        return {
            lane: {vehicle: 0.0 for vehicle in VEHICLE_CLASSES}
            for lane in lane_names
        }
    return {
        lane: {
            vehicle: sum(
                frame.get(lane, {}).get(vehicle, 0)
                for frame in sampled_lane_counts
            ) / frame_count
            for vehicle in VEHICLE_CLASSES
        }
        for lane in lane_names
    }


def calculate_lane_demands(
    average_counts: dict[str, dict[str, float]],
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Calculate weighted demand for every lane using one demand formula."""
    return {
        lane: calculate_lane_demand(counts, weights)
        for lane, counts in average_counts.items()
    }


def calculate_demand_shares(demands: dict[str, float]) -> dict[str, float]:
    """Return lane demand divided by total demand; zero-demand shares are zero."""
    total = sum(max(0.0, demand) for demand in demands.values())
    if total == 0:
        return {lane: 0.0 for lane in demands}
    return {lane: max(0.0, demand) / total for lane, demand in demands.items()}


def calculate_available_green(
    lane_count: int,
    cycle_length: int,
    yellow_seconds: int,
    all_red_seconds: int,
) -> int:
    """Subtract one yellow and all-red clearance per sequential lane phase."""
    lost_time = lane_count * (yellow_seconds + all_red_seconds)
    return max(0, cycle_length - lost_time)


def _clamp_green(
    lane: str,
    proposed: int,
    minimum_green: int,
    maximum_green: int,
    previous_green: dict[str, int] | None,
    max_change_seconds: int,
) -> tuple[int, str]:
    """Apply configured min/max and optional previous-plan change limits."""
    value = max(minimum_green, min(maximum_green, proposed))
    notes = []
    if proposed < minimum_green:
        notes.append("minimum")
    elif proposed > maximum_green:
        notes.append("maximum")

    if previous_green and lane in previous_green:
        lower = max(minimum_green, previous_green[lane] - max_change_seconds)
        upper = min(maximum_green, previous_green[lane] + max_change_seconds)
        limited = max(lower, min(upper, value))
        if limited != value:
            notes.append("change limit")
        value = limited
    return value, ", ".join(notes) if notes else "none"


def validate_no_conflict(
    active_lanes: set[str],
    compatible_groups: list[set[str]] | None = None,
) -> bool:
    """Allow concurrent greens only for explicitly enabled compatible groups."""
    if len(active_lanes) <= 1:
        return True
    if not OPPOSING_COMPATIBILITY_ENABLED:
        return False
    groups = compatible_groups if compatible_groups is not None else COMPATIBLE_MOVEMENT_GROUPS
    return any(active_lanes.issubset(group) for group in groups)


def calculate_red_times(
    greens: dict[str, int],
    yellow_seconds: int,
    all_red_seconds: int,
) -> tuple[int, dict[str, int]]:
    """Return actual cycle length and per-lane red time (including all-red)."""
    cycle_length = sum(
        green + yellow_seconds + all_red_seconds
        for green in greens.values()
    )
    red_times = {
        lane: cycle_length - green - yellow_seconds
        for lane, green in greens.items()
    }
    return cycle_length, red_times


def build_cycle(
    green_times: dict[str, int],
    yellow_seconds: int = YELLOW_SECONDS,
    all_red_seconds: int = ALL_RED_SECONDS,
) -> list[dict]:
    """Create sequential phases; never schedule conflicting simultaneous greens."""
    phases = []
    for lane, seconds in green_times.items():
        phases.extend([
            {"lane": lane, "state": "GREEN", "seconds": seconds},
            {"lane": lane, "state": "YELLOW", "seconds": yellow_seconds},
            {"lane": "ALL", "state": "ALL_RED", "seconds": all_red_seconds},
        ])
    return phases


def phase_at_time(cycle: list[dict], elapsed_seconds: float) -> tuple[dict, int]:
    """Return active phase and remaining seconds for a scrub position."""
    if not cycle:
        raise ValueError("Cannot scrub an empty signal cycle")
    total = sum(phase["seconds"] for phase in cycle)
    position = max(0.0, float(elapsed_seconds)) % total
    for phase in cycle:
        if position < phase["seconds"]:
            return phase, int(phase["seconds"] - position)
        position -= phase["seconds"]
    return cycle[-1], 0


def lane_signal_states(cycle: list[dict], elapsed_seconds: float) -> dict[str, dict]:
    """Return each lane's current light and seconds until its next transition."""
    active, remaining = phase_at_time(cycle, elapsed_seconds)
    lanes = list(dict.fromkeys(
        phase["lane"] for phase in cycle if phase["lane"] != "ALL"
    ))
    states = {}
    for lane in lanes:
        if active["lane"] == lane:
            states[lane] = {"state": active["state"], "seconds": remaining}
            continue
        seconds_until_green = remaining
        found = False
        for phase in cycle[cycle.index(active) + 1:]:
            if phase["lane"] == lane and phase["state"] == "GREEN":
                found = True
                break
            seconds_until_green += phase["seconds"]
        if not found:
            for phase in cycle:
                if phase["lane"] == lane and phase["state"] == "GREEN":
                    break
                seconds_until_green += phase["seconds"]
        states[lane] = {"state": "RED", "seconds": seconds_until_green}
    return states


def make_cycle_plan(
    average_counts: dict[str, dict[str, float]],
    previous_green: dict[str, int] | None = None,
    *,
    cycle_length: int = CYCLE_LENGTH_SECONDS,
    minimum_green: int = MIN_GREEN_SECONDS,
    maximum_green: int = MAX_GREEN_SECONDS,
    yellow_seconds: int = YELLOW_SECONDS,
    all_red_seconds: int = ALL_RED_SECONDS,
    max_change_seconds: int = MAX_GREEN_CHANGE_SECONDS,
    vehicle_weights: dict[str, float] | None = None,
) -> dict:
    """Build the next-cycle plan and expose calculation details for the UI.

    Each lane's proposed green is demand share times available green. If total
    demand is zero, every lane receives minimum green. The cycle duration is
    then the sum of each green plus its yellow and all-red clearances.
    """
    weights = vehicle_weights if vehicle_weights is not None else VEHICLE_WEIGHTS
    demands = calculate_lane_demands(average_counts, weights)
    shares = calculate_demand_shares(demands)
    lane_count = len(demands)
    actual_cycle_target = max(
        CYCLE_LENGTH_MIN_SECONDS,
        min(CYCLE_LENGTH_MAX_SECONDS, int(cycle_length)),
    )
    available_green = calculate_available_green(
        lane_count,
        actual_cycle_target,
        yellow_seconds,
        all_red_seconds,
    )

    greens = {}
    details = {}
    for lane, counts in average_counts.items():
        if sum(demands.values()) == 0:
            proposed = minimum_green
        else:
            proposed = round(shares[lane] * available_green)
        green, clamp_note = _clamp_green(
            lane,
            proposed,
            minimum_green,
            maximum_green,
            previous_green,
            max_change_seconds,
        )
        greens[lane] = green
        arithmetic = " + ".join(
            f"{counts.get(vehicle, 0.0):.2f} x {weight:g} ({vehicle})"
            for vehicle, weight in weights.items()
        )
        details[lane] = {
            "counts": counts,
            "arithmetic": arithmetic,
            "demand": demands[lane],
            "share": shares[lane],
            "proposed_green": proposed,
            "green_seconds": green,
            "limit_note": clamp_note,
        }

    actual_cycle_length, reds = calculate_red_times(
        greens,
        yellow_seconds,
        all_red_seconds,
    )
    for lane in details:
        details[lane]["red_seconds"] = reds[lane]

    timeline = build_cycle(greens, yellow_seconds, all_red_seconds)
    return {
        "greens": greens,
        "reds": reds,
        "details": details,
        "timeline": timeline,
        "cycle_length_seconds": actual_cycle_length,
        "target_cycle_length_seconds": actual_cycle_target,
        "available_green_seconds": available_green,
        "total_demand": sum(demands.values()),
    }


def calculate_green_times(
    lane_demands: dict[str, float],
    minimum_green: int = MIN_GREEN_SECONDS,
    maximum_green: int = MAX_GREEN_SECONDS,
    *,
    cycle_length: int = CYCLE_LENGTH_SECONDS,
    yellow_seconds: int = YELLOW_SECONDS,
    all_red_seconds: int = ALL_RED_SECONDS,
    previous_green: dict[str, int] | None = None,
    max_change_seconds: int = MAX_GREEN_CHANGE_SECONDS,
) -> dict[str, int]:
    """Compatibility wrapper returning only the green allocation."""
    counts = {
        lane: {vehicle: demand if vehicle == "car" else 0.0 for vehicle in VEHICLE_CLASSES}
        for lane, demand in lane_demands.items()
    }
    return make_cycle_plan(
        counts,
        previous_green,
        cycle_length=cycle_length,
        minimum_green=minimum_green,
        maximum_green=maximum_green,
        yellow_seconds=yellow_seconds,
        all_red_seconds=all_red_seconds,
        max_change_seconds=max_change_seconds,
        vehicle_weights={"car": 1.0},
    )["greens"]
