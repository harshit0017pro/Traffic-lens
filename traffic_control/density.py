"""Lane vehicle-count and traffic-demand calculations."""

from config import VEHICLE_WEIGHTS


def calculate_lane_demand(
    vehicle_counts: dict[str, float],
    weights: dict[str, float] | None = None,
) -> float:
    """Calculate weighted demand from a lane's vehicle counts.

    Example: 2 cars and 1 truck gives 2.0 + 2.0 = 4.0 demand.
    """
    selected_weights = weights or VEHICLE_WEIGHTS
    return sum(
        max(0.0, float(vehicle_counts.get(vehicle_name, 0))) * weight
        for vehicle_name, weight in selected_weights.items()
    )


def calculate_lane_demands(
    lanes: dict[str, dict[str, float]],
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Calculate weighted demand for several named approaches."""
    return {
        lane_name: calculate_lane_demand(counts, weights)
        for lane_name, counts in lanes.items()
    }


def average_vehicle_counts(
    frame_counts: list[dict[str, dict[str, int]]],
    lane_names: list[str],
) -> dict[str, dict[str, float]]:
    """Average detections per sampled frame for each lane during one cycle."""
    if not frame_counts:
        return {
            lane: {vehicle: 0.0 for vehicle in VEHICLE_WEIGHTS}
            for lane in lane_names
        }

    averages = {}
    for lane in lane_names:
        averages[lane] = {
            vehicle: sum(
                frame.get(lane, {}).get(vehicle, 0)
                for frame in frame_counts
            ) / len(frame_counts)
            for vehicle in VEHICLE_WEIGHTS
        }
    return averages
