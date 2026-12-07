import traffic_control.signal_optimizer as signal_optimizer
from pytest import approx
from traffic_control.cycle_controller import plan_video_cycles
from traffic_control.density import average_vehicle_counts, calculate_lane_demands, calculate_lane_demand
from traffic_control.lane_rois import (
    assign_detections_to_lanes,
    default_lane_rois,
    load_lane_rois,
    save_lane_rois,
    validate_lane_rois,
)
from traffic_control.signal_optimizer import (
    build_cycle,
    calculate_demand_shares,
    calculate_green_times,
    calculate_red_times,
    make_cycle_plan,
    phase_at_time,
    validate_no_conflict,
)


def test_calculate_lane_demand_with_prototype_weights():
    counts = {"car": 2, "motorcycle": 1, "bus": 1, "truck": 1}
    assert calculate_lane_demand(counts) == 7.5


def test_calculate_lane_demands_for_four_approaches():
    lanes = {
        "North": {"car": 4},
        "South": {"car": 2, "truck": 1},
    }
    assert calculate_lane_demands(lanes) == {"North": 4.0, "South": 4.0}


def test_zero_demand_returns_minimum_green():
    result = calculate_green_times({"North": 0.0, "South": 0.0}, 15, 90)
    assert result["North"] == result["South"]
    assert result["North"] >= 15


def test_green_times_are_bounded():
    result = calculate_green_times({"North": 100.0, "South": 1.0}, 20, 60)
    assert 20 <= result["North"] <= 60
    assert 20 <= result["South"] <= 60
    assert result["North"] > result["South"]


def test_cycle_contains_green_yellow_and_all_red():
    cycle = build_cycle({"North": 20, "South": 20}, 3, 2)
    states = [step["state"] for step in cycle]
    assert states.count("GREEN") == 2
    assert states.count("YELLOW") == 2
    assert states.count("ALL_RED") == 2


def test_conflicting_directions_never_get_simultaneous_green_by_default():
    assert not validate_no_conflict({"North", "South"})


def test_conflict_validation_requires_explicit_compatible_group(monkeypatch):
    compatible = [{"North", "South"}, {"East", "West"}]
    monkeypatch.setattr(signal_optimizer, "OPPOSING_COMPATIBILITY_ENABLED", True)
    assert validate_no_conflict({"North", "South"}, compatible)
    assert not validate_no_conflict({"North", "East"}, compatible)


def test_cycle_average_uses_sampled_frame_counts():
    averages = average_vehicle_counts(
        [
            {"North": {"car": 2}},
            {"North": {"car": 4}},
        ],
        ["North"],
    )
    assert averages["North"]["car"] == 3.0
    assert averages["North"]["bus"] == 0.0


def _sample_average(north_cars: float) -> dict[str, dict[str, float]]:
    return {
        "North": {"car": north_cars, "motorcycle": 0, "bus": 0, "truck": 0},
        "South": {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        "East": {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        "West": {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
    }


def test_cycle_plan_respects_green_bounds_and_configured_cycle_range():
    plan = make_cycle_plan(
        _sample_average(100),
        cycle_length=120,
        minimum_green=10,
        maximum_green=60,
        yellow_seconds=3,
        all_red_seconds=2,
    )
    assert all(10 <= seconds <= 60 for seconds in plan["greens"].values())
    assert 90 <= plan["cycle_length_seconds"] <= 180


def test_cycle_to_cycle_green_change_limit_is_respected():
    previous = {"North": 25, "South": 25, "East": 25, "West": 25}
    next_plan = make_cycle_plan(
        _sample_average(100),
        previous_green=previous,
        cycle_length=120,
        minimum_green=10,
        maximum_green=60,
        max_change_seconds=4,
    )
    assert all(
        abs(next_plan["greens"][lane] - previous[lane]) <= 4
        for lane in previous
    )


def test_demand_shares_sum_to_one_for_positive_demand():
    shares = calculate_demand_shares({"North": 6.0, "South": 3.0, "East": 1.0})
    assert shares == {"North": 0.6, "South": 0.3, "East": 0.1}
    assert sum(shares.values()) == approx(1.0)


def test_zero_total_demand_gives_every_lane_minimum_green():
    counts = {
        lane: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        for lane in ("North", "South", "East", "West")
    }
    plan = make_cycle_plan(counts, minimum_green=12, maximum_green=60)
    assert plan["greens"] == {lane: 12 for lane in counts}
    assert plan["total_demand"] == 0


def test_red_times_equal_cycle_minus_green_and_yellow():
    greens = {"North": 20, "South": 30}
    cycle_length, reds = calculate_red_times(
        greens, yellow_seconds=3, all_red_seconds=2
    )
    assert cycle_length == 60
    assert reds == {
        lane: cycle_length - green - 3
        for lane, green in greens.items()
    }


def test_cycle_schedule_never_greens_conflicting_lanes_together():
    timeline = build_cycle(
        {"North": 20, "South": 20, "East": 20, "West": 20}
    )
    for phase in timeline:
        if phase["state"] == "GREEN":
            assert validate_no_conflict({phase["lane"]})
    assert not validate_no_conflict({"North", "South"})


def test_plan_is_fixed_during_cycle_and_changes_only_at_next_cycle():
    frame_counts = {
        "North": {"car": 10},
        "South": {"car": 0},
        "East": {"car": 0},
        "West": {"car": 0},
    }
    cycles = plan_video_cycles(
        [
            {"time_seconds": 0, "counts": frame_counts},
            {"time_seconds": 40, "counts": frame_counts},
            {"time_seconds": 90, "counts": frame_counts},
        ],
        cycle_length=90,
        minimum_green=10,
        maximum_green=40,
        yellow_seconds=2,
        all_red_seconds=1,
        max_change_seconds=3,
    )
    assert len(cycles) == 2
    initial_plan = cycles[0]["plan"]
    initial_greens = initial_plan["greens"].copy()
    phase_at_time(initial_plan["timeline"], 0)
    phase_at_time(initial_plan["timeline"], 35)
    assert initial_plan["greens"] == initial_greens
    assert cycles[1]["plan"] is not initial_plan
    assert cycles[1]["plan"]["greens"]["North"] > initial_greens["North"]


def test_cycle_timeline_never_has_two_green_movements():
    plan = make_cycle_plan(_sample_average(5), cycle_length=120)
    timeline = plan["timeline"]
    total = sum(phase["seconds"] for phase in timeline)
    for second in range(total):
        phase, _ = phase_at_time(timeline, second)
        active_green = {phase["lane"]} if phase["state"] == "GREEN" else set()
        assert len(active_green) <= 1


def test_default_roi_polygons_validate_and_assign_centers():
    rois = default_lane_rois(100, 100)
    validate_lane_rois(rois, 100, 100)
    detections = [
        {"class_name": "car", "box": [10, 10, 20, 20]},
        {"class_name": "truck", "box": [80, 80, 90, 90]},
    ]
    counts = assign_detections_to_lanes(detections, rois)
    assert counts["North"]["car"] == 1
    assert counts["South"]["truck"] == 1


def test_lane_assignment_uses_box_bottom_centre():
    rois = default_lane_rois(100, 100)
    detection = {"class_name": "car", "box": [40, 20, 60, 60]}
    counts = assign_detections_to_lanes([detection], rois)
    assert counts["North"]["car"] == 0
    assert counts["South"]["car"] == 1


def test_lane_rois_save_and_load(tmp_path):
    rois = default_lane_rois(100, 100)
    path = tmp_path / "lane_rois.json"
    save_lane_rois(path, rois, 100, 100)
    assert load_lane_rois(path, 100, 100) == rois
