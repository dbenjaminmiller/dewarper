#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from native_tools import native_tool, work_dir


ROOT = Path(__file__).resolve().parents[1]
CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
GRID_ROWS = 45
GRID_COLUMNS = 35


def measured_staves(truth: dict) -> list[dict]:
    staves = []
    groups = sorted({row["group"] for row in truth["staff_lines"]})
    for group in groups:
        rows = [row for row in truth["staff_lines"] if row["group"] == group]
        assert len(rows) == 5, f"Expected five physical lines in staff {group}"
        curves = [np.asarray(row["image"], dtype=float) for row in rows]
        minimum_x = max(curve[:, 0].min() for curve in curves)
        maximum_x = min(curve[:, 0].max() for curve in curves)
        sample_x = np.linspace(minimum_x, maximum_x, 121)
        sample_y = np.column_stack(
            [np.interp(sample_x, curve[:, 0], curve[:, 1]) for curve in curves]
        )
        staves.append({
            "group": group,
            "x": sample_x,
            "y": sample_y,
            "left": curves[2][0].copy(),
            "right": curves[2][-1].copy(),
        })
    return staves


def remove_corner_observations(staves: list[dict], corner: int) -> tuple[list[dict], dict]:
    affected_count = max(1, (len(staves) + 2) // 3)
    affected_indices = set(
        range(affected_count) if corner < 2
        else range(len(staves) - affected_count, len(staves))
    )
    left_side = corner in (0, 3)
    affected_groups = []
    removed_samples = 0
    remaining = []
    for index, staff in enumerate(staves):
        sample_x = staff["x"].copy()
        sample_y = staff["y"].copy()
        left = staff["left"].copy()
        right = staff["right"].copy()
        if index in affected_indices:
            removal_count = int(round((len(sample_x) - 1) * 0.25))
            selection = slice(removal_count, None) if left_side else slice(None, -removal_count)
            sample_x = sample_x[selection]
            sample_y = sample_y[selection]
            if left_side:
                left = np.array([sample_x[0], sample_y[0, 2]])
            else:
                right = np.array([sample_x[-1], sample_y[-1, 2]])
            affected_groups.append(staff["group"])
            removed_samples += removal_count * 5
            assert len(sample_x) >= 80, "The intended surviving trace was truncated too far"
        remaining.append({
            "x": sample_x.tolist(),
            "y": sample_y.tolist(),
            "left": left.tolist(),
            "right": right.tolist(),
        })
    return remaining, {
        "missing_corner": CORNER_NAMES[corner],
        "affected_groups": affected_groups,
        "removed_width_fraction": 0.25,
        "removed_line_observation_samples": removed_samples,
        "remaining_staves": len(remaining),
    }


def evaluation_points(truth: dict) -> tuple[np.ndarray, int]:
    original_lines = np.concatenate([row["image"] for row in truth["staff_lines"]])
    corners = np.asarray(truth["music_corners_image"], dtype=float)
    sample_x, sample_y = np.meshgrid(
        np.linspace(0, truth["width"] - 1, GRID_COLUMNS),
        np.linspace(0, truth["height"] - 1, GRID_ROWS),
    )
    whole_frame = np.column_stack((sample_x.ravel(), sample_y.ravel()))
    return np.concatenate((original_lines, corners, whole_frame)), len(original_lines)


def measure(truth: dict, request: dict, result: dict, line_point_count: int) -> dict:
    points = np.asarray(request["probe"], dtype=float)
    recovered = np.asarray(result["inverse"], dtype=float) * result["pixel_scale"]
    roundtrip = np.asarray(result["roundtrip"], dtype=float)
    if not np.isfinite(recovered).all() or not np.isfinite(roundtrip).all():
        raise AssertionError("Nonfinite coordinates in the full withheld/whole-frame geometry")

    lines = []
    offset = 0
    for row in truth["staff_lines"]:
        count = len(row["image"])
        lines.append(recovered[offset:offset + count])
        offset += count
    assert offset == line_point_count
    ranges = [float(np.ptp(line[:, 1])) for line in lines]

    known_corners = np.asarray(truth["music_corners_flat"], dtype=float)
    left_coordinates = [
        line[0, 0] for line, row in zip(lines, truth["staff_lines"])
        if abs(row["flat"][0][0] - known_corners[0, 0]) < 1e-6
    ]
    right_coordinates = [
        line[-1, 0] for line, row in zip(lines, truth["staff_lines"])
        if abs(row["flat"][-1][0] - known_corners[1, 0]) < 1e-6
    ]
    assert len(left_coordinates) >= 10 and len(right_coordinates) >= 10

    corners = recovered[offset:offset + 4]
    rectangle_errors = [
        abs(corners[0, 1] - corners[1, 1]),
        abs(corners[2, 1] - corners[3, 1]),
        abs(corners[0, 0] - corners[3, 0]),
        abs(corners[1, 0] - corners[2, 0]),
    ]
    rectangle_width = 0.5 * (
        np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])
    )
    rectangle_height = 0.5 * (
        np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])
    )
    known_aspect = (
        np.linalg.norm(known_corners[1] - known_corners[0])
        / np.linalg.norm(known_corners[3] - known_corners[0])
    )
    recovered_aspect_ratio = (rectangle_width / rectangle_height) / known_aspect

    known_lines = np.concatenate([row["flat"] for row in truth["staff_lines"]])
    recovered_lines = recovered[:line_point_count]
    horizontal_scale = (
        np.cov(known_lines[:, 0], recovered_lines[:, 0], bias=True)[0, 1]
        / np.var(known_lines[:, 0])
    )
    vertical_scale = (
        np.cov(known_lines[:, 1], recovered_lines[:, 1], bias=True)[0, 1]
        / np.var(known_lines[:, 1])
    )
    frame = recovered[offset + 4:].reshape(GRID_ROWS, GRID_COLUMNS, 2)
    horizontal_step = np.diff(frame, axis=1)[:-1]
    vertical_step = np.diff(frame, axis=0)[:, :-1]
    signed_area = (
        horizontal_step[..., 0] * vertical_step[..., 1]
        - horizontal_step[..., 1] * vertical_step[..., 0]
    )
    return {
        "worst_full_withheld_line_range_px": max(ranges),
        "top_line_range_px": ranges[0],
        "bottom_line_range_px": ranges[-1],
        "left_edge_range_px": float(np.ptp(left_coordinates)),
        "right_edge_range_px": float(np.ptp(right_coordinates)),
        "rectangle_side_errors_px": [float(error) for error in rectangle_errors],
        "recovered_to_true_rectangle_aspect_ratio": float(recovered_aspect_ratio),
        "horizontal_to_vertical_scale_ratio": float(horizontal_scale / vertical_scale),
        "whole_frame_finite": True,
        "whole_frame_positive_orientation": bool(np.all(signed_area > 0)),
        "minimum_whole_frame_cell_area_px2": float(np.min(signed_area)),
        "roundtrip_max_px": float(np.max(np.linalg.norm(roundtrip - points, axis=1))),
    }


def acceptance_failures(metrics: dict) -> list[str]:
    failures = []
    if metrics["worst_full_withheld_line_range_px"] >= 4:
        failures.append("full withheld staff line range must be below 4 px")
    if metrics["left_edge_range_px"] >= 2 or metrics["right_edge_range_px"] >= 2:
        failures.append("withheld aligned staff endpoint range must be below 2 px on both sides")
    if max(metrics["rectangle_side_errors_px"]) >= 2:
        failures.append("each of the four withheld rectangle sides must align within 2 px")
    if abs(metrics["recovered_to_true_rectangle_aspect_ratio"] - 1) >= 0.05:
        failures.append("withheld rectangle aspect must be within 5% of physical truth")
    if abs(metrics["horizontal_to_vertical_scale_ratio"] - 1) >= 0.05:
        failures.append("horizontal/vertical physical scale ratio must be within 5%")
    if not metrics["whole_frame_positive_orientation"]:
        failures.append("the whole source frame must preserve positive orientation")
    if metrics["roundtrip_max_px"] >= 0.01:
        failures.append("whole-frame and withheld-point roundtrip must be below 0.01 px")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, help="default: native-geometry-probe of the build")
    parser.add_argument("--fixtures", type=Path, help="default: work_dir('synthetic')")
    parser.add_argument("--output-dir", type=Path, help="default: work_dir('corner-extrapolation')")
    args = parser.parse_args()
    args.probe = args.probe or native_tool("native-geometry-probe")
    args.fixtures = args.fixtures or work_dir("synthetic")
    args.output_dir = args.output_dir or work_dir("corner-extrapolation")
    fixture_paths = sorted(args.fixtures.glob("*/ground_truth.json"))
    assert len(fixture_paths) >= 3, "Generate physical fixtures with tests/make_physical_fixtures.py"
    assert args.probe.is_file(), f"Native geometry probe does not exist: {args.probe}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fixture_path in fixture_paths:
        truth = json.loads(fixture_path.read_text())
        original_staves = measured_staves(truth)
        points, line_point_count = evaluation_points(truth)
        for corner, corner_name in enumerate(CORNER_NAMES):
            observations, metadata = remove_corner_observations(original_staves, corner)
            case_name = f"{truth['name']}/{corner_name}"
            folder = args.output_dir / truth["name"] / corner_name
            folder.mkdir(parents=True, exist_ok=True)
            request = {
                "shape": [truth["height"], truth["width"]],
                "staves": observations,
                "probe": points.tolist(),
            }
            specification = folder / "request.json"
            specification.write_text(json.dumps(request) + "\n")
            run = subprocess.run(
                [str(args.probe.resolve()), str(specification.resolve())],
                capture_output=True, text=True,
            )
            (folder / "probe.log").write_text(run.stderr)
            record = {"fixture": truth["name"], **metadata}
            try:
                if run.returncode != 0:
                    raise AssertionError(f"Native probe exited {run.returncode}: {run.stderr}")
                result = json.loads(run.stdout)
                (folder / "result.json").write_text(json.dumps(result) + "\n")
                metrics = measure(truth, request, result, line_point_count)
                record.update(metrics)
                record["failures"] = acceptance_failures(metrics)
            except (AssertionError, ValueError, KeyError) as error:
                record["failures"] = [str(error)]
            record["passed"] = not record["failures"]
            summary[case_name] = record
            (folder / "measurements.json").write_text(json.dumps(record, indent=2) + "\n")
            print(case_name, json.dumps(record), flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    failures = [name for name, result in summary.items() if not result["passed"]]
    assert not failures, f"{len(failures)} corner extrapolation cases failed: {', '.join(failures)}"


if __name__ == "__main__":
    main()
