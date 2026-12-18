# -*- coding: utf-8 -*-
"""Repeat-acquisition evaluation for the frozen Joint3Local gear recognizer.

This script evaluates 120 independently acquired images in four fixed groups.
It mirrors run_local3() in gear_full_pipeline_verify.py and uses the existing
frozen modules without changing thresholds, gates, or LocalRefine settings.

Expected input layout:
    repeatability_images/
        B_center_0/       # 30 images, B gear, 24 teeth
        C_center_0/       # 30 images, C gear, 40 teeth
        C_leftup_45/      # 30 images, C gear, 40 teeth
        D_leftup_45/      # 30 images, D gear, 25 teeth

Place this script in the SAME project directory as the original modules:
    gear_polar_pilot.py
    gear_geometry_consistency_pilot.py
    gear_third_stage_recovery.py
    gear_recovery_local_refine.py
    and their existing dependencies.

Run from PyCharm or command line:
    python repeatability_test_joint3local.py --input repeatability_images

Optional:
    --output repeatability_results
    --expected-per-group 30
    --dry-run

The script reads original images only. It does not rename, modify, or delete them.
Ground-truth labels are used only after prediction to calculate evaluation metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from gear_polar_pilot import EXTENSIONS, load_gray
    from gear_geometry_consistency_pilot import analyze
    from gear_third_stage_recovery import accepted, full13_geometry, RATIO_GATE
    from gear_recovery_local_refine import calculate
except ImportError as exc:
    raise SystemExit(
        "Could not import the frozen gear-recognition modules. Place this script "
        "beside the original project modules and their dependencies. Missing/import "
        f"error: {exc}"
    ) from exc


# Folder name: (model, reference tooth count, position, angle)
GROUPS = {
    "B_center_0": ("B", 24, "center", "0 deg"),
    "C_center_0": ("C", 40, "center", "0 deg"),
    "C_leftup_45": ("C", 40, "upper-left", "45 deg"),
    "D_leftup_45": ("D", 25, "upper-left", "45 deg"),
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_SEEDS = 2

DETAIL_FIELDS = [
    "group", "model", "reference_teeth", "position", "angle", "file",
    "decision", "selected_stage", "predicted_teeth", "correct_accept",
    "wrong_accept", "rejected", "selected_threshold", "peak_ratio",
    "detected_peaks", "peak_count_error", "angular_pitch_cv",
    "radial_modulation", "touch_frame", "geometry_caution",
    "used_background", "used_third_stage", "third_stage_threshold_trials",
    "third_stage_refined", "third_stage_seeds", "processing_time_ms",
    "processing_error", "diagnostic_error",
]

RATIO_STAGE_FIELDS = [
    "group", "model", "reference_teeth", "selected_stage", "valid_peak_ratio_n",
    "peak_ratio_mean", "peak_ratio_sd", "peak_ratio_cv_pct",
]

SUMMARY_FIELDS = [
    "group", "model", "reference_teeth", "position", "angle", "n_images", "n_processed",
    "correct_accept", "wrong_accept", "rejected",
    "correct_accept_rate_pct", "wrong_accept_rate_pct", "reject_rate_pct",
    "coverage_pct", "accepted_accuracy_pct",
    "valid_peak_ratio_n", "peak_ratio_mean", "peak_ratio_sd", "peak_ratio_cv_pct",
    "triangle_selected_n", "background_mad_selected_n", "local_refine_selected_n",
    "processing_errors",
]


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def safe_value(row: dict, key: str):
    value = row.get(key, "")
    return "" if value is None else value


def run_frozen_joint3local(gray: np.ndarray) -> dict:
    """Mirror the frozen run_local3() decision path and retain final diagnostics.

    Decision sequence is unchanged:
      Triangle + joint gate -> BackgroundMAD + joint gate -> LocalRefine.
    The ground-truth tooth count is not passed to this function.
    """
    started = time.perf_counter()
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    decision = "REJECT"
    predicted = ""
    selected_stage = "none"
    selected_threshold = ""
    peak_ratio = ""
    detected_peaks = ""
    peak_count_error = ""
    angular_pitch_cv = ""
    radial_modulation = ""
    touch_frame = ""
    geometry_caution_value = ""
    used_background = 0
    used_third_stage = 0
    third_stage_threshold_trials = 0
    third_stage_refined = 0
    third_stage_seeds = ""
    processing_error_parts: list[str] = []
    diagnostic_error = ""
    local_result = None

    try:
        triangle = analyze(blurred, "TriangleGlobal")
        if accepted(triangle, True):
            decision = "ACCEPT_TRIANGLE"
            predicted = int(triangle["predicted_teeth"])
            selected_stage = "Triangle"
            selected_threshold = safe_value(triangle, "threshold")
            peak_ratio = safe_value(triangle, "peak_ratio")
            detected_peaks = safe_value(triangle, "n_detected_peaks")
            peak_count_error = safe_value(triangle, "peak_count_error")
            angular_pitch_cv = safe_value(triangle, "angular_pitch_cv")
            radial_modulation = safe_value(triangle, "radial_modulation")
            touch_frame = safe_value(triangle, "touch_frame")
            geometry_caution_value = int(not accepted(triangle, True))
        else:
            used_background = 1
            background = analyze(blurred, "BackgroundMAD")
            if accepted(background, True):
                decision = "ACCEPT_MAD"
                predicted = int(background["predicted_teeth"])
                selected_stage = "BackgroundMAD"
                selected_threshold = safe_value(background, "threshold")
                peak_ratio = safe_value(background, "peak_ratio")
                detected_peaks = safe_value(background, "n_detected_peaks")
                peak_count_error = safe_value(background, "peak_count_error")
                angular_pitch_cv = safe_value(background, "angular_pitch_cv")
                radial_modulation = safe_value(background, "radial_modulation")
                touch_frame = safe_value(background, "touch_frame")
                geometry_caution_value = int(not accepted(background, True))
            else:
                used_third_stage = 1
                selected_stage = "LocalRefine"
                local_result = calculate(blurred, "LocalRefine", max_seeds=MAX_SEEDS)
                third_stage_threshold_trials = int(local_result.get("threshold_trials", 0) or 0)
                third_stage_refined = int(local_result.get("refined", 0) or 0)
                third_stage_seeds = safe_value(local_result, "coarse_seed_thresholds")
                selected_threshold = safe_value(local_result, "selected_threshold")
                peak_ratio = safe_value(local_result, "peak_ratio")
                geometry_caution_value = safe_value(local_result, "geometry_caution")
                if local_result.get("error"):
                    processing_error_parts.append(str(local_result["error"]))
                if local_result.get("decision") == "ACCEPT":
                    decision = "ACCEPT_LOCAL"
                    predicted = int(local_result["prediction"])

    except (cv2.error, ValueError, IndexError, FloatingPointError, TypeError, KeyError) as exc:
        processing_error_parts.append(type(exc).__name__ + ": " + str(exc))

    # Keep algorithm processing time separate from optional diagnostic extraction.
    processing_time_ms = round((time.perf_counter() - started) * 1000.0, 3)

    # LocalRefine's frozen selector returns the selected threshold and spectral
    # ratio. Re-evaluate geometry at that threshold only to export diagnostics;
    # this post-hoc calculation never changes the algorithm decision.
    if selected_stage == "LocalRefine" and selected_threshold != "":
        try:
            geometry = full13_geometry(blurred, int(selected_threshold))
            if predicted != "" and int(geometry["predicted_teeth"]) != int(predicted):
                diagnostic_error = "Selected-threshold geometry tooth count does not match the accepted prediction"
            detected_peaks = geometry.get("n_detected_peaks", "")
            peak_count_error = geometry.get("peak_count_error", "")
            angular_pitch_cv = geometry.get("angular_pitch_cv", "")
            radial_modulation = geometry.get("radial_modulation", "")
            touch_frame = geometry.get("touch_frame", "")
        except (cv2.error, ValueError, IndexError, FloatingPointError, TypeError, KeyError) as exc:
            diagnostic_error = type(exc).__name__ + ": " + str(exc)

    return {
        "decision": decision,
        "selected_stage": selected_stage,
        "predicted_teeth": predicted,
        "selected_threshold": selected_threshold,
        "peak_ratio": peak_ratio,
        "detected_peaks": detected_peaks,
        "peak_count_error": peak_count_error,
        "angular_pitch_cv": angular_pitch_cv,
        "radial_modulation": radial_modulation,
        "touch_frame": touch_frame,
        "geometry_caution": geometry_caution_value,
        "used_background": used_background,
        "used_third_stage": used_third_stage,
        "third_stage_threshold_trials": third_stage_threshold_trials,
        "third_stage_refined": third_stage_refined,
        "third_stage_seeds": third_stage_seeds,
        "processing_time_ms": processing_time_ms,
        "processing_error": "; ".join(processing_error_parts),
        "diagnostic_error": diagnostic_error,
    }


def discover_groups(input_root: Path, expected_per_group: int) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    problems = []

    for folder_name in GROUPS:
        folder = input_root / folder_name
        if not folder.is_dir():
            problems.append(f"Missing group folder: {folder}")
            continue
        images = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            problems.append(f"No images found in: {folder}")
        if expected_per_group > 0 and len(images) != expected_per_group:
            problems.append(
                f"{folder_name}: expected {expected_per_group} images, found {len(images)}"
            )
        found[folder_name] = images

    if problems:
        message = "Input dataset check failed:\n- " + "\n- ".join(problems)
        message += (
            "\n\nExpected folder names:\n"
            "  B_center_0, C_center_0, C_leftup_45, D_leftup_45"
        )
        raise ValueError(message)

    return found


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator: int, denominator: int) -> float | str:
    return round(100.0 * numerator / denominator, 2) if denominator else ""


def summarize_group(group_name: str, rows: list[dict]) -> dict:
    model, reference_teeth, position, angle = GROUPS[group_name]
    n = len(rows)
    processing_errors = sum(bool(r.get("processing_error")) for r in rows)
    processed_n = n - processing_errors
    correct = sum(int(r["correct_accept"]) for r in rows)
    wrong = sum(int(r["wrong_accept"]) for r in rows)
    rejected = sum(int(r["rejected"]) for r in rows)
    accepted_n = correct + wrong

    ratios = [v for r in rows if (v := as_float(r["peak_ratio"])) is not None]
    ratio_mean = statistics.mean(ratios) if ratios else ""
    ratio_sd = statistics.stdev(ratios) if len(ratios) >= 2 else ""
    ratio_cv = (
        100.0 * ratio_sd / ratio_mean
        if ratios and len(ratios) >= 2 and ratio_mean != 0
        else ""
    )

    return {
        "group": group_name,
        "model": model,
        "reference_teeth": reference_teeth,
        "position": position,
        "angle": angle,
        "n_images": n,
        "n_processed": processed_n,
        "correct_accept": correct,
        "wrong_accept": wrong,
        "rejected": rejected,
        "correct_accept_rate_pct": pct(correct, processed_n),
        "wrong_accept_rate_pct": pct(wrong, processed_n),
        "reject_rate_pct": pct(rejected, processed_n),
        "coverage_pct": pct(accepted_n, processed_n),
        "accepted_accuracy_pct": pct(correct, accepted_n),
        "valid_peak_ratio_n": len(ratios),
        "peak_ratio_mean": round(ratio_mean, 6) if ratios else "",
        "peak_ratio_sd": round(ratio_sd, 6) if ratios and len(ratios) >= 2 else "",
        "peak_ratio_cv_pct": round(ratio_cv, 3) if ratio_cv != "" else "",
        "triangle_selected_n": sum(r["selected_stage"] == "Triangle" for r in rows),
        "background_mad_selected_n": sum(r["selected_stage"] == "BackgroundMAD" for r in rows),
        "local_refine_selected_n": sum(r["selected_stage"] == "LocalRefine" for r in rows),
        "processing_errors": processing_errors,
    }



def summarize_peak_ratio_by_stage(group_name: str, rows: list[dict]) -> list[dict]:
    model, reference_teeth, _, _ = GROUPS[group_name]
    summaries = []
    for stage in ("Triangle", "BackgroundMAD", "LocalRefine"):
        values = [
            value for row in rows if row["selected_stage"] == stage
            if (value := as_float(row["peak_ratio"])) is not None
        ]
        mean_value = statistics.mean(values) if values else ""
        sd_value = statistics.stdev(values) if len(values) >= 2 else ""
        cv_value = (100.0 * sd_value / mean_value
                    if len(values) >= 2 and mean_value != 0 else "")
        summaries.append({
            "group": group_name,
            "model": model,
            "reference_teeth": reference_teeth,
            "selected_stage": stage,
            "valid_peak_ratio_n": len(values),
            "peak_ratio_mean": round(mean_value, 6) if values else "",
            "peak_ratio_sd": round(sd_value, 6) if len(values) >= 2 else "",
            "peak_ratio_cv_pct": round(cv_value, 3) if cv_value != "" else "",
        })
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repeat-acquisition evaluation using the frozen Joint3Local algorithm"
    )
    parser.add_argument("--input", required=True, type=Path, help="Root folder containing the four group folders")
    parser.add_argument("--output", type=Path, default=None, help="Output folder; default: INPUT/repeatability_results")
    parser.add_argument("--expected-per-group", type=int, default=30,
                        help="Expected image count in each group; use 0 to disable exact-count checking")
    parser.add_argument("--dry-run", action="store_true", help="Only check folders and image counts; do not run recognition")
    args = parser.parse_args()

    input_root = args.input.expanduser().resolve()
    if not input_root.is_dir():
        parser.error(f"Input folder does not exist: {input_root}")
    if args.expected_per_group < 0:
        parser.error("--expected-per-group must be >= 0")

    try:
        groups = discover_groups(input_root, args.expected_per_group)
    except ValueError as exc:
        parser.error(str(exc))

    total_images = sum(len(paths) for paths in groups.values())
    print("Dataset check:")
    for name, paths in groups.items():
        model, teeth, position, angle = GROUPS[name]
        print(f"  {name}: {len(paths)} images | model={model} | teeth={teeth} | {position}, {angle}")
    print(f"Total images: {total_images}")

    if args.dry_run:
        print("DRY RUN complete. No images were processed and no files were modified.")
        return 0

    output_root = (args.output.expanduser().resolve() if args.output else
                   input_root / "repeatability_results")
    output_root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    ratio_stage_rows: list[dict] = []

    for group_name, paths in groups.items():
        model, reference_teeth, position, angle = GROUPS[group_name]
        group_rows = []
        print(f"\nProcessing {group_name} ({len(paths)} images)...")

        for index, image_path in enumerate(paths, start=1):
            relative_file = image_path.relative_to(input_root).as_posix()
            try:
                gray = load_gray(image_path)
                if gray is None or getattr(gray, "ndim", 0) != 2:
                    raise ValueError("Image loader did not return a single-channel grayscale image")
                result = run_frozen_joint3local(gray)

                predicted = result["predicted_teeth"]
                accepted_flag = predicted != "" and predicted is not None
                correct = int(accepted_flag and int(predicted) == reference_teeth)
                wrong = int(accepted_flag and int(predicted) != reference_teeth)
                rejected = int(not accepted_flag)

                row = {
                    "group": group_name,
                    "model": model,
                    "reference_teeth": reference_teeth,
                    "position": position,
                    "angle": angle,
                    "file": relative_file,
                    **result,
                    "correct_accept": correct,
                    "wrong_accept": wrong,
                    "rejected": rejected,
                }
            except Exception as exc:
                row = {
                    "group": group_name,
                    "model": model,
                    "reference_teeth": reference_teeth,
                    "position": position,
                    "angle": angle,
                    "file": relative_file,
                    "decision": "PROCESSING_ERROR",
                    "selected_stage": "error",
                    "predicted_teeth": "",
                    "correct_accept": 0,
                    "wrong_accept": 0,
                    "rejected": 0,
                    "processing_error": type(exc).__name__ + ": " + str(exc),
                    "diagnostic_error": "",
                }

            group_rows.append(row)
            detail_rows.append(row)
            print(
                f"  [{index:02d}/{len(paths):02d}] {image_path.name} | "
                f"{row.get('decision', '')} | pred={row.get('predicted_teeth', '')} | "
                f"R={row.get('peak_ratio', '')}"
            )

        summary_rows.append(summarize_group(group_name, group_rows))
        ratio_stage_rows.extend(summarize_peak_ratio_by_stage(group_name, group_rows))

    write_csv(output_root / "repeatability_details.csv", DETAIL_FIELDS, detail_rows)
    write_csv(output_root / "repeatability_summary.csv", SUMMARY_FIELDS, summary_rows)
    write_csv(output_root / "peak_ratio_by_stage.csv", RATIO_STAGE_FIELDS, ratio_stage_rows)

    run_info = {
        "algorithm": "Joint3Local",
        "decision_sequence": "Triangle -> BackgroundMAD -> LocalRefine",
        "spectral_ratio_gate": float(RATIO_GATE),
        "local_refine_max_seeds": MAX_SEEDS,
        "opencv_threads": cv2.getNumThreads(),
        "input_root": str(input_root),
        "total_images": total_images,
        "group_counts": {name: len(paths) for name, paths in groups.items()},
        "ground_truth_used_for_decision": False,
        "images_modified": False,
        "peak_ratio_cv_population": "final selected candidate with a finite peak ratio; rejected cases may contribute if a candidate ratio exists",
        "cv_definition": "sample standard deviation / mean * 100 percent",
    }
    with (output_root / "run_info.json").open("w", encoding="utf-8") as stream:
        json.dump(run_info, stream, ensure_ascii=False, indent=2)

    print("\nREPEAT-ACQUISITION SUMMARY")
    for row in summary_rows:
        print(
            f"{row['group']:14s} n={row['n_images']:2d} | "
            f"correct={row['correct_accept']:2d} | wrong={row['wrong_accept']:2d} | "
            f"reject={row['rejected']:2d} | correct_accept_rate={row['correct_accept_rate_pct']}% | "
            f"R_CV={row['peak_ratio_cv_pct']}% | errors={row['processing_errors']}"
        )
    print(f"\nSaved results to: {output_root}")
    print("Check repeatability_details.csv for per-image results and diagnostics.")
    print("Check repeatability_summary.csv for the four group summaries.")
    print("Check peak_ratio_by_stage.csv for peak-ratio variability separated by selected stage.")
    print("Original images were read only and were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
