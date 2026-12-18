# -*- coding: utf-8 -*-
"""Independent pilot for gear tooth-periodicity extraction.

Does not import or modify gear_system.py and does not control any robot.
Uses contour geometry, angular-radius signals, and an FFT peak to estimate
number of teeth. The filename is used ONLY for optional ground-truth display.

Example:
    python gear_polar_pilot.py --input images --output polar_pilot_results
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
REFERENCE_TEETH = {"B": 24, "C": 40, "D": 25, "E": 22}  # evaluation only


def load_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def circular_smooth(signal, sigma_bins):
    """Cyclic Gaussian smoothing in Fourier space (no SciPy required)."""
    n = len(signal)
    freq = np.fft.rfftfreq(n)
    kernel = np.exp(-0.5 * (2 * np.pi * freq * sigma_bins) ** 2)
    return np.fft.irfft(np.fft.rfft(signal) * kernel, n=n)


def extract_outer_contour(gray, threshold):
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No foreground contour found")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1000:
        raise ValueError("Largest foreground contour is too small")
    mom = cv2.moments(contour)
    if mom["m00"] == 0:
        raise ValueError("Contour has zero area")
    center = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"])
    return contour, center


def angle_radius_signal(contour, center, n_angles=4096):
    """Maximum contour radius in each angle bin, with circular interpolation."""
    coords = contour.reshape(-1, 2).astype(np.float64)
    dx = coords[:, 0] - center[0]
    dy = coords[:, 1] - center[1]
    angles = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    radius = np.hypot(dx, dy)
    index = np.minimum((angles * n_angles / (2 * np.pi)).astype(int), n_angles - 1)
    radial = np.zeros(n_angles, dtype=np.float64)
    np.maximum.at(radial, index, radius)
    observed = np.flatnonzero(radial > 0)
    if len(observed) < n_angles // 5:
        raise ValueError("Too few observed angular bins")
    # Repeat first/last observations across the +/-2pi boundary.
    support = np.r_[observed[-1] - n_angles, observed, observed[0] + n_angles]
    values = np.r_[radial[observed[-1]], radial[observed], radial[observed[0]]]
    return np.interp(np.arange(n_angles), support, values)


def analyze_image(path, threshold=50, min_teeth=12, max_teeth=60):
    gray = load_gray(path)
    contour, center = extract_outer_contour(gray, threshold)
    radial = angle_radius_signal(contour, center)
    smooth = circular_smooth(radial, 3)
    trend = circular_smooth(smooth, 150)
    tooth_profile = smooth - trend
    spectrum = np.abs(np.fft.rfft(tooth_profile))
    candidates = np.arange(min_teeth, max_teeth + 1)
    ordered = candidates[np.argsort(spectrum[candidates])[::-1]]
    count = int(ordered[0])
    next_count = int(ordered[1])
    peak_ratio = float(spectrum[count] / max(spectrum[next_count], 1e-9))
    # The ratio is a diagnostic only, not a calibrated probability/confidence.
    stem_label = path.stem.upper().split("_")[0]
    gt = REFERENCE_TEETH.get(stem_label)
    result = {
        "image": path.name,
        "image_shape": list(gray.shape),
        "threshold": int(threshold),
        "center_px": [round(float(center[0]), 2), round(float(center[1]), 2)],
        "predicted_teeth": count,
        "second_spectrum_peak": next_count,
        "peak_ratio_diagnostic": round(peak_ratio, 3),
        "ground_truth_teeth_from_filename": gt,
        "correct_for_known_example": (count == gt) if gt is not None else None,
    }
    return result, gray, contour, radial, tooth_profile, spectrum


def draw_diagnostics(axes, image_path, analysis):
    result, gray, contour, radial, profile, spectrum = analysis
    ax0, ax1, ax2 = axes
    ax0.imshow(gray, cmap="gray", vmin=0, vmax=255)
    pts = contour[:, 0, :]
    ax0.plot(pts[:, 0], pts[:, 1], color="lime", linewidth=0.7)
    ax0.plot(result["center_px"][0], result["center_px"][1], "r+", markersize=8)
    ax0.set_title(f"{image_path.name} | outline", fontsize=11)
    ax0.set_axis_off()
    ax1.plot(np.linspace(0, 360, len(profile), endpoint=False), profile, lw=0.9)
    ax1.set_xlim(0, 360)
    ax1.set_xlabel("Angle (degrees)")
    ax1.set_ylabel("Radial variation (px)")
    ax1.grid(alpha=0.2)
    ax1.set_title("Angular radius profile", fontsize=11)
    band = np.arange(12, 61)
    ax2.plot(band, spectrum[band], lw=1.1)
    predicted = result["predicted_teeth"]
    ax2.axvline(predicted, color="tab:red", ls="--", lw=1)
    ax2.set_xlim(12, 60)
    ax2.set_xlabel("Angular cycles / revolution")
    ax2.set_ylabel("FFT amplitude")
    ax2.grid(alpha=0.2)
    ax2.set_title(f"Estimated teeth: {predicted}", fontsize=11)


def main():
    parser = argparse.ArgumentParser(description="Pilot polar-contour tooth-count test")
    parser.add_argument("--input", type=Path, required=True, help="Image or directory of images")
    parser.add_argument("--output", type=Path, default=Path("polar_pilot_results"))
    parser.add_argument("--threshold", type=int, default=50, help="Gray segmentation threshold")
    args = parser.parse_args()
    paths = [args.input] if args.input.is_file() else sorted(
        x for x in args.input.rglob("*") if x.suffix.lower() in EXTENSIONS and x.is_file()
    )
    if not paths:
        parser.error("No input images found")
    args.output.mkdir(parents=True, exist_ok=True)
    analyses, results = [], []
    for path in paths:
        try:
            analysis = analyze_image(path, threshold=args.threshold)
            result = analysis[0]
            analyses.append((path, analysis))
            results.append(result)
            gt = result["ground_truth_teeth_from_filename"]
            truth_text = f", reference={gt}" if gt is not None else ""
            print(f"{path.name}: estimated={result['predicted_teeth']}{truth_text}, "
                  f"peak_ratio={result['peak_ratio_diagnostic']:.2f}")
        except (ValueError, cv2.error) as exc:
            print(f"{path.name}: FAILED: {exc}")
            results.append({"image": path.name, "error": str(exc)})
    (args.output / "polar_pilot_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if analyses:
        fig, axs = plt.subplots(len(analyses), 3, figsize=(15, len(analyses) * 3.4),
                                squeeze=False)
        for row, (path, analysis) in enumerate(analyses):
            draw_diagnostics(axs[row], path, analysis)
        fig.tight_layout(pad=2)
        fig.savefig(args.output / "polar_diagnostics.png", dpi=150)
        plt.close(fig)
    print(f"Results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
