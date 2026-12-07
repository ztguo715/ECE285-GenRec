#!/usr/bin/env python3
"""Verify that committed artifacts reproduce the final report's tables."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path


FINAL = Path(__file__).resolve().parents[1]
RESULTS = FINAL / "results"
DIAGNOSTICS = FINAL / "diagnostics" / "results"
REPORT = FINAL / "report" / "Generative_Latent_Projection.pdf"


def load(path: Path):
    return json.loads(path.read_text())


def mean(values):
    return statistics.fmean(values)


def close(actual, expected, tolerance=5e-5, label="value"):
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{label}: expected {expected}, found {actual}")


def percent(actual, expected, label):
    close(100 * actual, expected, tolerance=0.011, label=label)


def synthetic_checks():
    base = load(DIAGNOSTICS / "synthetic_10seeds.json")
    overlap = load(DIAGNOSTICS / "synthetic_10seeds_overlap.json")
    rows = {
        "single": (base["single"], (100.00, 100.00, 100.00, 0.00)),
        "orthogonal": (base["orthogonal"], (99.82, 99.80, 96.69, -3.13)),
        "overlap 0.15": (overlap["overlap_spread0.15"], (86.77, 86.77, 92.23, 5.46)),
        "overlap 0.10": (overlap["overlap_spread0.1"], (69.23, 69.14, 85.36, 16.13)),
        "overlap 0.05": (overlap["overlap_spread0.05"], (58.09, 58.06, 76.22, 18.13)),
    }
    for name, (record, expected) in rows.items():
        observed = (
            record["mean_sd"]["det_S1"][0],
            record["mean_sd"]["noise_S4"][0],
            record["mean_sd"]["cvae_S4"][0],
            record["cvaeS4_minus_det"]["mean"],
        )
        for index, (actual, target) in enumerate(zip(observed, expected)):
            close(actual, target, tolerance=0.011, label=f"Table 1 {name} column {index}")


def primary_checks():
    summary = load(RESULTS / "summary.json")
    data = summary["data"]
    expected_data = {
        "users": 24772,
        "items": 9922,
        "events": 206153,
        "training_events": 156609,
    }
    for key, expected in expected_data.items():
        if data[key] != expected:
            raise AssertionError(f"dataset {key}: expected {expected}, found {data[key]}")
    if data["split_examples"] != {"train": 131837, "valid": 2048, "test": 4096}:
        raise AssertionError("fixed split sizes do not match the report")
    if summary["diagnostics"] != {"test": 4096, "bank": 4084, "gate": 1393, "both": 1389}:
        raise AssertionError("gate/prototype diagnostics do not match the report")

    metrics = summary["metrics"]
    for method, values in {
        "beam": (None, 8.72, 6.41),
        "det_S1": (21.04, 8.14, 6.18),
        "noise_S4": (21.01, 8.16, 6.18),
        "cvae_S4": (20.04, 8.08, 6.15),
    }.items():
        stage1, recall10, ndcg10 = values
        if stage1 is not None:
            percent(metrics[method]["recall300"], stage1, f"Table 2 {method} stage1")
        percent(metrics[method]["recall10"], recall10, f"Table 2 {method} recall10")
        percent(metrics[method]["ndcg10"], ndcg10, f"Table 2 {method} ndcg10")

    paired = summary["paired"]
    comparisons = {
        "cvae_S4 minus det_S1": ((-1.00, -1.60, -0.41), (-0.06, -0.22, 0.11)),
        "cvae_S4 minus noise_S4": ((-0.97, -1.52, -0.43), (-0.08, -0.24, 0.07)),
        "noise_S4 minus det_S1": ((-0.03, -0.22, 0.16), (0.02, -0.02, 0.08)),
        "cvae_S8 minus cvae_S1": ((1.56, 0.94, 2.20), (0.27, 0.02, 0.51)),
    }
    for name, expected in comparisons.items():
        for metric, targets in zip(("recall300", "recall10"), expected):
            for actual, target in zip(paired[name][metric], targets):
                percent(actual, target, f"Table 3 {name} {metric}")


def discrete_and_timing_checks():
    d2 = load(DIAGNOSTICS / "d2_final.json")
    d2_rows = [d2[f"d2_enum_{seed}"] for seed in (11, 22, 33)]
    for key, expected in (("stage1", 22.95), ("recall10", 8.13), ("ndcg10", 6.17)):
        percent(mean(row[key] for row in d2_rows), expected, f"Table 2 d2 {key}")

    matched = load(DIAGNOSTICS / "mdn.json")
    matched_rows = [matched[f"det_ref_{seed}"] for seed in (11, 22, 33)]
    for key, expected in (("k8_M300_stage1", 20.55), ("k8_M300_recall10", 8.19), ("k8_M300_ndcg10", 6.19)):
        percent(mean(row[key] for row in matched_rows), expected, f"Table 2 matched det {key}")

    mixture = load(DIAGNOSTICS / "mdn_k64.json")
    mixture_rows = [mixture[str(seed)]["k8_M300"] for seed in (11, 22, 33)]
    for key, expected in (("stage1", 23.01), ("recall10", 8.10), ("ndcg10", 6.17)):
        percent(mean(row[key] for row in mixture_rows), expected, f"Table 2 vMF {key}")

    timing = load(DIAGNOSTICS / "timing_all_3runs.json")["runs"]
    expected = {
        "beam_S1": (6.08, 1.00),
        "det_S1": (17.37, 2.88),
        "noise_S4": (21.18, 3.46),
        "cvae_S4": (22.77, 3.67),
        "d2_enum_S1": (26.91, 4.46),
        "det_exhaustive_S1": (31.79, 5.27),
        "mdn_K64_S1": (49.05, 8.13),
    }
    for method, (target_ms, target_ratio) in expected.items():
        medians = [run["summary"][method]["median"] for run in timing]
        beam = [run["summary"]["beam_S1"]["median"] for run in timing]
        close(statistics.median(medians), target_ms, tolerance=0.011, label=f"Table 2 {method} latency")
        close(
            statistics.median(value / base for value, base in zip(medians, beam)),
            target_ratio,
            tolerance=0.011,
            label=f"Table 2 {method} ratio",
        )


def grid_checks():
    grid = load(DIAGNOSTICS / "diag_test_8-32_50-100-300.json")
    expected = {
        "k8_M50": (7.89, 10.10, 10.08, 9.73, 33.72),
        "k8_M100": (11.06, 13.20, 13.12, 12.24, 33.89),
        "k8_M300": (19.19, 21.04, 21.05, 20.04, 33.91),
        "k32_M50": (7.89, 10.81, 10.73, 9.85, 62.92),
        "k32_M100": (11.06, 14.75, 14.51, 13.15, 64.33),
        "k32_M300": (19.19, 24.80, 24.48, 22.49, 64.67),
    }
    suffixes = ("zero_S1", "det_S1", "noise_S4", "cvae_S4", "oracle_S1")
    for prefix, targets in expected.items():
        for suffix, target in zip(suffixes, targets):
            percent(grid[f"{prefix}_{suffix}"]["recall"], target, f"Table 5 {prefix} {suffix}")


def report_check():
    digest = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    expected = "1f20d95410b4957f87c7f28ed971ee030a7f8f4107b4b9eb06d5be59abc13ce1"
    if digest != expected:
        raise AssertionError(f"final report SHA-256 mismatch: {digest}")


def main():
    report_check()
    synthetic_checks()
    primary_checks()
    discrete_and_timing_checks()
    grid_checks()
    print("OK: committed artifacts match the final report (Tables 1–5 and Table 2 timing).")


if __name__ == "__main__":
    main()

