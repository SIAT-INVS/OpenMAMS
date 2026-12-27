"""Replay the three-UAV PMAS resource allocation experiment."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .channel import build_real_channel_vectors, irc_channel_matrix
from .solver import DEFAULT_SOLVER, MEMCEN_SOLVERS, METHODS, minimum_power, solve_trial


DATASET = Path(__file__).resolve().parents[1] / "dataset" / "pmas"


def load_qom_matrix(path, ids):
    """Align rows with initial UAVs and columns with candidate UAVs."""
    data = json.loads(path.read_text())
    rows = [data["row_m0_uav_ids"].index(i) for i in ids]
    columns = [data["column_question_uav_ids"].index(i) for i in ids]

    def read_matrix(key):
        matrix = np.asarray(data.get(key), dtype=float)
        if matrix.shape != (len(ids), len(ids)) or not ((matrix >= 0) & (matrix <= 1)).all():
            raise ValueError(f"Invalid {key} matrix. Each UAV pair needs a value in [0, 1].")
        return matrix[np.ix_(rows, columns)]

    qom_matrix = read_matrix("qom")
    expected = 1.0 - read_matrix("gae_scores")
    np.fill_diagonal(expected, 0.0)
    if not np.allclose(qom_matrix, expected, rtol=0, atol=1e-12):
        raise ValueError("QoM matrix is inconsistent with GAE scores")
    return qom_matrix


def load_inputs(dataset):
    captions = dataset / "captions" / "captions.jsonl"
    gae_path = dataset / "gae" / "gae_scores.json"
    payload_path = dataset / "resource_allocation" / "payloads.json"
    qa_path = dataset / "qa" / "qa_table.json"
    payload = json.loads(payload_path.read_text())
    lookup = json.loads(qa_path.read_text())
    config = payload["reference_run"]
    ids = lookup["uav_universe"]
    if ids != [1, 2, 3] or set(payload["payloads"]) != {"1", "2", "3"}:
        raise ValueError("Expected UAVs 1, 2 and 3")
    if len(config["m0_schedule"]) != config["trial_count"] or not set(config["m0_schedule"]) <= set(ids):
        raise ValueError("Invalid initial memory schedule")
    with captions.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    tracks = []
    for uid in ids:
        track = sorted((r for r in rows if int(r["drone_id"]) == uid), key=lambda r: int(r["sequence_index"]))
        if len(track) != 40 or len({int(r["sequence_index"]) for r in track}) != 40:
            raise ValueError(f"Expected 40 distinct poses for UAV {uid}")
        # Caption position stores [x, y, yaw]. Height is a separate field.
        tracks.append([[r["position"][0], r["position"][1], r["z"]] for r in track])
    positions = np.stack(tracks, axis=1) * config["colmap_scale_m_per_unit"]
    if len(rows) != 120 or not np.isfinite(positions).all():
        raise ValueError("Invalid channel poses")
    qom_matrix = load_qom_matrix(gae_path, ids)
    evidence = lookup["reference_evidence"]
    counts = evidence["paired_targets_per_uav"]
    if sum(counts.values()) * 2 != lookup["question_count"]:
        raise ValueError("Expected two questions per evidence target")
    initial = payload["initial_images_per_m0_uav"]
    if initial != evidence["initial_images_per_m0_uav"]:
        raise ValueError("The memory lookup requires the reference initial sample")
    multiplier = payload["payload_model"]["multiplier"]
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Invalid traffic multiplier")
    for p in payload["payloads"].values():
        if p["measured_num_images"] * multiplier < initial or p["measured_bytes"] <= 0:
            raise ValueError("Invalid modeled payload")
    entries = {tuple(e["uav_ids"]): e for e in lookup["entries"]}
    expected = {tuple(i for i in ids if mask & (1 << (i - 1))) for mask in range(8)}
    if set(entries) != expected or len(lookup["entries"]) != 8:
        raise ValueError("Expected all eight UAV subsets")
    paths = (captions, payload_path, qa_path, gae_path)
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return payload, positions, qom_matrix, entries, counts, hashes


def create_channel(positions, config, seed):
    settings = {k: v for k, v in config["channel_config"].items()
                if k not in {"blockage_sampling", "blocked_small_scale"}}
    channels, blocked = build_real_channel_vectors(
        positions, seed=seed, receiver_xyz=config["receiver_colmap_xyz"], **settings
    )
    noise = config["system_config"]["sigma2"]
    return np.stack([irc_channel_matrix(frame, noise) for frame in channels]), blocked


def score_memory(m0, selected, entries, counts):
    available = tuple(sorted({m0, *selected}))
    entry = entries[available]
    covered = sum(counts[str(i)] for i in available)
    return {
        "available_uavs": ";".join(map(str, available)),
        "qa_oracle_accuracy": covered / sum(counts.values()),
        "qa_rag_accuracy": entry["accuracy"],
        "qa_presence_accuracy": entry["presence_accuracy"],
        "qa_where_accuracy": entry["where_accuracy"],
    }


def summarize(rows):
    summaries = []
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        stats = {"method": method, "memcen_solver": group[0]["memcen_solver"], "trials": len(group)}
        for metric in ("qa_rag_accuracy", "qa_presence_accuracy", "qa_where_accuracy",
                       "selected_qom", "selected_count", "raw_sum_rate_bps",
                       "final_sum_rate_bps", "total_power_w", "qa_oracle_accuracy"):
            values = [row[metric] for row in group]
            stats[metric + "_mean"] = np.mean(values)
            if metric in ("qa_oracle_accuracy", "qa_rag_accuracy"):
                stats[metric + "_std"] = np.std(values)
        summaries.append(stats)
    return summaries


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_on_median(effective, bits, qom, config, enum_active):
    """Measure the QoM gap on the same median channel and deadline as enumeration."""
    median = np.median(effective, axis=0)
    pso_active, *_ = solve_trial("memcen", median[None], bits, qom, config, memcen_solver="pso")
    required = bits / (config["T_total"] * config["B"])
    # The replay allows one extra second. Check the subset against the strict budget.
    feasible = minimum_power(median, pso_active, required, config) is not None
    optimum = float(qom[enum_active].sum())
    achieved = float(qom[pso_active].sum())
    gap = optimum - achieved if feasible else None
    return {
        "enum_uavs": ";".join(map(str, np.flatnonzero(enum_active) + 1)),
        "pso_uavs": ";".join(map(str, np.flatnonzero(pso_active) + 1)),
        "enum_qom": optimum, "pso_qom": achieved, "pso_subset_feasible": feasible,
        "qom_gap": gap, "relative_gap": gap / optimum if feasible and optimum > 0 else None,
    }


def run_benchmark(dataset, output, trials=None, methods=METHODS, *, memcen_solver=DEFAULT_SOLVER):
    payload, positions, qom_matrix, entries, counts, hashes = load_inputs(dataset)
    ref = payload["reference_run"]
    trials = ref["trial_count"] if trials is None else trials
    if not 1 <= trials <= ref["trial_count"]:
        raise ValueError("Trial count is outside the recorded schedule")
    if not methods or len(methods) != len(set(methods)) or not set(methods) <= set(METHODS):
        raise ValueError("Choose distinct supported methods")
    if memcen_solver not in MEMCEN_SOLVERS:
        raise ValueError(f"Unknown MemCen solver: {memcen_solver}")
    multiplier = payload["payload_model"]["multiplier"]
    uavs = [payload["payloads"][str(uid)] for uid in (1, 2, 3)]
    total_bits = np.array([u["measured_bytes"] / 1e6 * multiplier * 8e6 for u in uavs])
    image_counts = np.array([u["measured_num_images"] * multiplier for u in uavs])
    initial_share = payload["initial_images_per_m0_uav"] / image_counts
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    gaps = []
    for i, m0 in enumerate(ref["m0_schedule"][:trials]):
        qom = qom_matrix[m0 - 1]
        seed = ref["channel_seed_base"] + i
        effective, blocked = create_channel(positions, ref, seed)
        bits = total_bits.copy()
        bits[m0 - 1] -= total_bits[m0 - 1] * initial_share[m0 - 1]
        trial = {"trial": i + 1, "channel_seed": seed, "m0_uav": m0}
        for method in methods:
            active, power, raw_rate, rate = solve_trial(
                method, effective, bits, qom, ref["system_config"],
                memcen_solver=memcen_solver,
            )
            if method == "memcen" and memcen_solver == "enum":
                gap = compare_on_median(effective, bits, qom, ref["system_config"], active)
                gaps.append({**trial, **gap})
            selected = (np.flatnonzero(active) + 1).tolist()
            rows.append({
                **trial, "method": method,
                "memcen_solver": memcen_solver if method == "memcen" else "",
                "blocked_uavs": ";".join(map(str, np.flatnonzero(blocked) + 1)),
                "qom": ";".join(f"{v:.6g}" for v in qom),
                "selected_uavs": ";".join(map(str, selected)), "selected_count": len(selected),
                "selected_qom": qom[active].sum(),
                "power_w": ";".join(f"{v:.12g}" for v in power), "total_power_w": power.sum(),
                "raw_sum_rate_bps": raw_rate, "final_sum_rate_bps": rate,
                **score_memory(m0, selected, entries, counts),
            })
        print(f"Trial {i+1}/{trials}  M0=UAV{m0}  seed={seed}", flush=True)
    summary = summarize(rows)
    write_csv(output / "trials.csv", rows)
    write_csv(output / "summary_by_method.csv", summary)
    if gaps:
        write_csv(output / "median_gap.csv", gaps)
        valid = [r["qom_gap"] for r in gaps if r["pso_subset_feasible"]]
        mean_gap = f"{np.mean(valid):.4f}" if valid else "N/A"
        print(f"Median channel: mean QoM gap {mean_gap} ({len(valid)}/{trials} feasible PSO subsets)")
    manifest = {
        "input_sha256": hashes, "methods": list(methods), "trials": trials,
        "memcen_solver": memcen_solver if "memcen" in methods else None,
        "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "cvxpy", "clarabel")},
        "m0_schedule": ref["m0_schedule"][:trials], "channel_seed_base": ref["channel_seed_base"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for r in summary:
        label = f"MemCen ({memcen_solver.upper()})" if r["method"] == "memcen" else r["method"]
        print(f"{label:14}  QA {r['qa_rag_accuracy_mean']:6.2%}  "
              f"QoM {r['selected_qom_mean']:.3f}  uploads {r['selected_count_mean']:.2f}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", nargs="?", type=str.lower, choices=(*MEMCEN_SOLVERS, "enumeration"),
                        default=DEFAULT_SOLVER, help="PSO (default) or enumeration (enum) with a median-channel QoM gap check")
    parser.add_argument("--output", type=Path, help="Optional new directory for results")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="PMAS dataset root (default: dataset/pmas)")
    parser.add_argument("--trials", type=int, help="Run the first N trials (default: all 20)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    if args.solver == "enumeration":
        args.solver = "enum"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or Path(__file__).resolve().parent / "runs" / f"pmas_{args.solver}_{stamp}"
    try:
        run_benchmark(args.dataset, output, args.trials, args.methods, memcen_solver=args.solver)
        print(f"Results saved to {output.resolve()}")
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
