"""Build merged JSON and Markdown reports for benchmark runs."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from diffusion_bench.config_guard import hardware_candidates, verify_merged_commands
from diffusion_bench.generate_dashboard import (
    build_issue_report_comment,
    generate_dashboard,
)


FRAMEWORK_ORDER = {"sglang": 0, "vllm-omni": 1, "lightx2v": 2, "trtllm-visual": 3, "comfyui": 4, "diffusers": 5}
# GPU before NPU so a framework's two backends sit side by side, GPU as baseline.
DEVICE_ORDER = {"gpu": 0, "npu": 1}


def _load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def _git_head() -> str | None:
    try:
        ret = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except Exception:
        return None
    return ret.stdout.strip() or None


def _case_order(config_path: Path) -> dict[str, int]:
    config = _load(config_path)
    return {case["id"]: idx for idx, case in enumerate(config.get("cases", []))}


def _entry_device(entry: dict, fallback: str | None) -> str:
    return str(entry.get("device") or fallback or "gpu")


def _entry_sort_key(case_rank: dict[str, int], entry: dict) -> tuple[int, int, int, str, str, str]:
    case_id = str(entry.get("case_id") or "")
    framework = str(entry.get("framework") or "")
    device = str(entry.get("device") or "gpu")
    return (
        case_rank.get(case_id, 10_000),
        FRAMEWORK_ORDER.get(framework, 100),
        DEVICE_ORDER.get(device, 100),
        case_id,
        framework,
        device,
    )


def _merge_dict(dst: dict, src: dict | None) -> dict:
    if not isinstance(src, dict):
        return dst
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge_dict(dst[key], value)
        elif value is not None:
            dst[key] = copy.deepcopy(value)
    return dst


def _entry_score(entry: dict) -> int:
    """Rank a cell for cross-run dedup: measured > failed > bare status row.

    When several runs produced the same (case, framework, device) cell, keep the
    one that actually measured -- a failed rerun must not overwrite a successful
    earlier result. Equal scores keep the later run, preserving single-run
    last-wins behavior.
    """
    if entry.get("latency_s") is not None and not entry.get("error"):
        return 2
    if entry.get("error"):
        return 1
    return 0


def _merge_entries(
    runs: list[tuple[Path, dict]],
    key: str,
    case_rank: dict[str, int],
    prefer_success: bool = False,
) -> list[dict]:
    by_key: dict[tuple[str, str, str], dict] = {}
    for path, data in runs:
        run_device = str((data.get("hardware") or {}).get("device") or "gpu")
        for entry in data.get(key, []) or []:
            entry_key = (
                str(entry.get("case_id") or ""),
                str(entry.get("framework") or ""),
                _entry_device(entry, run_device),
            )
            cloned = copy.deepcopy(entry)
            cloned.setdefault("source_result", path.as_posix())
            cloned.setdefault("device", entry_key[2])
            existing = by_key.get(entry_key)
            if not prefer_success or existing is None or _entry_score(cloned) >= _entry_score(existing):
                by_key[entry_key] = cloned
    return sorted(by_key.values(), key=lambda entry: _entry_sort_key(case_rank, entry))


def merge_results(paths: list[Path], output_json: Path, config_path: Path, run_id: str | None = None, ignore_commit: bool = False) -> dict:
    runs = [(path, _load(path)) for path in paths]
    if not runs:
        raise ValueError("at least one result JSON is required")

    case_rank = _case_order(config_path)
    merged: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit_sha": "" if ignore_commit else (_git_head() or runs[-1][1].get("commit_sha") or "unknown"),
        "run_id": run_id or output_json.stem,
        "hardware": {},
        "sglang_runtime": {},
        "framework_runtime": {},
        # Which checkpoint each model id actually resolved to. Carried through
        # because a re-uploaded model turns a run-to-run comparison into
        # nonsense, and the id alone does not say.
        "model_revisions": {},
        "benchmark_env": {},
        "benchmark_framework_args": {},
        "benchmark_modes": [],
        "torch_compile_disabled": None,
        "reproduce_script": "scripts/generate_h200_report_artifacts.sh",
        "source_results": [],
        "results": _merge_entries(runs, "results", case_rank, ignore_commit),
        "throughput_results": _merge_entries(runs, "throughput_results", case_rank, ignore_commit),
    }

    # Guard: published rows must describe what the CURRENT config would run.
    # (Origin: a run was published whose commands had drifted from the declared
    # policy/config.) Warn by default; DIFFUSION_BENCH_STRICT_COMMANDS=1 fails.
    import os as _os

    config_data = _load(config_path)
    # Check against the hardware the run actually used. The verifier defaults to
    # h100, and nothing passed anything else, so every row of a Blackwell run
    # was compared with the profile h100 selects and reported as drift —
    # warnings on correct rows, and a hard refusal under
    # DIFFUSION_BENCH_STRICT_COMMANDS=1.
    # Derive candidates from the RUNS, not from `merged`: merged["hardware"] is
    # still empty here (it is filled in the loop below), so deriving from it
    # yields nothing and every row is checked against the wrong profile.
    run_hardware = [
        hw
        for _, data in runs
        if (hw := (data.get("hardware") or {}).get("hardware_profile_override"))
    ]
    if len(set(run_hardware)) > 1:
        print(
            "WARNING: results were produced on mixed hardware profiles "
            f"({sorted(set(run_hardware))}); checking commands against "
            f"{run_hardware[0]!r}"
        )
    candidates: list[str] = []
    for _, data in runs:
        for token in hardware_candidates(
            data.get("hardware"),
            override=(data.get("hardware") or {}).get("hardware_profile_override"),
        ):
            if token not in candidates:
                candidates.append(token)
    drift = verify_merged_commands(
        merged,
        config_data,
        hardware=candidates or [run_hardware[0] if run_hardware else "h100"],
    )
    if drift:
        merged["command_drift_warnings"] = drift
        print("COMMAND DRIFT — published rows vs current config:")
        for w in drift:
            print("  -", w)
        if _os.environ.get("DIFFUSION_BENCH_STRICT_COMMANDS") == "1":
            raise RuntimeError(
                f"{len(drift)} command-drift finding(s); re-run the affected "
                "cells or unset DIFFUSION_BENCH_STRICT_COMMANDS"
            )

    # A checkpoint written mid-run looks exactly like a finished one apart from
    # this flag, and merging it silently would publish a partial matrix as if
    # the missing frameworks had been skipped.
    partial_sources = [path.name for path, data in runs if data.get("partial")]
    if partial_sources:
        print(
            f"WARNING: {len(partial_sources)} source result(s) are mid-run "
            f"checkpoints, not finished runs: {partial_sources[:4]}"
            + (" ..." if len(partial_sources) > 4 else "")
            + " -- their cases may be missing frameworks that never ran."
        )
        merged["partial_sources"] = partial_sources

    modes = set()
    for path, data in runs:
        source = {
            "path": path.as_posix(),
            "run_id": data.get("run_id"),
            "timestamp": data.get("timestamp"),
        }
        if not ignore_commit:
            source["commit_sha"] = data.get("commit_sha")
        merged["source_results"].append(source)
        if data.get("hardware"):
            merged["hardware"] = copy.deepcopy(data["hardware"])
        if data.get("sglang_runtime"):
            merged["sglang_runtime"] = copy.deepcopy(data["sglang_runtime"])
        _merge_dict(merged["framework_runtime"], data.get("framework_runtime"))
        _merge_dict(merged["model_revisions"], data.get("model_revisions"))
        _merge_dict(merged["benchmark_env"], data.get("benchmark_env"))
        _merge_dict(merged["benchmark_framework_args"], data.get("benchmark_framework_args"))
        if data.get("torch_compile_disabled") is not None:
            merged["torch_compile_disabled"] = bool(data["torch_compile_disabled"])
        modes.update(data.get("benchmark_modes") or [])
        if data.get("results"):
            modes.add("single_e2e")
        if data.get("throughput_results"):
            modes.add("throughput")

    merged["benchmark_modes"] = sorted(modes)
    merged["devices"] = sorted(
        {str(e.get("device") or "gpu") for e in merged["results"] + merged["throughput_results"]}
    )
    _flag_isolated_request_anomalies(merged)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def _flag_isolated_request_anomalies(merged: dict, threshold: float = 1.8) -> None:
    # A single isolated request that is much slower than the steady-state
    # throughput p50 for the same case/framework is an isolated-request artifact
    # (idle/scheduler stall), not compute -- flag it so the report renders it as
    # an anomaly instead of a trustworthy latency. This catches the case the
    # harness's own repeat-spread check misses: every measured request stalled
    # (internally consistent but uniformly inflated), so there is no fast sample.
    p50_by_key: dict[tuple, float] = {}
    for entry in merged.get("throughput_results") or []:
        if entry.get("error"):
            continue
        metrics = entry.get("metrics") or {}
        p50 = metrics.get("latency_p50_s") or metrics.get("latency_p50")
        if p50:
            p50_by_key[(entry.get("case_id"), entry.get("framework"))] = float(p50)
    for entry in merged.get("results") or []:
        if entry.get("error"):
            continue
        metrics = entry.setdefault("metrics", {})
        if metrics.get("latency_unstable"):
            continue
        latency = entry.get("latency_s")
        p50 = p50_by_key.get((entry.get("case_id"), entry.get("framework")))
        if latency and p50 and float(latency) >= threshold * p50:
            metrics["latency_unstable"] = True
            metrics["latency_anomaly_reason"] = (
                f"single-request latency {float(latency):.1f}s is "
                f"{float(latency) / p50:.1f}x the steady-state throughput p50 "
                f"({p50:.1f}s) -- isolated-request stall, not compute"
            )
    return


def write_artifacts(
    merged: dict,
    dashboard_md: Path,
    issue_md: Path,
) -> None:
    dashboard_md.parent.mkdir(parents=True, exist_ok=True)
    dashboard, _ = generate_dashboard(merged, history=[], charts_dir=None)
    dashboard_md.write_text(dashboard, encoding="utf-8")

    issue_md.parent.mkdir(parents=True, exist_ok=True)
    issue_md.write_text(build_issue_report_comment(merged), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate merged diffusion benchmark report artifacts")
    parser.add_argument("--results", nargs="+", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/comparison_configs.json"), type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--dashboard-md", required=True, type=Path)
    parser.add_argument("--issue-md", required=True, type=Path)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--ignore-commit",
        action="store_true",
        help="drop commit info (top-level commit_sha and per-source commits) so "
        "runs from different commits can be merged without a misleading single commit",
    )
    args = parser.parse_args()

    merged = merge_results(args.results, args.output_json, args.config, args.run_id, args.ignore_commit)
    write_artifacts(merged, args.dashboard_md, args.issue_md)
    print(args.output_json)
    print(args.dashboard_md)
    print(args.issue_md)


if __name__ == "__main__":
    main()
