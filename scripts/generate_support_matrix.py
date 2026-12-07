#!/usr/bin/env python3
"""Diffusion Cross-Platform Performance Dashboard.

Our dashboard view as a standalone artifact, leaving generate_dashboard.py's
own dashboard untouched. Differences from that dashboard:

  - one row per case, with consecutive rows sharing a model merged under one
    Model cell (markdown has no rowspan, so repeats leave the cell empty);
  - Task column with short labels (T2I / T2V / I2V / IE / ...);
  - per-case Supported column: did sglang produce a measurement in this run;
  - a coverage section listing the catalog's sglang-supported models this run
    never attempted at all ("supported for other backends -- not checked on
    NPU" when the artifact is an NPU run);
  - no throughput section (the single-request comparison is the point here).

Reads the merged.json that build_report_artifacts already writes plus the
benchmark catalog for the coverage section:

  python scripts/generate_support_matrix.py \
      --merged tmp/report/merged.json \
      --config configs/comparison_configs.json \
      --output-md tmp/report/generate_support_matrix.md
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_bench.generate_dashboard import (  # noqa: E402
    _assess_risk,
    _dispersed_cases,
    _extract_case_results,
    _fmt_latency,
    _fmt_speedup,
)

TASK_ABBREV = {
    "text-to-image": "T2I",
    "image-edit": "IE",
    "image-to-image": "I2I",
    "text-to-video": "T2V",
    "image-to-video": "I2V",
    "text-image-to-video": "TI2V",
    "video-super-resolution": "VSR",
    "text-to-3d": "T2-3D",
}


def _task_abbrev(task) -> str:
    """Short task label (T2I / T2V / I2V / ...); unknown tasks fall through."""
    if not task:
        return "-"
    return TASK_ABBREV.get(task, task)


def _resolution(entry: dict) -> str:
    w = entry.get("width")
    h = entry.get("height")
    if not w or not h:
        return ""
    if w == h:
        return str(w)
    if w > h:
        return f"{h}p"
    return f"{w}x{h}"


def _duration(entry: dict) -> str:
    frames = entry.get("num_frames")
    fps = entry.get("fps")
    if not frames or not fps:
        return ""
    return f"{round(frames / fps)}s"


def _is_reference_case(case: dict) -> bool:
    """True when any framework's request task conditions on a reference image.

    MiniMax-H3 declares its Ref2V+A cell as top-level ``text-to-video`` (the
    same as T2V+A), so task/resolution/duration/gpus all match and the two rows
    collapse to one ``T2V 768p 5s x2``. The request-level task (``ref2va`` /
    ``ref2av``) is the field that tells them apart.
    """
    for fw_cfg in (case.get("framework_request_extra") or {}).values():
        if isinstance(fw_cfg, dict) and str(fw_cfg.get("task") or "").startswith("ref"):
            return True
    return False


def _task_label(entry: dict, ref: bool = False) -> str:
    """Task abbreviation plus the params that tell same-model variants apart.

    e.g. "T2V 480p 5s x2" for a 864x480, 124-frame/24fps, 2-GPU cell, so rows
    under one model stop reading as identical "T2V". ``ref`` swaps the prefix to
    "Ref2V" for reference-image-conditioned video (MiniMax-H3 Ref2V+A), which
    otherwise renders identically to T2V+A.
    """
    if ref:
        parts = ["Ref2V"]
    else:
        parts = [_task_abbrev(entry.get("task"))]
    res = _resolution(entry)
    if res:
        parts.append(res)
    dur = _duration(entry)
    if dur:
        parts.append(dur)
    gpus = entry.get("num_gpus")
    if gpus and gpus > 1:
        parts.append(f"x{gpus}")
    return " ".join(parts)


def _model_parts(model) -> tuple[str, str]:
    """Split a repo id ("Org/Model") into (organization, model name)."""
    if not model:
        return ("", "")
    org, _, name = str(model).partition("/")
    return (org, name) if name else ("", org)


def _md_cell(value) -> str:
    if value is None:
        return "-"
    text = str(value).replace("\n", " ").replace("|", "\\|")
    return text if text else "-"


def _case_catalog(config: dict) -> list[dict]:
    """Every catalog case's model with its sglang classification.

    The built config publishes command bodies only for supported frameworks,
    so an unsupported status lives in report_framework_statuses with its reason.
    """
    catalog = []
    for case in config.get("cases", []):
        fw = case.get("frameworks") or {}
        sg_fw = fw.get("sglang") or {}
        sg_explicit_status = str(sg_fw.get("status") or "")
        if sg_explicit_status:
            # trust the explicit status field in the case JSON
            sg_status = sg_explicit_status
            sg_note = sg_fw.get("note") or sg_fw.get("reason")
        elif "sglang" in fw:
            # no explicit status but framework present → treat as supported
            sg_status = "supported"
            sg_note = None
        else:
            sg_status = str(
                (case.get("report_framework_statuses") or {}).get("sglang")
                or "not_run"
            )
            sg_note = (case.get("report_framework_reasons") or {}).get("sglang")
        catalog.append(
            {
                "id": case.get("id"),
                "model": case.get("model"),
                "task": case.get("task"),
                "width": case.get("width"),
                "height": case.get("height"),
                "num_frames": case.get("num_frames"),
                "fps": case.get("fps"),
                "num_gpus": case.get("num_gpus"),
                "ref": _is_reference_case(case),
                "note": case.get("note"),
                "sglang_status": sg_status,
                "sglang_note": sg_note,
            }
        )
    return catalog


def _is_npu(merged: dict) -> bool:
    devices = set(merged.get("devices") or [])
    devices.add(str((merged.get("hardware") or {}).get("device") or ""))
    return "npu" in devices


def _hw_label(merged: dict) -> str:
    """Platform + hardware for the sglang column header, e.g. "Ascend A3"."""
    hardware = merged.get("hardware") or {}
    device = str(hardware.get("device") or "gpu")
    profile = str(hardware.get("hardware_profile_override") or "").strip()
    platform = "Ascend" if device == "npu" else "GPU"
    return f"{platform} {profile.upper()}" if profile else platform


def build_dashboard(merged: dict, catalog: list[dict], history: list[dict],
                    add_notes: bool = False, add_performance: bool = False,
                    add_coverage: bool = False) -> str:
    # Only render cases the current config still defines. A run's result JSONs
    # can carry cases that have since been deleted from the matrix; keep them out
    # of this dashboard (merged.json itself is left intact so publishing can
    # still revive retired cases via configs/benchmark/retired_cases.json).
    catalog_ids = {str(c["id"]) for c in catalog}
    ref_by_id = {str(c["id"]): bool(c.get("ref")) for c in catalog}
    merged = {
        **merged,
        "results": [
            r for r in merged.get("results", []) if str(r.get("case_id") or "") in catalog_ids
        ],
        "throughput_results": [
            r for r in merged.get("throughput_results", [])
            if str(r.get("case_id") or "") in catalog_ids
        ],
    }

    hw_label = _hw_label(merged)
    lines = [f"# Diffusion {hw_label} Support Matrix", ""]
    ts = str(merged.get("timestamp", ""))[:10]
    sha = merged.get("commit_sha", "unknown")
    if sha:
        sha_s = sha[:7] if sha != "unknown" else "?"
        lines.append(f"*Generated: {ts} | Commit: `{sha_s}`*\n")
    else:
        lines.append(f"*Generated: {ts}*\n")

    current_cases = _extract_case_results(merged)
    dispersed = _dispersed_cases(merged)
    dispersed_notes: list[str] = []

    # Frameworks present in this run, sglang first.
    all_frameworks: list[str] = []
    seen_fw: set[str] = set()
    for r in merged.get("results", []) + merged.get("throughput_results", []):
        fw = r.get("framework")
        if fw and fw not in seen_fw:
            all_frameworks.append(fw)
            seen_fw.add(fw)
    if "sglang" in all_frameworks:
        all_frameworks.remove("sglang")
        all_frameworks.insert(0, "sglang")
    other_frameworks = [fw for fw in all_frameworks if fw != "sglang"]

    # ---- Per-platform support matrix ----
    lines.append(f"## {hw_label} Support Matrix\n")

    risk_map: dict[str, tuple[str, str]] = {}
    for r in merged.get("results", []):
        cid = r["case_id"]
        if cid not in risk_map:
            risk_map[cid] = _assess_risk(cid, current_cases, history, other_frameworks)

    notes = {str(c["id"]): c.get("note") or "" for c in catalog}
    header = "| # | Organization | Model | Task |"
    sep = "|---|--------------|-------|------|"
    if add_performance:
        for fw in all_frameworks:
            if fw == "sglang":
                header += f" sglang {hw_label} (s) |"
            else:
                header += f" {fw} (s) |"
            sep += "---------|"
        for ofw in other_frameworks:
            header += f" vs {ofw} |"
            sep += "---------|"
    header += " Supported |"
    sep += "-----------|"
    if add_notes:
        header += " Note |"
        sep += "------|"
    lines.append(header)
    lines.append(sep)

    # One row per case (deduplicated by case_id), sorted so a model's siblings
    # sit together: organization, then model, then the config's original order.
    # Markdown has no rowspan, so consecutive rows sharing an organization or a
    # model leave those cells empty and read as one merged block.
    rows: list[tuple[tuple[str, str, int], dict]] = []
    seen_cases: set[str] = set()
    for idx, r in enumerate(merged.get("results", [])):
        cid = r["case_id"]
        if cid in seen_cases:
            continue
        seen_cases.add(cid)
        org, model_name = _model_parts(r.get("model"))
        rows.append(((org.lower(), model_name.lower(), idx), r))
    rows.sort(key=lambda item: item[0])

    prev_org = None
    prev_model = None
    model_no = 0
    for _key, r in rows:
        cid = r["case_id"]
        case_fws = current_cases.get(cid, {})
        sg_lat = case_fws.get("sglang")

        org, model_name = _model_parts(r.get("model"))
        is_new_model = org != prev_org or model_name != prev_model
        if is_new_model:
            model_no += 1
        num_cell = str(model_no) if is_new_model else ""
        org_cell = "" if org == prev_org else org
        model_cell = "" if (org == prev_org and model_name == prev_model) else model_name
        prev_org = org
        prev_model = model_name
        supported = "✅" if sg_lat is not None else "❌"
        row = f"| {num_cell} | {org_cell} | {model_cell} | {_task_label(r, ref=ref_by_id.get(str(cid), False))} |"
        if add_performance:
            lats = {fw: case_fws.get(fw) for fw in all_frameworks}
            valid_lats = [v for v in lats.values() if v is not None]
            min_lat = min(valid_lats) if valid_lats else None
            for fw in all_frameworks:
                lat = lats[fw]
                mark = " ~" if (cid, fw) in dispersed else ""
                if lat is not None and min_lat is not None and lat == min_lat:
                    row += f" **{_fmt_latency(lat)}**{mark} |"
                else:
                    row += f" {_fmt_latency(lat)}{mark} |"
            for ofw in other_frameworks:
                row += f" {_fmt_speedup(sg_lat, case_fws.get(ofw))} |"
        note = notes.get(cid, "")
        note_cell = _md_cell(note) if note else ""
        row += f" {supported} |"
        if add_notes:
            row += f" {note_cell} |"
        lines.append(row)
        if add_performance:
            for fw in all_frameworks:
                samples = dispersed.get((cid, fw))
            if samples:
                dispersed_notes.append(
                    f"- `{cid}` / **{fw}**: repeats spread "
                    f"{(max(samples) - min(samples)) / min(samples) * 100:.0f}% "
                    "(" + ", ".join(f"{s:g}s" for s in samples) + ") — "
                    "median published; the distribution is wider than it"
                )

    if dispersed_notes:
        lines.append("\n`~` = the repeats behind this median spread 25% or more:\n")
        lines.extend(dispersed_notes)
        lines.append("")

    # ---- Support alerts (right after the tested-model table) ----
    alert_cases = [
        (cid, emoji, reason)
        for cid, (emoji, reason) in risk_map.items()
        if emoji in ("⚠️", "🔴", "❌")
    ]
    if alert_cases:
        lines.append("\n> [!CAUTION]")
        lines.append("> **Action Required — Support Alerts**")
        lines.append(">")
        lines.append("> The following cases need attention:")
        for _cid, _emoji, reason in alert_cases:
            lines.append(f"> - {reason}")
        lines.append("")

    # ---- Models in catalog but never tested in this run ----
    # Every model the benchmark catalog knows about, minus the models this
    # artifact actually attempted (an errored attempt counts as tested — it
    # shows as ❌ above). These never ran at all.
    untested_notes: list[str] = []
    if catalog:
        # Build two lookup sets: full "org/model" AND just the short model name
        # after "/". Catalog HF IDs drift (e.g. "nvidia/" vs "nv-community/")
        # so comparing the last segment catches same-model splits across orgs.
        tested_full: set[str] = set()
        tested_short: set[str] = set()
        for r in merged.get("results", []):
            m = r.get("model")
            if not m:
                continue
            tested_full.add(m)
            tested_short.add(m.split("/")[-1])
        untested: list[dict] = []
        seen_untested: set[str] = set()
        for c in catalog:
            # Only models the catalog classifies as sglang-supported make it
            # into this table — unsupported/not_tested backends are a separate
            # concern and don't belong in an sglang run's matrix.
            if str(c.get("sglang_status") or "") != "supported":
                continue
            model = c.get("model")
            if not model:
                continue
            short = model.split("/")[-1]
            if (
                model in tested_full
                or short in tested_short
                or model in seen_untested
            ):
                continue
            seen_untested.add(model)
            untested.append(c)
        if untested:
            lines.append("\n## Other Models In Benchmark Catalog\n")
            lines.append("")
            if add_coverage:
                lines.append("| Organization | Model | Task | sglang |")
                lines.append("|--------------|-------|------|--------|")
                npu = _is_npu(merged)
                for c in untested:
                    full = str(c.get("model") or "")
                    parts = full.split("/", 1)
                    org = parts[0] if len(parts) == 2 else ""
                    short = parts[-1]
                    status = str(c.get("sglang_status") or "not_run")
                    note = c.get("sglang_note")
                    if status == "supported":
                        cell = (
                            "supported for other backends — not checked on NPU"
                            if npu
                            else "supported — not run"
                        )
                    else:
                        cell = _md_cell(f"{status}: {note}" if note else status)
                    lines.append(
                        f"| {org} | {short} "
                        f"| {_task_label(c, ref=bool(c.get('ref')))} | {cell} |"
                    )
                    untested_notes.append(
                        f"{full}: sglang {status}, not tested in this run"
                    )
            else:
                lines.append("| Organization | Model |")
                lines.append("|--------------|-------|")
                for c in untested:
                    full = str(c.get("model") or "")
                    parts = full.split("/", 1)
                    org = parts[0] if len(parts) == 2 else ""
                    short = parts[-1]
                    lines.append(f"| {org} | {short} |")
            lines.append("")

    lines.append("\n---")
    lines.append(
        "*Generated by `scripts/generate_support_matrix.py`.*"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diffusion cross-platform support matrix: merged "
        "same-model rows, abbreviated tasks, the sglang column labeled with "
        "the run's platform/hardware, per-case Supported, and the "
        "sglang-supported models this run never tested."
    )
    parser.add_argument("--merged", required=True, type=Path, help="merged.json from build_report_artifacts")
    parser.add_argument("--config", default=Path("configs/comparison_configs.json"), type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--add-notes", action="store_true",
                        help="append the per-case Note column from the benchmark catalog")
    parser.add_argument("--add-performance", action="store_true",
                        help="include framework latency (s) and vs-framework speedup columns")
    parser.add_argument("--add-coverage", action="store_true",
                        help="append the 'SGLang-supported models not tested' section")
    args = parser.parse_args()

    merged = json.loads(args.merged.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    text = build_dashboard(merged, _case_catalog(config), history=[],
                           add_notes=args.add_notes,
                           add_performance=args.add_performance,
                           add_coverage=args.add_coverage)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(text, encoding="utf-8")
    print(args.output_md)


if __name__ == "__main__":
    main()
