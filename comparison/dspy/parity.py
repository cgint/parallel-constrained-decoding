"""Full old/new paired comparison: the new readable runner vs the previous DSPy
adapter, at historical benchmark size (e.g. 200 cases x 3 repetitions + 1 warmup).

One invocation = one arm: one dataset, one thinking setting, one local
endpoint. Before any model call the cohort is verified against a retained
historical result directory (source file SHA256 and the ordered case-ID list);
a mismatch stops the run with a ValueError. The new side is the dataset's real
runner; the old side is the real, unmodified DSPyStructuredAdapter on the very
same cases from the very same source bytes, with the same warmup/repetition
protocol as the old runner. New side completely first, then old side, strictly
serial, one request at a time. Artifacts are written under --out (never under
comparison/results/): new/ (the runner's own output), old_rows.jsonl (appended
and flushed per attempt), progress.log, backend.json (GET /models at start,
tolerated to fail), and parity.json.

Refuses to start if OPENAI_API_KEY is set in the environment: the previous code
forwards that vendor key to the LAN endpoint, and with it unset, old and new
both send the placeholder 'unused'. No key is ever printed or written.

From the repository root (after the local model service is running):
    python -m comparison.dspy.parity --dataset banking77 \
        --endpoint-model NAME@HOST:PORT --no-thinking \
        --limit 200 --repetitions 3 --warmup 1 \
        --out comparison/dspy/results/full-banking77-off \
        --historical comparison/results/power-b77-qwen-off
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

from comparison.multi_field.adapters import DSPyStructuredAdapter, split_model_endpoint
from comparison.multi_field.dataset import (
    fetch_banking77_sources,
    fetch_clinc150_sources,
    fetch_sources,
    normalize,
    normalize_banking77,
    normalize_clinc150,
    select_banking77_cases,
    select_cases,
)

from comparison.multi_field.metrics import percentile, summarize

from .banking77.run import run as run_banking77
from .clinc150.run import run as run_clinc150
from .goemotions.run import run as run_goemotions

_BANKING77_SEED = 20260919


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _banking77_select(cases, limit):
    return select_banking77_cases(cases, limit, seed=_BANKING77_SEED)


def _clinc150_select(cases, limit):
    return select_banking77_cases(cases, limit, seed=_BANKING77_SEED)


def _goemotions_select(cases, limit):
    return select_cases(cases, limit)


def _banking77_cases_from_source(source: Path):
    return normalize_banking77((source / "test.csv").read_bytes(), (source / "banking77.py").read_bytes())


def _clinc150_cases_from_source(source: Path):
    # The controller verified the new pyarrow reader returns identical rows to
    # the old reader; both sides get cases through this reader.
    import comparison.dspy.clinc150.run as clinc_run
    data = (source / "clinc_oos_test_imbalanced.parquet").read_bytes()
    # Pass the reader directly; the parquet path arg is ignored by the reader.
    return normalize_clinc150(
        data,
        (source / "clinc_oos_hf_card.md").read_bytes(),
        reader=clinc_run._pyarrow_reader,
    )


def _goemotions_cases_from_source(source: Path):
    return normalize((source / "test.tsv").read_bytes(), (source / "emotions.txt").read_bytes())


DATASETS = {
    "banking77": {
        "run": run_banking77,
        "fetch": lambda dest: fetch_banking77_sources(dest),
        "select": _banking77_select,
        "cases_from_source": _banking77_cases_from_source,
    },
    "clinc150": {
        "run": run_clinc150,
        "fetch": lambda dest: fetch_clinc150_sources(dest),
        "select": _clinc150_select,
        "cases_from_source": _clinc150_cases_from_source,
    },
    "goemotions": {
        "run": run_goemotions,
        "fetch": lambda dest: fetch_sources(dest),
        "select": _goemotions_select,
        "cases_from_source": _goemotions_cases_from_source,
    },
}


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{stamp} {message}\n")


def _verify_cohort(dataset: str, limit: int, repetitions: int, warmup: int,
                   historical: Path, source_dir: Path) -> dict:
    """Verify, BEFORE any model call, that the already-fetched source bytes and
    the selected cohort equal the retained historical run. The sources live in
    <source_dir> (the new runner's own <out>/new/source). Stops with a
    ValueError naming what differs."""
    dataset_cfg = DATASETS[dataset]
    hashes = _source_hashes(source_dir)
    retained_hashes = _source_hashes(historical / "source")
    if hashes != retained_hashes:
        differs = {
            name: {"new": new, "retained": retained_hashes.get(name)}
            for name, new in hashes.items() if retained_hashes.get(name) != new
        }
        missing = sorted(set(retained_hashes) - set(hashes))
        extra = sorted(set(hashes) - set(retained_hashes))
        raise ValueError(
            f"cohort source mismatch vs {historical}: {json.dumps(differs, indent=2)}; "
            f"missing={missing}, extra={extra}"
        )
    cases = dataset_cfg["cases_from_source"](source_dir)
    selected = dataset_cfg["select"](cases, limit)
    case_ids = [case.case_id for case in selected]
    manifest = json.loads((historical / "manifest.json").read_text(encoding="utf-8"))
    retained_ids = list(manifest.get("selected_case_ids", []))
    if case_ids != retained_ids:
        first_diff = next((i for i, (a, b) in enumerate(zip(case_ids, retained_ids)) if a != b), None)
        raise ValueError(
            f"cohort case-ID mismatch vs {historical}: selected "
            f"{len(case_ids)} IDs, retained {len(retained_ids)} IDs"
            + (f"; first difference at index {first_diff}: {case_ids[first_diff]!r} != {retained_ids[first_diff]!r}"
               if first_diff is not None else "")
        )
    settings = manifest.get("settings", {})
    for key, value in (("limit", limit), ("repetitions", repetitions), ("warmup", warmup)):
        if settings.get(key) != value:
            raise ValueError(
                f"settings mismatch vs {historical}: --{key}={value} but the retained "
                f"manifest records settings.{key}={settings.get(key)!r}"
            )
    return {"source_hashes": hashes, "case_ids": case_ids, "manifest": manifest}


def _source_hashes(source_dir: Path) -> dict[str, str]:
    return {f.name: _sha256(f) for f in sorted(source_dir.iterdir()) if f.is_file()}


def _fetch_backend_models(base: str, api_key: str) -> dict:
    """GET <base>/models as stored evidence of the service's model list.
    A metadata request, not inference. Failures are recorded, not fatal."""
    try:
        response = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=10.0)
        return {"ok": True, "status_code": response.status_code, "body": response.json()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _old_side(dataset: str, endpoint_model: str, no_thinking: bool, limit: int,
              repetitions: int, warmup: int, out: Path, cases, progress: Path):
    """The real, unmodified DSPyStructuredAdapter on the same cases, same
    protocol as the old runner: warmup predictions discarded, then every
    repetition, every case in order. One adapter instance for the whole side.
    Each row is appended and flushed to old_rows.jsonl as it happens."""
    adapter = DSPyStructuredAdapter(endpoint_model, no_thinking=no_thinking)
    rows_path = out / "old_rows.jsonl"
    rows = []
    for case in cases[:warmup]:
        adapter.predict(case)
    for rep in range(repetitions):
        for case in cases:
            prediction = adapter.predict(case)
            row = {
                "case_id": case.case_id,
                "repetition": rep,
                "status": prediction.status,
                "error_code": prediction.error_code,
                "prediction": prediction.prediction,
                "latency_ms": round(prediction.latency_ms, 2) if prediction.latency_ms is not None else None,
            }
            rows.append(row)
            with rows_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            if len(rows) % 50 == 0:
                _log(progress, f"old side: {len(rows)} of {limit * repetitions} attempts done")
    return rows


def _quality_from_rows(cases, rows) -> dict:
    """Score rows the way the shared metrics do: ok rows score their
    prediction, invalid rows score as all-false, error rows are excluded.
    The quality keys depend on the schema (enum vs boolean), not on the
    pairs, so pass the schema type explicitly."""
    from comparison.multi_field.models import StructuredPrediction
    by_case = {case.case_id: case for case in cases}
    pairs = []
    for row in rows:
        case = by_case[row["case_id"]]
        if row["status"] == "ok" and row["prediction"] is not None:
            pairs.append((case, StructuredPrediction("dspy", "parity", "ok", row["prediction"],
                                                     exact_valid=True)))
        elif row["status"] == "invalid":
            pairs.append((case, StructuredPrediction.invalid("dspy", "parity", row["error_code"] or "invalid")))
    # Use the first case's schema to pick the right quality keys.
    is_enum = bool(cases) and all(spec["type"] == "enum" for spec in cases[0].schema.values())
    summary = summarize(pairs)
    if is_enum:
        return {
            "top1_accuracy": summary.get("top1_accuracy"),
            "strict_schema_adherence": summary.get("strict_schema_adherence"),
        }
    return {
        "micro_f1": summary.get("micro_f1"),
        "all_field_exact_record_match": summary.get("all_field_exact_record_match"),
        "hamming_loss": summary.get("hamming_loss"),
        "strict_schema_adherence": summary.get("strict_schema_adherence"),
    }


def _latency_percentiles(rows) -> dict:
    latencies = [row["latency_ms"] for row in rows if row.get("latency_ms") is not None]
    return {"p50": percentile(latencies, 50), "p90": percentile(latencies, 90), "n": len(latencies)}


def _status_counts(rows) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def _retained_quality_keys(quality: dict, is_enum: bool) -> dict:
    """Keep only the quality keys we report for old and new, plus attempted/evaluated/status_counts."""
    if is_enum:
        qkeys = ("top1_accuracy", "strict_schema_adherence")
    else:
        qkeys = ("micro_f1", "all_field_exact_record_match", "hamming_loss", "strict_schema_adherence")
    trimmed = {key: quality.get(key) for key in qkeys}
    trimmed["attempted"] = quality.get("attempted")
    trimmed["evaluated"] = quality.get("evaluated")
    trimmed["status_counts"] = dict(quality.get("status_counts", {}))
    return trimmed


def _quality_drift(today: dict, retained: dict) -> dict:
    """Absolute difference of each quality number to the retained value."""
    drift = {}
    for key, value in today.items():
        if key in ("attempted", "evaluated", "status_counts"):
            continue
        if value is None or retained.get(key) is None:
            drift[key] = None
        else:
            drift[key] = abs(value - retained[key])
    return drift


def _historical_rows(historical: Path) -> dict:
    stored: dict[tuple[str, int], dict] = {}
    for line in (historical / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        stored[(row["case_id"], row["repetition"])] = {
            "status": row["status"], "error_code": row["error_code"], "prediction": row["prediction"],
        }
    summary = json.loads((historical / "summary.json").read_text(encoding="utf-8"))
    dspy_block = summary["providers"]["dspy"]
    model_summary = next(iter(dspy_block.values()))
    retained_status_counts = dict(model_summary.get("status_counts", {}))
    return {"rows": stored, "status_counts": retained_status_counts, "quality": model_summary}


def _compare_side_to_retained(rows, retained_rows) -> dict:
    compared = 0
    equal = 0
    for row in rows:
        key = (row["case_id"], row["repetition"])
        if key not in retained_rows:
            continue
        compared += 1
        kept = retained_rows[key]
        if (row["status"], row["error_code"], row["prediction"]) == \
           (kept["status"], kept["error_code"], kept["prediction"]):
            equal += 1
    return {"rows_compared": compared, "rows_equal": equal}


def compare(dataset: str, endpoint_model: str, no_thinking: bool, limit: int, out: Path,
            historical: Path, repetitions: int = 3, warmup: int = 1) -> dict:
    if os.environ.get("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY is set in the environment. Unset it and retry: the previous "
            "code would forward that vendor key to the LAN endpoint, and this comparison "
            "must run with the placeholder 'unused' on both sides."
        )

    name, base = split_model_endpoint(endpoint_model)
    if base is None:
        raise ValueError("--endpoint-model must have the form NAME@HOST:PORT")

    # Same LM arguments the previous adapter derives from NAME@HOST:PORT. The
    # new side's model is the litellm 'openai/'-prefixed form (what the previous
    # adapter sends); the old side keeps NAME@HOST:PORT verbatim.
    model = name if name.startswith("openai/") else f"openai/{name}"
    lm_kwargs = {"api_base": base, "api_key": "unused"}
    if no_thinking:
        lm_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.log"
    _log(progress, f"arm start: dataset={dataset} endpoint_model={endpoint_model} "
                   f"no_thinking={no_thinking} limit={limit} repetitions={repetitions} warmup={warmup}")

    backend = _fetch_backend_models(base, "unused")
    backend["note"] = ("stored evidence of the service's model list (GET /models at start); "
                       "a matching alias does not prove unchanged weights")
    (out / "backend.json").write_text(json.dumps(backend, indent=2), encoding="utf-8")

    dataset_cfg = DATASETS[dataset]
    # Fetch the sources into the new runner's own directory; the runner will
    # fetch them again (idempotent, same bytes) when it runs. This gives the
    # cohort check something to hash before any model call.
    dataset_cfg["fetch"](out / "new" / "source")
    cohort = _verify_cohort(dataset, limit, repetitions, warmup, historical, out / "new" / "source")
    _log(progress, f"cohort verified: {len(cohort['case_ids'])} case IDs match {historical}")

    _log(progress, "new side start")
    new_summary = dataset_cfg["run"](model=model, limit=limit, out=out / "new",
                                     lm_kwargs=lm_kwargs, repetitions=repetitions, warmup=warmup)
    new_rows = json.loads((out / "new" / "predictions.json").read_text(encoding="utf-8"))
    _log(progress, "new side end")

    cases = dataset_cfg["cases_from_source"](out / "new" / "source")
    selected = dataset_cfg["select"](cases, limit)
    _log(progress, "old side start")
    old_rows = _old_side(dataset, endpoint_model, no_thinking, limit, repetitions, warmup,
                         out, selected, progress)
    _log(progress, f"old side end: {len(old_rows)} attempts")

    # Post-run check: the source bytes and the case IDs actually used must still
    # equal the verified cohort, or the result is invalid.
    post_hashes = _source_hashes(out / "new" / "source")
    post_ids = [row["case_id"] for row in new_rows if row["repetition"] == 0]

    # Pair the two sides by (case_id, repetition) and compare.
    rows_expected = limit * repetitions
    new_keys = {(row["case_id"], row["repetition"]) for row in new_rows}
    old_keys = {(row["case_id"], row["repetition"]) for row in old_rows}
    new_only = sorted(new_keys - old_keys)
    old_only = sorted(old_keys - new_keys)
    valid = (post_hashes == cohort["source_hashes"] and post_ids == cohort["case_ids"]
             and len(new_rows) == rows_expected and len(old_rows) == rows_expected
             and not new_only and not old_only)

    old_by_key = {(row["case_id"], row["repetition"]): row for row in old_rows}
    compared = 0
    equal = 0
    both_ok_equal = 0
    equal_but_not_ok = 0
    mismatches = []
    for new_row in new_rows:
        key = (new_row["case_id"], new_row["repetition"])
        old_row = old_by_key.get(key)
        if old_row is None:
            continue
        compared += 1
        new_part = {"status": new_row["status"], "error_code": new_row["error_code"],
                    "prediction": new_row["prediction"]}
        old_part = {"status": old_row["status"], "error_code": old_row["error_code"],
                    "prediction": old_row["prediction"]}
        is_equal = new_part == old_part
        if is_equal:
            equal += 1
            if new_row["status"] == "ok":
                both_ok_equal += 1
            else:
                equal_but_not_ok += 1
        else:
            mismatches.append({"case_id": new_row["case_id"], "repetition": new_row["repetition"],
                               "old": old_part, "new": new_part})

    new_quality = _quality_from_rows(selected, new_rows)
    old_quality = _quality_from_rows(selected, old_rows)
    quality_delta = {key: (old_quality[key] - new_quality[key])
                     if (old_quality.get(key) is not None and new_quality.get(key) is not None)
                     else None for key in new_quality}

    # Cross-check: the new-side quality recomputed from rows must equal the
    # quality in the runner's own summary, or the result is invalid.
    runner_quality = new_summary["quality"]
    new_quality_matches_summary = new_quality == runner_quality
    if not new_quality_matches_summary:
        valid = False

    retained = _historical_rows(historical)
    # Determine enum vs boolean from the first case's schema.
    is_enum = bool(selected) and all(spec["type"] == "enum" for spec in selected[0].schema.values())
    retained_quality = _retained_quality_keys(retained["quality"], is_enum)
    new_drift = _quality_drift(new_quality, retained_quality)
    old_drift = _quality_drift(old_quality, retained_quality)
    historical = {
        "note": ("drift versus the retained run, NOT old/new parity: how many of today's "
                 "rows equal the retained row with the same (case_id, repetition)"),
        "old": _compare_side_to_retained(old_rows, retained["rows"]),
        "new": _compare_side_to_retained(new_rows, retained["rows"]),
        "retained_status_counts": retained["status_counts"],
        "retained_quality": retained_quality,
        "new_quality_drift": new_drift,
        "old_quality_drift": old_drift,
    }

    result = {
        "dataset": dataset,
        "endpoint_model": endpoint_model,
        "thinking": "off" if no_thinking else "on",
        "limit": limit,
        "repetitions": repetitions,
        "warmup": warmup,
        "order": "new side completely first, then old side; strictly serial, one request at a time",
        "temperature": new_summary["settings"]["temperature"],
        "cache": new_summary["settings"]["cache"],
        "new_model": model,
        "old_model": endpoint_model,
        "verified_source_hashes": cohort["source_hashes"],
        "case_ids": cohort["case_ids"],
        "rows_expected": rows_expected,
        "new_rows_count": len(new_rows),
        "old_rows_count": len(old_rows),
        "new_only_keys": new_only,
        "old_only_keys": old_only,
        "rows_compared": compared,
        "rows_equal": equal,
        "rows_both_ok_equal": both_ok_equal,
        "rows_equal_but_not_ok": equal_but_not_ok,
        "mismatches": mismatches,
        "new": {
            "counts": new_summary["counts"],
            "status_counts": _status_counts(new_rows),
            "attempted": new_summary["counts"]["attempted"],
            "evaluated": new_summary["counts"]["evaluated"],
            "quality": new_quality,
            "latency_ms": _latency_percentiles(new_rows),
        },
        "old": {
            "status_counts": _status_counts(old_rows),
            "attempted": len(old_rows),
            "quality": old_quality,
            "latency_ms": _latency_percentiles(old_rows),
        },
        "quality_delta_old_minus_new": quality_delta,
        "historical": historical,
        "valid": valid,
        "new_quality_matches_summary": new_quality_matches_summary,
        "post_run_check": {"source_hashes_match": post_hashes == cohort["source_hashes"],
                           "case_ids_match": post_ids == cohort["case_ids"]},
    }
    (out / "parity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _log(progress, f"parity written: rows_compared={compared} rows_equal={equal} "
                   f"valid={valid}")
    if not valid:
        raise SystemExit(1)
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        prog="comparison.dspy.parity",
        description="Full old/new paired comparison of the readable DSPy code vs the previous adapter (one arm).",
    )
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--endpoint-model", required=True, help="NAME@HOST:PORT of an OpenAI-compatible server")
    p.add_argument("--no-thinking", action="store_true",
                   help="send enable_thinking=false, as the previous code does (absent = thinking on)")
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--historical", type=Path, required=True, help="retained historical result directory")
    args = p.parse_args()
    result = compare(args.dataset, args.endpoint_model, args.no_thinking, args.limit, args.out,
                     args.historical, repetitions=args.repetitions, warmup=args.warmup)
    compact = {key: value for key, value in result.items() if key not in ("mismatches", "case_ids")}
    compact["mismatches"] = f"{len(result['mismatches'])} rows (see parity.json)"
    compact["case_ids"] = f"{len(result['case_ids'])} IDs (see parity.json)"
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
