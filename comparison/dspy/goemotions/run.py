"""Run GoEmotions multi-label emotion classification with DSPy.

Usage (from the repo root):
    python -m comparison.dspy.goemotions.run --model gemini/gemini-3.5-flash-lite --limit 10 --out comparison/dspy/results/goemotions
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import dspy

from comparison.multi_field.adapters import valid_object
from comparison.multi_field.dataset import fetch_sources, normalize, select_cases
from comparison.multi_field.metrics import summarize
from comparison.multi_field.models import StructuredCase, StructuredPrediction

from .signature import GoEmotionsLabels

_PROVIDER = "dspy"


def _signature_fields() -> list[str]:
    """Return the 28 Boolean field names declared on the GoEmotionsLabels
    signature, in order."""
    return list(GoEmotionsLabels.output_fields.keys())


def _validate_fields(schema: dict[str, dict[str, Any]]) -> None:
    """Raise ValueError if the dataset's Boolean field names disagree with the
    signature, in names OR in order. Order is part of the prompt (the 28 fields
    are listed in order), so a reordered emotions.txt would silently break
    request parity with the historical code; the order must match exactly.
    """
    fields = list(schema.keys())
    sig = _signature_fields()
    if list(fields) != sig:
        only_names = set(fields) != set(sig)
        if only_names:
            detail = (f"Names differ. In signature but not dataset: "
                      f"{sorted(set(sig) - set(fields))}. In dataset but not "
                      f"signature: {sorted(set(fields) - set(sig))}.")
        else:
            detail = ("Same 28 names but in a different order; the dataset "
                      "order must match the signature order because the order "
                      "is part of the prompt sent to the model.")
        raise ValueError(f"GoEmotions field mismatch. {detail}")


def _classify(case: StructuredCase, model: str, predictor: dspy.Predict) -> StructuredPrediction:
    """Run one prediction and map the outcome to ok / invalid / error.

    Mirrors DSPyStructuredAdapter.predict in comparison/multi_field/adapters.py
    literally: ok (exact_valid=True) when valid_object passes; invalid /
    invalid_provider_object otherwise; AdapterParseError (looked up the same way
    the old code looks it up) → invalid / dspy_adapter_parse_error; any other
    exception → error / dspy_provider_error. Under the installed dspy 3.2.1 the
    lookup yields (), so unparseable text is an error too, exactly like the old
    code. Such answers are excluded from the accuracy denominator; an invalid
    record is scored as all fields false by the metrics.
    """
    started = perf_counter()
    try:
        result = predictor(context=case.context)
        prediction = {key: getattr(result, key, None) for key in case.schema}
        latency = (perf_counter() - started) * 1000
        if not valid_object(prediction, case.schema):
            return StructuredPrediction.invalid(_PROVIDER, model, "invalid_provider_object", latency)
        return StructuredPrediction(_PROVIDER, model, "ok", prediction, latency, exact_valid=True)
    except Exception as exc:
        latency = (perf_counter() - started) * 1000
        parse = getattr(dspy, 'AdapterParseError', ())
        if isinstance(parse, type) and isinstance(exc, parse):
            return StructuredPrediction.invalid(_PROVIDER, model, "dspy_adapter_parse_error", latency)
        # Any other exception, including the pydantic_core.ValidationError (a
        # ValueError subclass) dspy 3.2.1 raises for a non-Boolean parsed value
        # and (under dspy 3.2.1) unparseable text. Known accepted consequence:
        # such answers are `error` and are excluded from the accuracy
        # denominator (quality_denominator counts ok + invalid only). Do not
        # change this; it matches the old adapter exactly.
        return StructuredPrediction.error(_PROVIDER, model, "dspy_provider_error", latency)


def run(
    model: str,
    limit: int,
    out: Path,
    lm_kwargs: dict[str, Any] | None = None,
    repetitions: int = 1,
    warmup: int = 0,
) -> dict[str, Any]:
    """Run GoEmotions classification.

    Args:
        model: The model identifier (required, no default).
        limit: Number of test cases to run. Must be >= 1.
        out: Output directory (created if needed).
        lm_kwargs: Extra kwargs forwarded directly to dspy.LM.
        repetitions: Number of full passes over the selected cases. Must be >= 1.
        warmup: Number of leading cases predicted and discarded before the
            repetitions (same protocol as the historical runner). Must be >= 0.

    Returns:
        A summary dict with counts, quality, source hashes, and model settings.
    """
    if limit <= 0:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if repetitions <= 0:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    test, label_bytes, source_info = fetch_sources(out / "source")
    cases = normalize(test, label_bytes)
    selected = select_cases(cases, limit)

    # 2. Field check: raise if the dataset and signature disagree
    _validate_fields(selected[0].schema)

    # 3. Build LM, Predict, adapter (one each, reused for all records).
    # Defaults temperature=0/cache=False are merged under caller lm_kwargs so a
    # caller can override them without a duplicate-keyword TypeError.
    effective_lm_kwargs = {"temperature": 0, "cache": False, **(lm_kwargs or {})}
    lm = dspy.LM(model, **effective_lm_kwargs)
    predictor = dspy.Predict(GoEmotionsLabels)
    adapter = dspy.JSONAdapter()

    # 4. Run predictions. No dspy.configure_cache here: the historical adapter
    # calls it inside its own predict, but that is its own behaviour and does
    # not change the outgoing request (shown in test_parity.py).
    # Warmup and repetitions follow the historical runner's protocol: predict
    # the first `warmup` selected cases and discard the results; then, for each
    # repetition, predict every selected case in order. Every kept prediction is
    # one row, in call order, recording its repetition.
    pairs: list[tuple[StructuredCase, StructuredPrediction]] = []
    rows: list[dict[str, Any]] = []
    with dspy.context(lm=lm, adapter=adapter):
        for case in selected[:warmup]:
            _classify(case, model, predictor)
        for rep in range(repetitions):
            for case in selected:
                pred = _classify(case, model, predictor)
                pairs.append((case, pred))
                rows.append({
                    "case_id": case.case_id,
                    "repetition": rep,
                    "gold": case.gold,
                    "status": pred.status,
                    "prediction": pred.prediction,
                    "latency_ms": round(pred.latency_ms, 2) if pred.latency_ms is not None else None,
                    "error_code": pred.error_code,
                })

    # 5. Score
    summary = summarize(pairs)

    # 6. Write outputs
    (out / "predictions.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    safe_settings: dict[str, Any] = {
        "model": model,
        # The temperature/cache values actually used (after caller overrides);
        # only these two values are recorded, never other lm_kwargs values
        # (they may hold credentials).
        "temperature": effective_lm_kwargs["temperature"],
        "cache": effective_lm_kwargs["cache"],
        "adapter": "JSONAdapter",
        "lm_kwargs_keys": sorted((lm_kwargs or {}).keys()),
    }

    evaluated = summary["evaluated"]
    result_summary: dict[str, Any] = {
        "model": model,
        "provider": _PROVIDER,
        "settings": safe_settings,
        "selection": {
            "helper": "select_cases",
            "limit": limit,
            "cases_loaded": len(cases),
            "cases_selected": len(selected),
            "repetitions": repetitions,
            "warmup": warmup,
        },
        "source_hashes": {s["name"]: s["sha256"] for s in source_info["sources"]},
        "counts": {
            "attempted": summary["attempted"],
            "ok": summary["status_counts"].get("ok", 0),
            "invalid": summary["status_counts"].get("invalid", 0),
            "error": summary["status_counts"].get("error", 0),
            "evaluated": evaluated,
        },
        "quality_denominator": (
            "ok + invalid (errors excluded); invalid records are scored as all fields false"
        ),
        "quality": {
            "micro_f1": None if evaluated == 0 else summary["micro_f1"],
            "all_field_exact_record_match": summary["all_field_exact_record_match"],
            "strict_schema_adherence": summary["strict_schema_adherence"],
            "hamming_loss": summary["hamming_loss"],
        },
    }
    (out / "summary.json").write_text(json.dumps(result_summary, indent=2), encoding="utf-8")
    return result_summary


def main() -> None:
    p = argparse.ArgumentParser(
        prog="comparison.dspy.goemotions.run",
        description="GoEmotions multi-label emotion classification via DSPy.",
    )
    p.add_argument("--model", required=True, help="Model identifier, e.g. gemini/gemini-3.5-flash-lite")
    p.add_argument("--limit", type=int, required=True, help="Number of test cases to run")
    p.add_argument("--out", required=True, type=Path, help="Output directory")
    p.add_argument("--api-base", default=None, help="Optional API base URL for the model endpoint")
    p.add_argument("--repetitions", type=int, default=1, help="Full passes over the selected cases (default 1)")
    p.add_argument("--warmup", type=int, default=0, help="Leading cases predicted and discarded (default 0)")
    args = p.parse_args()

    lm_kwargs: dict[str, Any] = {}
    if args.api_base:
        lm_kwargs["api_base"] = args.api_base

    result = run(model=args.model, limit=args.limit, out=args.out, lm_kwargs=lm_kwargs or None,
                 repetitions=args.repetitions, warmup=args.warmup)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
