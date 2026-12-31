"""Live paired smoke check: previous DSPy adapter vs the new runner, same cases.

It refuses to start while OPENAI_API_KEY is set. This calls a model twice per case (once through the new runner, once through
the previous adapter). Run it only with approval for that endpoint. It is a
smoke check, not a benchmark: identical requests are proven offline by the
test_parity.py files; identical answers from a live model are not guaranteed.

From the repository root:
    python -m comparison.dspy.parity_smoke --dataset banking77 \
        --endpoint-model NAME@HOST:PORT --no-thinking --limit 5 \
        --out comparison/dspy/results/parity-banking77 \
        --historical comparison/results/power-b77-qwen-off

CLINC150 is not offered here: its real parquet read needs pyarrow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from comparison.multi_field.adapters import DSPyStructuredAdapter, split_model_endpoint
from comparison.multi_field.dataset import normalize, normalize_banking77

from .banking77.run import run as run_banking77
from .goemotions.run import run as run_goemotions


def _banking77_cases(source: Path):
    return normalize_banking77((source / "test.csv").read_bytes(), (source / "banking77.py").read_bytes())


def _goemotions_cases(source: Path):
    return normalize((source / "test.tsv").read_bytes(), (source / "emotions.txt").read_bytes())


DATASETS = {
    "banking77": (run_banking77, _banking77_cases),
    "goemotions": (run_goemotions, _goemotions_cases),
}


def _gold_free(prediction: dict | None, status: str, error_code: str | None) -> dict:
    return {"status": status, "error_code": error_code, "prediction": prediction}


def _historical(directory: Path | None, source: Path, case_ids: list[str]) -> dict:
    """Compare with a retained historical run: source file hashes and, per case, the stored predictions."""
    if directory is None:
        return {"used": False}
    same_source = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        == hashlib.sha256((directory / "source" / f.name).read_bytes()).hexdigest()
        for f in sorted(source.iterdir()) if (directory / "source" / f.name).is_file()
    }
    stored: dict[str, list[dict]] = {case_id: [] for case_id in case_ids}
    for line in (directory / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["case_id"] in stored:
            stored[row["case_id"]].append(_gold_free(row["prediction"], row["status"], row["error_code"]))
    return {"used": True, "directory": str(directory), "source_files_identical": same_source, "rows": stored}


def smoke(dataset: str, endpoint_model: str, no_thinking: bool, limit: int, out: Path,
          historical: Path | None = None) -> dict:
    if os.environ.get("OPENAI_API_KEY"):
        # The previous adapter would forward that vendor key to the endpoint.
        raise ValueError("OPENAI_API_KEY is set in the environment. Unset it and retry; "
                         "old and new code then both send the placeholder 'unused'.")
    run, load_cases = DATASETS[dataset]
    name, base = split_model_endpoint(endpoint_model)
    if base is None:
        raise ValueError("--endpoint-model must have the form NAME@HOST:PORT")

    # Same LM arguments the previous adapter derives from NAME@HOST:PORT.
    model = name if name.startswith("openai/") else f"openai/{name}"
    lm_kwargs = {"api_base": base, "api_key": "unused"}
    if no_thinking:
        lm_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    # New code: the real runner. It fetches the sources and selects the cases.
    new_summary = run(model=model, limit=limit, out=out / "new", lm_kwargs=lm_kwargs)
    new_rows = json.loads((out / "new" / "predictions.json").read_text(encoding="utf-8"))

    # Previous code: the real adapter, on the very same cases from the same source bytes.
    cases = {case.case_id: case for case in load_cases(out / "new" / "source")}
    old_adapter = DSPyStructuredAdapter(endpoint_model, no_thinking=no_thinking)
    rows = []
    for new_row in new_rows:
        old = old_adapter.predict(cases[new_row["case_id"]])
        old_part = _gold_free(old.prediction, old.status, old.error_code)
        new_part = _gold_free(new_row["prediction"], new_row["status"], new_row["error_code"])
        rows.append({"case_id": new_row["case_id"], "equal": old_part == new_part, "old": old_part, "new": new_part})

    case_ids = [row["case_id"] for row in rows]
    result = {
        "dataset": dataset,
        "endpoint_model": endpoint_model,
        "no_thinking": no_thinking,
        "order": "new runner first for all cases, then previous adapter",
        "cases": len(rows),
        "equal": sum(row["equal"] for row in rows),
        "unequal_case_ids": [row["case_id"] for row in rows if not row["equal"]],
        "source_hashes": new_summary["source_hashes"],
        "new_counts": new_summary["counts"],
        "rows": rows,
        "historical": _historical(historical, out / "new" / "source", case_ids),
    }
    (out / "parity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(prog="comparison.dspy.parity_smoke", description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--endpoint-model", required=True, help="NAME@HOST:PORT of an OpenAI-compatible server")
    p.add_argument("--no-thinking", action="store_true", help="send enable_thinking=false, as the previous code does")
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--historical", type=Path, default=None, help="retained result directory to compare with")
    args = p.parse_args()
    result = smoke(args.dataset, args.endpoint_model, args.no_thinking, args.limit, args.out, args.historical)
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "historical")}, indent=2))


if __name__ == "__main__":
    main()
