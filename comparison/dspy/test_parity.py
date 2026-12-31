"""Offline tests for the full old/new comparison tool (comparison.dspy.parity).

No network, no model calls: litellm.completion is patched (the same
interception point as the test_parity.py files), the dataset fetch helpers are
patched with synthetic sources in the real formats, and a synthetic historical
result directory (manifest.json, results.jsonl, summary.json, source/) is
built on disk. Every check in the handoff's item 4 is covered: cohort
verification before any model call (wrong source bytes, wrong case-ID list and
settings mismatch all stop with a ValueError and zero model calls), the
OPENAI_API_KEY refusal, equal answers, listed mismatches, equal errors counted
as equal-but-not-ok, the exact model-call count, the written artifacts, the
historical comparison numbers, and the patched (and failure-tolerated)
/models request.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import dspy
import dspy.clients.lm as dspy_lm
import httpx

from comparison.dspy.parity import compare
from comparison.dspy.banking77.signature import Banking77Label
from comparison.multi_field.dataset import (
    normalize_banking77,
    select_banking77_cases,
)

_LABELS = list(get_args(Banking77Label))
_ENDPOINT = "fake-model@127.0.0.1:9"


def _script(labels: list[str]) -> bytes:
    names = "\n".join(f'                        "{l}",' for l in labels)
    return (
        b"""import datasets
class Banking77(datasets.GeneratorBasedBuilder):
    def _info(self):
        features = datasets.Features({
            "text": datasets.Value("string"),
            "label": datasets.features.ClassLabel(
                names=[
"""
        + names.encode("utf-8")
        + b"""\n                    ],
                ),
        })
        return datasets.DatasetInfo(features=features)
"""
    )


def _test_csv(n: int = 10) -> bytes:
    lines = ["text,category"]
    for i in range(n):
        lines.append(f"sample text {i},{_LABELS[i]}")
    return "\n".join(lines).encode("utf-8")


def _source_info() -> dict:
    return {"sources": [
        {"name": "banking77.py", "url": "http://fake", "final_url": "http://fake", "sha256": "a" * 64},
        {"name": "train.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "b" * 64},
        {"name": "test.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "c" * 64},
    ]}


def _write_sources(dest: Path, csv_bytes: bytes | None = None, script_bytes: bytes | None = None,
                   train_bytes: bytes | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "banking77.py").write_bytes(script_bytes if script_bytes is not None else _script(_LABELS))
    (dest / "train.csv").write_bytes(
        train_bytes if train_bytes is not None else b"train-bytes")
    (dest / "test.csv").write_bytes(csv_bytes if csv_bytes is not None else _test_csv(10))


def _fake_fetch(csv_bytes: bytes | None = None, script_bytes: bytes | None = None,
                train_bytes: bytes | None = None):
    train = train_bytes if train_bytes is not None else b"train-bytes"
    csv = csv_bytes if csv_bytes is not None else _test_csv(10)
    script = script_bytes if script_bytes is not None else _script(_LABELS)

    def fetch(dest: Path):
        # The test writes <out>/new/source itself; the fetch only returns the
        # (identical) bytes, exactly like the real fetch helper does after its
        # download. Nothing is written here.
        return script, train, csv, _source_info()
    return fetch


def _selected_ids(limit: int, csv_bytes: bytes | None = None) -> list[str]:
    cases = normalize_banking77(
        csv_bytes if csv_bytes is not None else _test_csv(10),
        _script(_LABELS),
    )
    return [case.case_id for case in select_banking77_cases(cases, limit, seed=20260919)]


def _write_historical(historical: Path, limit: int, repetitions: int, warmup: int,
                      csv_bytes: bytes | None = None, script_bytes: bytes | None = None,
                      train_bytes: bytes | None = None,
                      case_ids: list[str] | None = None,
                      answers: list[str] | None = None) -> None:
    historical.mkdir(parents=True, exist_ok=True)
    csv = csv_bytes if csv_bytes is not None else _test_csv(10)
    script = script_bytes if script_bytes is not None else _script(_LABELS)
    train = train_bytes if train_bytes is not None else b"train-bytes"
    _write_sources(historical / "source", csv_bytes=csv, script_bytes=script, train_bytes=train)
    ids = case_ids if case_ids is not None else _selected_ids(limit, csv_bytes)
    answers = answers if answers is not None else ['{"intent": "%s"}' % _LABELS[1]]
    manifest = {
        "dataset": {"name": "BANKING77 test"},
        "selected_case_ids": ids,
        "settings": {"limit": limit, "warmup": warmup, "repetitions": repetitions},
    }
    (historical / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = []
    for rep in range(repetitions):
        for case_id in ids:
            rows.append({"case_id": case_id, "repetition": rep, "status": "ok",
                         "error_code": None, "prediction": json.loads(answers[0])})
    (historical / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = {"providers": {"dspy": {"fake-model@127.0.0.1:9": {
        "attempted": len(rows), "evaluated": len(rows),
        "status_counts": {"ok": len(rows)}, "top1_accuracy": 0.5,
    }}}}
    (historical / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _completion_transport(answers: list[str], seen: list[dict]):
    """litellm.completion stand-in: records each request, returns the next
    canned answer cyclically."""
    def fake(**request):
        seen.append(request)
        text = answers[(len(seen) - 1) % len(answers)]
        from litellm import ModelResponse
        from pydantic import BaseModel
        class _Msg(BaseModel):
            content: str
        class _Choice(BaseModel):
            message: _Msg
            finish_reason: str = "stop"
        return ModelResponse(choices=[_Choice(message=_Msg(content=text))])
    return fake


def _fake_models_get(seen: list[dict], fail: bool = False):
    def fake(url, **kwargs):
        seen.append({"url": url})
        if fail:
            raise httpx.ConnectError("simulated connection failure")

        class _Response:
            status_code = 200
            def json(self):
                return {"data": [{"id": "fake-model"}]}
        return _Response()
    return fake


def _run_compare(out: Path, historical: Path, answers: list[str],
                 limit: int = 2, repetitions: int = 2, warmup: int = 1,
                 no_thinking: bool = True, fail_models: bool = False,
                 endpoint: str = _ENDPOINT) -> tuple[dict, list[dict]]:
    seen: list[dict] = []
    models_seen: list[dict] = []
    # Unset any ambient vendor key: the tool sends the placeholder 'unused',
    # and the refusal check must not fire on the environment of the machine
    # that runs the tests. (Only test_openai_api_key_set_refuses sets it.)
    # patch.dict cannot remove keys, so substitute a clean env that keeps
    # PATH (the interpreter needs it) minus the key.
    env_patch = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    with patch.object(os, "environ", env_patch), \
            patch("comparison.dspy.banking77.run.fetch_banking77_sources",
                  side_effect=_fake_fetch()), \
patch("comparison.dspy.parity.fetch_banking77_sources",
  side_effect=_fake_fetch()), \
            patch.object(dspy_lm.litellm, "completion", _completion_transport(answers, seen)), \
            patch("httpx.get", side_effect=_fake_models_get(models_seen, fail=fail_models)):
        result = compare("banking77", endpoint, no_thinking, limit, out, historical,
                         repetitions=repetitions, warmup=warmup)
    return result, seen


class TestCohortVerification(unittest.TestCase):
    def test_wrong_source_bytes_stop_before_any_model_call(self):
        # The retained capture holds tampered test.csv bytes; the (patched) live
        # fetch returns the untampered bytes, so the SHA256 check must fail.
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            # Tamper the retained test.csv by appending one valid extra row;
            # the bytes differ from the live fetch's bytes. _test_csv has no
            # trailing newline, so add one before the extra row.
            tampered = _test_csv(10) + b"\n" + f"tampered,{_LABELS[0]}\n".encode()
            _write_historical(hist, limit=2, repetitions=2, warmup=1, csv_bytes=tampered)
            _write_sources(out / "new" / "source")
            seen: list[dict] = []
            models_seen: list[dict] = []
            env_patch = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
            with patch.object(os, "environ", env_patch), \
                    patch("comparison.dspy.banking77.run.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
patch("comparison.dspy.parity.fetch_banking77_sources",
  side_effect=_fake_fetch()), \
                    patch.object(dspy_lm.litellm, "completion", _completion_transport(['{"intent": "age_limit"}'], seen)), \
                    patch("httpx.get", side_effect=_fake_models_get(models_seen)):
                with self.assertRaisesRegex(ValueError, "cohort source mismatch"):
                    compare("banking77", _ENDPOINT, True, 2, out, hist, repetitions=2, warmup=1)
            self.assertEqual(seen, [], "no model call may happen before the cohort check")

    def test_wrong_case_id_list_stops_before_any_model_call(self):
        # The retained manifest names case IDs that the sources do not produce;
        # source bytes match (both sides write the same bytes), so the check
        # must fail at the ordered case-ID comparison, not at the hash check.
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1,
                              case_ids=["not-a-real-id", "also-not-real"])
            _write_sources(out / "new" / "source")
            seen: list[dict] = []
            models_seen: list[dict] = []
            env_patch = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
            with patch.object(os, "environ", env_patch), \
                    patch("comparison.dspy.banking77.run.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
patch("comparison.dspy.parity.fetch_banking77_sources",
  side_effect=_fake_fetch()), \
                    patch.object(dspy_lm.litellm, "completion", _completion_transport(['{"intent": "age_limit"}'], seen)), \
                    patch("httpx.get", side_effect=_fake_models_get(models_seen)):
                with self.assertRaisesRegex(ValueError, "cohort case-ID mismatch"):
                    compare("banking77", _ENDPOINT, True, 2, out, hist, repetitions=2, warmup=1)
            self.assertEqual(seen, [], "no model call may happen before the cohort check")

    def test_settings_mismatch_stops_before_any_model_call(self):
        # The retained manifest records 3 repetitions; the arm asks for 2.
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=3, warmup=1)
            _write_sources(out / "new" / "source")
            seen: list[dict] = []
            models_seen: list[dict] = []
            env_patch = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
            with patch.object(os, "environ", env_patch), \
                    patch("comparison.dspy.banking77.run.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
patch("comparison.dspy.parity.fetch_banking77_sources",
  side_effect=_fake_fetch()), \
                    patch.object(dspy_lm.litellm, "completion", _completion_transport(['{"intent": "age_limit"}'], seen)), \
                    patch("httpx.get", side_effect=_fake_models_get(models_seen)):
                with self.assertRaisesRegex(ValueError, "settings mismatch"):
                    compare("banking77", _ENDPOINT, True, 2, out, hist, repetitions=2, warmup=1)
            self.assertEqual(seen, [], "no model call may happen before the cohort check")

    def test_openai_api_key_set_refuses_with_zero_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            seen: list[dict] = []
            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-some-vendor-key"}), \
                    patch.object(dspy_lm.litellm, "completion", _completion_transport(['{"intent": "age_limit"}'], seen)):
                with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                    compare("banking77", _ENDPOINT, True, 2, out, hist, repetitions=2, warmup=1)
            self.assertEqual(seen, [], "no model call may happen when a vendor key is present")


class TestFullRun(unittest.TestCase):
    def test_equal_answers_all_rows_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            result, seen = _run_compare(out, hist, answers=['{"intent": "age_limit"}'])
            # limit 2, repetitions 2, warmup 1: 2 * (2 * 2 + 1) = 10 model calls.
            self.assertEqual(len(seen), 2 * (2 * 2 + 1))
            self.assertEqual(result["rows_compared"], 4)
            self.assertEqual(result["rows_equal"], 4)
            self.assertEqual(result["rows_both_ok_equal"], 4)
            self.assertEqual(result["rows_equal_but_not_ok"], 0)
            self.assertEqual(result["mismatches"], [])
            self.assertEqual(result["valid"], True)
            self.assertEqual(result["rows_expected"], 4)
            self.assertEqual(result["new_rows_count"], 4)
            self.assertEqual(result["old_rows_count"], 4)
            self.assertEqual(result["new_only_keys"], [])
            self.assertEqual(result["old_only_keys"], [])
            self.assertIs(result["new_quality_matches_summary"], True)
            # Drift vs retained: the canned answer is _LABELS[1] (index 1), the
            # retained quality has top1_accuracy=0.5; the new side scores the
            # same answer so its top1_accuracy is also 0.5 -> drift 0.
            self.assertEqual(result["historical"]["new_quality_drift"]["top1_accuracy"], 0.0)
            # Retained quality is trimmed (no per_class tables).
            self.assertNotIn("per_class", result["historical"]["retained_quality"])
            self.assertIn("attempted", result["historical"]["retained_quality"])
            self.assertIn("status_counts", result["historical"]["retained_quality"])
            self.assertEqual(result["new"]["status_counts"], {"ok": 4})
            self.assertEqual(result["old"]["status_counts"], {"ok": 4})
            self.assertEqual(result["new"]["attempted"], 4)
            self.assertEqual(result["old"]["attempted"], 4)
            # Artifacts.
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["backend.json", "new", "old_rows.jsonl", "parity.json", "progress.log"])
            old_rows = [json.loads(line) for line in (out / "old_rows.jsonl").read_text().splitlines()]
            self.assertEqual(len(old_rows), 4)
            self.assertEqual([(row["case_id"], row["repetition"]) for row in old_rows],
                             [(cid, rep) for rep in range(2) for cid in result["case_ids"]])
            self.assertIn("cohort verified", (out / "progress.log").read_text())
            self.assertIn("old side end", (out / "progress.log").read_text())
            # Historical comparison: the canned answer equals the retained rows.
            self.assertEqual(result["historical"]["old"]["rows_equal"], 4)
            self.assertEqual(result["historical"]["new"]["rows_equal"], 4)
            self.assertEqual(result["historical"]["retained_status_counts"], {"ok": 4})
            self.assertEqual(result["historical"]["retained_quality"]["top1_accuracy"], 0.5)
            # The placeholder key is never written to any artifact.
            for name in ("parity.json", "old_rows.jsonl", "backend.json"):
                self.assertNotIn("unused", (out / name).read_text())
            # The new side's requests carry the openai/-prefixed name and the base.
            self.assertEqual(seen[0]["model"], "openai/fake-model")
            self.assertEqual(seen[0]["api_base"], "http://127.0.0.1:9/v1")
            # Same case, same repetition: new and old requests are identical.
            new_first = seen[1]  # call 0 is warmup (new side), call 1 is rep 0 case 0
            old_first = seen[2 * 2 + 1 + 1]  # old side: 1 warmup call, then rep 0 case 0
            self.assertEqual(new_first, old_first)

    def test_different_answers_listed_in_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            # The transport cycles answers per side, so the first answer of the
            # new side differs from the first answer of the old side.
            answers = ['{"intent": "age_limit"}', '{"intent": "atm_support"}']
            result, seen = _run_compare(out, hist, answers=answers)
            self.assertEqual(len(seen), 2 * (2 * 2 + 1))
            self.assertEqual(result["rows_compared"], 4)
            self.assertGreater(len(result["mismatches"]), 0)
            self.assertEqual(result["valid"], True)
            self.assertEqual(result["rows_expected"], 4)
            self.assertEqual(result["new_rows_count"], 4)
            self.assertEqual(result["old_rows_count"], 4)
            self.assertEqual(result["new_only_keys"], [])
            self.assertEqual(result["old_only_keys"], [])
            for mismatch in result["mismatches"]:
                self.assertIn("case_id", mismatch)
                self.assertIn("repetition", mismatch)
                self.assertIn("old", mismatch)
                self.assertIn("new", mismatch)
                self.assertNotEqual(mismatch["old"], mismatch["new"])
            # parity.json must carry the mismatches in full.
            written = json.loads((out / "parity.json").read_text())
            self.assertEqual(written["mismatches"], result["mismatches"])

    def test_equal_errors_counted_as_equal_but_not_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            # An out-of-vocabulary answer is an error on BOTH sides (same status,
            # same error code, prediction None) -> equal rows, but not ok.
            result, seen = _run_compare(out, hist, answers=['{"intent": "not_a_real_label"}'])
            self.assertEqual(len(seen), 2 * (2 * 2 + 1))
            self.assertEqual(result["rows_compared"], 4)
            self.assertEqual(result["rows_equal"], 4)
            self.assertEqual(result["rows_both_ok_equal"], 0)
            self.assertEqual(result["rows_equal_but_not_ok"], 4)
            self.assertEqual(result["mismatches"], [])
            self.assertEqual(result["new"]["status_counts"], {"error": 4})
            self.assertEqual(result["old"]["status_counts"], {"error": 4})
            # Errors are excluded from quality: top-1 accuracy is null on both sides.
            self.assertIsNone(result["new"]["quality"]["top1_accuracy"])
            self.assertIsNone(result["old"]["quality"]["top1_accuracy"])
            self.assertIsNone(result["quality_delta_old_minus_new"]["top1_accuracy"])
            self.assertEqual(result["rows_expected"], 4)
            self.assertEqual(result["new_rows_count"], 4)
            self.assertEqual(result["old_rows_count"], 4)
            self.assertIs(result["new_quality_matches_summary"], True)
            # Drift is None when either side's quality is None.
            self.assertIsNone(result["historical"]["new_quality_drift"]["top1_accuracy"])

    def test_backend_models_failure_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            result, _ = _run_compare(out, hist, answers=['{"intent": "age_limit"}'], fail_models=True)
            self.assertEqual(result["valid"], True)
            backend = json.loads((out / "backend.json").read_text())
            self.assertIs(backend["ok"], False)
            self.assertIn("error", backend)
            self.assertIn("note", backend)

    def test_backend_models_success_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            _result, _ = _run_compare(out, hist, answers=['{"intent": "age_limit"}'])
            backend = json.loads((out / "backend.json").read_text())
            self.assertIs(backend["ok"], True)
            self.assertEqual(backend["body"], {"data": [{"id": "fake-model"}]})

    def test_unpaired_rows_make_valid_false(self):
        """If the old side has fewer rows than expected, valid must be False.
        Simulated by patching _old_side to return one fewer row."""
        import comparison.dspy.parity as parity_mod
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            seen: list[dict] = []
            models_seen: list[dict] = []
            env_patch = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
            original_old_side = parity_mod._old_side

            def drop_last_row(dataset, endpoint_model, no_thinking, limit, repetitions, warmup, out_path, cases, progress):
                rows = original_old_side(dataset, endpoint_model, no_thinking, limit, repetitions, warmup, out_path, cases, progress)
                return rows[:-1]  # drop the last row

            with patch.object(os, "environ", env_patch), \
                    patch("comparison.dspy.banking77.run.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
                    patch("comparison.dspy.parity.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
                    patch.object(dspy_lm.litellm, "completion", _completion_transport(['{"intent": "age_limit"}'], seen)), \
                    patch("httpx.get", side_effect=_fake_models_get(models_seen)), \
                    patch.object(parity_mod, "_old_side", side_effect=drop_last_row):
                with self.assertRaises(SystemExit):
                    result = compare("banking77", _ENDPOINT, True, 2, out, hist, repetitions=2, warmup=1)
            parity_json = json.loads((out / "parity.json").read_text())
            self.assertFalse(parity_json["valid"])
            self.assertEqual(parity_json["rows_expected"], 4)
            self.assertEqual(parity_json["old_rows_count"], 3)
            self.assertEqual(parity_json["new_rows_count"], 4)
            self.assertEqual(len(parity_json["new_only_keys"]), 1)
            self.assertEqual(parity_json["old_only_keys"], [])

    def test_quality_cross_check_mismatch_makes_valid_false(self):
        """If the new-side quality recomputed from rows differs from the runner
        summary, valid must be False."""
        import comparison.dspy.parity as parity_mod
        with tempfile.TemporaryDirectory() as tmp:
            out, hist = Path(tmp) / "out", Path(tmp) / "hist"
            _write_historical(hist, limit=2, repetitions=2, warmup=1)
            _write_sources(out / "new" / "source")
            seen: list[dict] = []
            models_seen: list[dict] = []
            env_patch = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
            original_quality = parity_mod._quality_from_rows

            def wrong_quality(cases, rows):
                q = original_quality(cases, rows)
                if "top1_accuracy" in q and q["top1_accuracy"] is not None:
                    q["top1_accuracy"] = q["top1_accuracy"] + 0.1  # corrupt it
                return q

            with patch.object(os, "environ", env_patch), \
                    patch("comparison.dspy.banking77.run.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
                    patch("comparison.dspy.parity.fetch_banking77_sources",
                          side_effect=_fake_fetch()), \
                    patch.object(dspy_lm.litellm, "completion", _completion_transport(['{"intent": "age_limit"}'], seen)), \
                    patch("httpx.get", side_effect=_fake_models_get(models_seen)), \
                    patch.object(parity_mod, "_quality_from_rows", side_effect=wrong_quality):
                with self.assertRaises(SystemExit):
                    compare("banking77", _ENDPOINT, True, 2, out, hist, repetitions=2, warmup=1)
            parity_json = json.loads((out / "parity.json").read_text())
            self.assertFalse(parity_json["valid"])
            self.assertFalse(parity_json["new_quality_matches_summary"])


if __name__ == "__main__":
    unittest.main()
