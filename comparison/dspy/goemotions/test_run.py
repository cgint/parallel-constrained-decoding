"""Offline tests for comparison.dspy.goemotions.run — exercises the real Predict + JSONAdapter path."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dspy
from dspy.utils import DummyLM

from comparison.dspy.goemotions.run import run, _validate_fields, _signature_fields
from comparison.dspy.goemotions.signature import GoEmotionsLabels

_LABELS = _signature_fields()  # 28 canonical emotion labels, in order


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_false() -> dict[str, bool]:
    return {label: False for label in _LABELS}


def _make_test_tsv(n: int = 10) -> bytes:
    """Build a minimal test.tsv. Row i has a single label at index (i % 28) set,
    so the first 28 rows cover every field exactly once (used by select_cases)."""
    lines = []
    for i in range(n):
        label_ids = str(i % 28)  # single label at position (i % 28)
        lines.append(f"sample text {i}\t{label_ids}\trow-{i}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _make_emotions_txt(labels: list[str] | None = None) -> bytes:
    return ("\n".join(labels or _LABELS) + "\n").encode("utf-8")


def _fake_fetch(destination: Path):
    """Return (test, label_bytes, source_info) in the real format."""
    destination.mkdir(parents=True, exist_ok=True)
    source_info = {
        "sources": [
            {"name": "test.tsv", "url": "http://fake", "final_url": "http://fake",
             "sha256": "a" * 64, "response_headers": {}},
            {"name": "emotions.txt", "url": "http://fake", "final_url": "http://fake",
             "sha256": "b" * 64, "response_headers": {}},
        ]
    }
    return _make_test_tsv(10), _make_emotions_txt(), source_info


class _FakeLMFactory:
    """Creates a DummyLM or subclass for a given answer sequence or error."""

    @staticmethod
    def valid(answers: list[dict], n: int) -> DummyLM:
        """answers: list of dicts, one per call."""
        return DummyLM(answers, adapter=dspy.JSONAdapter())

    @staticmethod
    def non_bool(n: int = 3) -> DummyLM:
        """Return a dict for one Boolean field. dspy 3.2.1 rejects it with a
        pydantic_core.ValidationError (a ValueError subclass), which the
        installed-version lookup maps to error / dspy_provider_error, exactly
        like the old adapter (see test_parity.py)."""
        return DummyLM([{_LABELS[0]: {}, **{l: False for l in _LABELS[1:]}}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def garbage(n: int = 3) -> DummyLM:
        """Return text that is not valid JSON. Under dspy 3.2.1 the
        AdapterParseError lookup (getattr on the dspy module, empty-tuple
        default) finds nothing, so both the old and the new path map it to
        error / dspy_provider_error (see test_parity.py)."""
        class _Garbage(DummyLM):
            def _format_answer_fields(self, field_names_and_values):
                return "this is not valid json at all"
        return _Garbage([_all_false()] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def connection_error(n: int = 3) -> DummyLM:
        class _Fail(DummyLM):
            def __call__(self, *args, **kwargs):
                raise ConnectionError("connection refused")
        return _Fail([_all_false()] * n, adapter=dspy.JSONAdapter())


def _patch_lm_and_fetch(lm_instance):
    """Return (patch_lm, patch_fetch, lm_calls) that patch dspy.LM and fetch_sources."""
    lm_calls = []

    def fake_lm(model, **kwargs):
        lm_calls.append((model, kwargs))
        return lm_instance

    return patch("comparison.dspy.goemotions.run.dspy.LM", side_effect=fake_lm), \
           patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=_fake_fetch), \
           lm_calls


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSignatureFields(unittest.TestCase):
    def test_28_unique_fields(self):
        fields = _signature_fields()
        self.assertEqual(len(fields), 28)
        self.assertEqual(len(set(fields)), 28)

    def test_prompt_metadata_matches_old_code(self):
        """The signature's instruction and field descriptions must be the
        historical prompt from comparison/multi_field/adapters.py +
        comparison/multi_field/dataset.py (normalize)."""
        self.assertEqual(GoEmotionsLabels.__doc__, "Return every field as a native JSON value matching its declared type.")
        for label in _LABELS:
            extra = GoEmotionsLabels.output_fields[label].json_schema_extra or {}
            self.assertEqual(extra.get("desc"), f"Whether the text expresses {label}.")

    def test_input_description(self):
        extra = GoEmotionsLabels.input_fields["context"].json_schema_extra or {}
        self.assertEqual(extra.get("desc"), "Text to classify.")

    def test_validate_fields_raises_on_extra_field(self):
        schema = {label: {"type": "boolean", "description": "x"} for label in _LABELS}
        schema["extra_label"] = {"type": "boolean", "description": "x"}
        with self.assertRaises(ValueError):
            _validate_fields(schema)

    def test_validate_fields_raises_on_missing_field(self):
        schema = {label: {"type": "boolean", "description": "x"} for label in _LABELS[:-1]}
        with self.assertRaises(ValueError):
            _validate_fields(schema)

    def test_reordered_fields_raise_before_dspy_lm(self):
        """Same 28 fields in a different order: run() must raise our ValueError
        (naming that it is an ORDER mismatch, not a name mismatch) before any
        dspy.LM is constructed."""
        fields = list(_LABELS)
        reordered = list(fields)
        # Swap two adjacent fields to keep the same set but a different order.
        reordered[0], reordered[1] = reordered[1], reordered[0]
        self.assertEqual(set(reordered), set(fields), "must be the same 28 names")
        self.assertNotEqual(reordered, fields, "must be in a different order")

        # _validate_fields must raise, and the error must say it is order-only.
        schema = {label: {"type": "boolean", "description": "x"} for label in reordered}
        with self.assertRaises(ValueError) as ctx:
            _validate_fields(schema)
        msg = str(ctx.exception)
        self.assertIn("different order", msg)
        self.assertNotIn("In signature but not dataset", msg)

        # And run() must raise the SAME ValueError before dspy.LM is constructed:
        # a spy on dspy.LM must observe zero constructions.
        import comparison.dspy.goemotions.run as runmod
        constructions = []

        def spy_lm(model, **kwargs):
            constructions.append((model, dict(kwargs)))
            raise AssertionError("dspy.LM must not be constructed when fields are reordered")

        def reordered_fetch(destination: Path):
            destination.mkdir(parents=True, exist_ok=True)
            source_info = {
                "sources": [
                    {"name": "test.tsv", "url": "http://fake", "final_url": "http://fake",
                     "sha256": "a" * 64, "response_headers": {}},
                    {"name": "emotions.txt", "url": "http://fake", "final_url": "http://fake",
                     "sha256": "b" * 64, "response_headers": {}},
                ]
            }
            return _make_test_tsv(10), _make_emotions_txt(reordered), source_info

        with patch.object(runmod.dspy, "LM", spy_lm), \
                patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=reordered_fetch):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as run_ctx:
                    runmod.run(model="openai/gpt-4o", limit=1, out=Path(tmp))
        self.assertEqual(constructions, [], "dspy.LM must not be constructed")
        self.assertIn("different order", str(run_ctx.exception))
        self.assertIsInstance(run_ctx.exception, ValueError)


class TestRealPredictPath(unittest.TestCase):
    """Tests go through the real dspy.Predict + dspy.JSONAdapter with a fake LM."""

    def _run(self, lm, limit: int = 3, lm_kwargs: dict | None = None, **run_kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, lm_calls = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                result = run(model="test/model", limit=limit, out=Path(tmp), lm_kwargs=lm_kwargs, **run_kwargs)
            return result, Path(tmp), lm_calls

    def test_all_correct_record(self):
        """Each record's gold label predicted True, all others False -> ok, exact_valid,
        micro-F1 1.0, all_field_exact 1.0."""
        # select_cases picks the first unseen-positive-per-field, so for limit=3 with
        # 10 rows each carrying a single distinct label at index i%28, the first 3
        # selected cases are rows 0, 1, 2 (fields 0, 1, 2 each have their first
        # positive at row 0, 1, 2 respectively).
        answers = [{l: (l == _LABELS[outer]) for l in _LABELS} for outer in range(3)]
        lm = _FakeLMFactory.valid(answers, n=3)
        result, out, _ = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["ok"], 3)
        self.assertEqual(result["counts"]["invalid"], 0)
        self.assertEqual(result["counts"]["error"], 0)
        self.assertEqual(result["counts"]["evaluated"], 3)
        self.assertAlmostEqual(result["quality"]["micro_f1"], 1.0)
        self.assertAlmostEqual(result["quality"]["all_field_exact_record_match"], 1.0)
        self.assertAlmostEqual(result["quality"]["strict_schema_adherence"], 1.0)

    def test_partly_wrong_record(self):
        """A record where the model flips one True to False and one False to True ->
        ok but hand-computed micro-F1, not 1.0."""
        # 3 records; record 0 correct, records 1 and 2 each flip one field.
        # record 0: correct
        ans0 = {l: (l == _LABELS[0]) for l in _LABELS}
        # record 1: gold has label[1] True; model says label[0] True, label[1] False
        # -> tp=0, fp=1, fn=1 for this record
        ans1 = {l: (l == _LABELS[0]) for l in _LABELS}
        # record 2: gold has label[2] True; model says all False -> fn=1
        ans2 = {l: False for l in _LABELS}

        # Hand-computed micro-F1:
        # tp: 1 (record 0, label[0])
        # fp: 1 (record 1, label[0])
        # fn: 2 (record 1 label[1], record 2 label[2])
        tp, fp, fn = 1, 1, 2
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        expected_micro_f1 = 2 * precision * recall / (precision + recall)

        lm = _FakeLMFactory.valid([ans0, ans1, ans2], n=3)
        result, out, _ = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["ok"], 3)
        self.assertAlmostEqual(result["quality"]["micro_f1"], expected_micro_f1)
        # Record 0 matches gold exactly; records 1 and 2 do not -> 1/3
        self.assertAlmostEqual(result["quality"]["all_field_exact_record_match"], 1 / 3)
        self.assertAlmostEqual(result["quality"]["strict_schema_adherence"], 1.0)

    def test_non_bool_value_error(self):
        """A field with a dict value: dspy 3.2.1 rejects it with a
        pydantic_core.ValidationError (a ValueError subclass); under the
        installed-version lookup this is error / dspy_provider_error, exactly
        like the old adapter (see test_parity.py)."""
        lm = _FakeLMFactory.non_bool(n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                result = run(model="test/model", limit=3, out=Path(tmp))
            rows = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["status"] == "error" for r in rows))
            self.assertTrue(all(r["error_code"] == "dspy_provider_error" for r in rows))
            self.assertTrue(all(r["prediction"] is None for r in rows))
            self.assertEqual(result["counts"]["error"], 3)
            self.assertEqual(result["counts"]["ok"], 0)
            self.assertEqual(result["counts"]["invalid"], 0)
            self.assertEqual(result["counts"]["evaluated"], 0)

    def test_unparseable_text_error(self):
        """Unparseable model text -> AdapterParseError, but under the installed
        dspy 3.2.1 the classification lookup (getattr(dspy, 'AdapterParseError',
        ())) yields the empty tuple, so both the old and the new path map it to
        error / dspy_provider_error (see test_parity.py)."""
        lm = _FakeLMFactory.garbage(n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                result = run(model="test/model", limit=3, out=Path(tmp))
            rows = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["status"] == "error" for r in rows))
            self.assertTrue(all(r["error_code"] == "dspy_provider_error" for r in rows))
            self.assertTrue(all(r["prediction"] is None for r in rows))
            self.assertEqual(result["counts"]["error"], 3)
            self.assertEqual(result["counts"]["evaluated"], 0)

    def test_connection_error_error(self):
        """LM that raises ConnectionError -> error, error_code dspy_provider_error,
        excluded from evaluated, micro_f1 None."""
        lm = _FakeLMFactory.connection_error(n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                result = run(model="test/model", limit=3, out=Path(tmp))
            rows = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["status"] == "error" for r in rows))
            self.assertTrue(all(r["error_code"] == "dspy_provider_error" for r in rows))
            self.assertEqual(result["counts"]["error"], 3)
            self.assertEqual(result["counts"]["ok"], 0)
            self.assertEqual(result["counts"]["invalid"], 0)
            self.assertEqual(result["counts"]["evaluated"], 0)
            self.assertIsNone(result["quality"]["micro_f1"])

    def test_mixed_statuses(self):
        """1 ok (correct), 1 error (unparseable text), 1 error (transport) ->
        exact counts; quality over evaluated=1."""
        class _MixedLM(DummyLM):
            def __init__(self):
                super().__init__([], adapter=dspy.JSONAdapter())
                self._calls = 0

            def _format_answer_fields(self, field_names_and_values):
                self._calls += 1
                if self._calls == 1:
                    # Correct: first selected case has label[0] True
                    payload = {l: (l == _LABELS[0]) for l in _LABELS}
                    return json.dumps(payload)
                elif self._calls == 2:
                    # Unparseable -> error / dspy_provider_error (dspy 3.2.1)
                    return "not json at all"
                else:
                    raise ConnectionError("timeout")

        lm = _MixedLM()
        result, out, _ = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["ok"], 1)
        self.assertEqual(result["counts"]["invalid"], 0)
        self.assertEqual(result["counts"]["error"], 2)
        self.assertEqual(result["counts"]["attempted"], 3)
        self.assertEqual(result["counts"]["evaluated"], 1)
        # evaluated = 1 (ok only, and correct) -> tp=1, fp=0, fn=0
        self.assertAlmostEqual(result["quality"]["micro_f1"], 1.0)
        self.assertAlmostEqual(result["quality"]["all_field_exact_record_match"], 1.0)
        self.assertAlmostEqual(result["quality"]["strict_schema_adherence"], 1.0)

    def test_zero_evaluated_gives_null_quality(self):
        """All 3 records error -> evaluated=0, micro_f1 reported as None (null in JSON)."""
        lm = _FakeLMFactory.connection_error(n=3)
        result, out, _ = self._run(lm, limit=3)
        # The known trap: `summarize` returns micro_f1=0.0 when evaluated==0.
        # We must report it as None so a reader does not take 0.0 for a measured score.
        self.assertIsNone(result["quality"]["micro_f1"])
        self.assertEqual(result["counts"]["evaluated"], 0)

    def test_model_and_lm_kwargs_reach_dspy_lm(self):
        """Verify model string and lm_kwargs are forwarded to dspy.LM; defaults
        are merged so a caller may override temperature/cache without a
        duplicate-keyword TypeError."""
        answers = [{l: False for l in _LABELS}]
        lm = _FakeLMFactory.valid(answers, n=2)
        result, out, lm_calls = self._run(lm, limit=2, lm_kwargs={"max_tokens": 100, "temperature": 0.5, "cache": True})
        self.assertEqual(len(lm_calls), 1)
        model_arg, kwargs = lm_calls[0]
        self.assertEqual(model_arg, "test/model")
        # Caller overrides win over the defaults.
        self.assertEqual(kwargs["temperature"], 0.5)
        self.assertEqual(kwargs["cache"], True)
        self.assertEqual(kwargs["max_tokens"], 100)
        # The summary records the values actually used, not hardcoded defaults.
        self.assertEqual(result["settings"]["temperature"], 0.5)
        self.assertEqual(result["settings"]["cache"], True)
        self.assertEqual(result["settings"]["lm_kwargs_keys"], sorted(["max_tokens", "temperature", "cache"]))

    def test_lm_kwargs_defaults_recorded_when_no_override(self):
        """Without caller overrides the defaults temperature=0, cache=False are
        used and recorded."""
        answers = [{l: False for l in _LABELS}]
        lm = _FakeLMFactory.valid(answers, n=1)
        result, out, lm_calls = self._run(lm, limit=1)
        self.assertEqual(lm_calls[0][1]["temperature"], 0)
        self.assertEqual(lm_calls[0][1]["cache"], False)
        self.assertEqual(result["settings"]["temperature"], 0)
        self.assertEqual(result["settings"]["cache"], False)
        self.assertEqual(result["settings"]["lm_kwargs_keys"], [])

    def test_limit_rejects_zero_or_negative(self):
        answers = [{l: False for l in _LABELS}]
        lm = _FakeLMFactory.valid(answers, n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                with self.assertRaises(ValueError):
                    run(model="test/model", limit=0, out=Path(tmp))
                with self.assertRaises(ValueError):
                    run(model="test/model", limit=-1, out=Path(tmp))

    def test_repetitions_and_warmup_call_order_and_rows(self):
        """limit 3, repetitions 2, warmup 1 -> 7 model calls and 6 rows, in the
        historical order: 1 discarded warmup call on the first selected case,
        then two full passes over the selected cases in order."""
        answers = [{l: (l == _LABELS[i % 28]) for i, l in enumerate(_LABELS)} for i in range(7)]
        lm = _FakeLMFactory.valid(answers, n=7)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                result = run(model="test/model", limit=3, out=Path(tmp),
                             repetitions=2, warmup=1)
            rows = json.loads((Path(tmp) / "predictions.json").read_text())
            # Re-derive the expected selection (first unseen positive per field).
            from comparison.multi_field.dataset import normalize, select_cases
            cases = normalize(_make_test_tsv(10), _make_emotions_txt())
            selected = select_cases(cases, 3)
            expected = [(case.case_id, rep) for rep in range(2) for case in selected]
        self.assertEqual(len(rows), 6)
        self.assertEqual([(r["case_id"], r["repetition"]) for r in rows], expected)
        self.assertEqual([r["repetition"] for r in rows], [0, 0, 0, 1, 1, 1])
        # Counts cover all kept attempts: 3 cases x 2 repetitions.
        self.assertEqual(result["counts"]["attempted"], 6)
        self.assertEqual(result["counts"]["ok"], 6)
        self.assertEqual(result["selection"]["repetitions"], 2)
        self.assertEqual(result["selection"]["warmup"], 1)

    def test_repetitions_and_warmup_reject_invalid_values(self):
        answers = [{l: False for l in _LABELS}]
        lm = _FakeLMFactory.valid(answers, n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, lm_calls = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                with self.assertRaisesRegex(ValueError, "repetitions must be >= 1"):
                    run(model="test/model", limit=1, out=Path(tmp), repetitions=0)
                with self.assertRaisesRegex(ValueError, "repetitions must be >= 1"):
                    run(model="test/model", limit=1, out=Path(tmp), repetitions=-1)
                with self.assertRaisesRegex(ValueError, "warmup must be >= 0"):
                    run(model="test/model", limit=1, out=Path(tmp), warmup=-1)
            self.assertEqual(lm_calls, [], "no LM may be constructed after a bounds error")

    def test_output_files_and_fields(self):
        """predictions.json has gold; summary.json has quality_denominator and selection."""
        answers = [{l: (l == _LABELS[i % 28]) for i, l in enumerate(_LABELS)} for i in range(3)]
        lm = _FakeLMFactory.valid(answers, n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                run(model="test/model", limit=3, out=Path(tmp))

            pred_rows = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(pred_rows), 3)
            self.assertIn("case_id", pred_rows[0])
            self.assertIn("gold", pred_rows[0])
            self.assertEqual(len(pred_rows[0]["gold"]), 28)
            self.assertIn("status", pred_rows[0])
            self.assertIn("latency_ms", pred_rows[0])
            # Gold labels are present in the prediction rows (for analysis).
            self.assertIn("admiration", pred_rows[0]["gold"])
            self.assertIn("neutral", pred_rows[0]["gold"])

            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["model"], "test/model")
            self.assertIn("quality_denominator", summary)
            self.assertEqual(summary["selection"]["helper"], "select_cases")
            self.assertIn("source_hashes", summary)
            self.assertNotIn("api_key", json.dumps(summary))

    def test_field_mismatch_from_fetched_data(self):
        """If the fetched emotions.txt declares labels different from the signature,
        run() raises ValueError from our check before dspy.LM is constructed."""
        bad_labels = list(_LABELS)
        bad_labels[0] = "NOT_IN_SIGNATURE"
        self.assertNotIn("NOT_IN_SIGNATURE", _LABELS)
        bad_emotions = _make_emotions_txt(bad_labels)

        def _bad_fetch(destination: Path):
            destination.mkdir(parents=True, exist_ok=True)
            source_info = {
                "sources": [
                    {"name": "test.tsv", "url": "http://fake", "final_url": "http://fake",
                     "sha256": "a" * 64, "response_headers": {}},
                    {"name": "emotions.txt", "url": "http://fake", "final_url": "http://fake",
                     "sha256": "b" * 64, "response_headers": {}},
                ]
            }
            # test.tsv row 0 uses label id 0 (now "NOT_IN_SIGNATURE") so normalize passes
            return b"sample text 0\t0\trow-0\n", bad_emotions, source_info

        answers = [{l: False for l in _LABELS}]
        lm = _FakeLMFactory.valid(answers, n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, _, lm_calls = _patch_lm_and_fetch(lm)
            with patch_lm, patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=_bad_fetch):
                with self.assertRaisesRegex(ValueError, "field mismatch"):
                    run(model="test/model", limit=1, out=Path(tmp))
            # dspy.LM was never called (error raised before LM construction)
            self.assertEqual(lm_calls, [])


if __name__ == "__main__":
    unittest.main()
