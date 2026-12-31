"""Offline tests for comparison.dspy.banking77.run — exercises the real Predict + JSONAdapter path."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dspy
from dspy.utils import DummyLM

from comparison.dspy.banking77.run import run, _validate_labels, _signature_labels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_banking77_test_csv(n: int = 10) -> bytes:
    """Build a minimal test.csv with valid BANKING77 categories."""
    labels = _signature_labels()
    lines = ["text,category"]
    for i in range(n):
        lines.append(f'sample text {i},{labels[i]}')
    return "\n".join(lines).encode("utf-8")


def _make_banking77_script() -> bytes:
    """Build a minimal banking77.py with the 77 ClassLabel names."""
    labels = _signature_labels()
    names = "\n".join(f"                        \"{l}\"," for l in labels)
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


def _fake_fetch(destination: Path):
    """Return (script, train, test, source_info) in the real format."""
    destination.mkdir(parents=True, exist_ok=True)
    script = _make_banking77_script()
    train = b"text,category\nsample,activate_my_card\n"
    test = _make_banking77_test_csv(10)
    source_info = {"sources": [
        {"name": "banking77.py", "url": "http://fake", "final_url": "http://fake", "sha256": "a" * 64, "response_headers": {}},
        {"name": "train.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "b" * 64, "response_headers": {}},
        {"name": "test.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "c" * 64, "response_headers": {}},
    ]}
    return script, train, test, source_info


class _FakeLMFactory:
    """Creates a DummyLM or subclass for a given answer sequence or error."""

    @staticmethod
    def valid(label: str, n: int = 3) -> DummyLM:
        return DummyLM([{"intent": label}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def oov(n: int = 3) -> DummyLM:
        return DummyLM([{"intent": "not_a_real_label"}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def garbage(n: int = 3) -> DummyLM:
        class _Garbage(DummyLM):
            def _format_answer_fields(self, field_names_and_values):
                return "this is not valid json at all"
        return _Garbage([{"intent": "x"}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def connection_error(n: int = 3) -> DummyLM:
        class _Fail(DummyLM):
            def __call__(self, *args, **kwargs):
                raise ConnectionError("connection refused")
        return _Fail([{"intent": "x"}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def sequence(answers: list[dict]) -> DummyLM:
        """Each dict is one answer; must be a list of N dicts for N calls."""
        return DummyLM(answers, adapter=dspy.JSONAdapter())


def _patch_lm_and_fetch(lm_instance):
    """Return (patch_lm, patch_fetch, lm_calls) that patch dspy.LM and fetch_banking77_sources."""
    lm_calls = []

    def fake_lm(model, **kwargs):
        lm_calls.append((model, kwargs))
        return lm_instance

    return patch("comparison.dspy.banking77.run.dspy.LM", side_effect=fake_lm), \
           patch("comparison.dspy.banking77.run.fetch_banking77_sources", side_effect=_fake_fetch), \
           lm_calls


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSignatureLabels(unittest.TestCase):
    def test_77_unique_labels(self):
        labels = _signature_labels()
        self.assertEqual(len(labels), 77)
        self.assertEqual(len(set(labels)), 77)

    def test_validate_labels_raises_on_mismatch(self):
        schema = {"intent": {"type": "enum", "description": "x", "choices": _signature_labels() + ["extra"]}}
        with self.assertRaises(ValueError):
            _validate_labels(schema)

    def test_validate_labels_raises_on_missing(self):
        schema = {"intent": {"type": "enum", "description": "x", "choices": _signature_labels()[:-1]}}
        with self.assertRaises(ValueError):
            _validate_labels(schema)

    def test_reordered_labels_raise_before_dspy_lm(self):
        """Same 77 labels in a different order: run() must raise our ValueError
        (naming that it is an ORDER mismatch, not a name mismatch) before any
        dspy.LM is constructed."""
        labels = list(_signature_labels())
        reordered = list(labels)
        # Swap two adjacent labels to keep the same set but a different order.
        reordered[0], reordered[1] = reordered[1], reordered[0]
        self.assertEqual(set(reordered), set(labels), "must be the same 77 names")
        self.assertNotEqual(reordered, labels, "must be in a different order")

        # _validate_labels must raise, and the error must say it is order-only.
        schema = {"intent": {"type": "enum", "description": "x", "choices": reordered}}
        with self.assertRaises(ValueError) as ctx:
            _validate_labels(schema)
        msg = str(ctx.exception)
        self.assertIn("different order", msg)
        self.assertNotIn("In signature but not dataset", msg)

        # And run() must raise the SAME ValueError before dspy.LM is constructed:
        # a spy on dspy.LM must observe zero constructions.
        import comparison.dspy.banking77.run as runmod
        constructions = []

        def spy_lm(model, **kwargs):
            constructions.append((model, dict(kwargs)))
            raise AssertionError("dspy.LM must not be constructed when labels are reordered")

        # A fetch that returns the reordered labels in the ClassLabel names.
        def reordered_fetch(destination: Path):
            destination.mkdir(parents=True, exist_ok=True)
            names = "\n".join(f'                        "{l}",' for l in reordered)
            script = (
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
            test = b"text,category\nsample,activate_my_card\n"
            source_info = {"sources": [
                {"name": "banking77.py", "url": "http://fake", "final_url": "http://fake", "sha256": "a" * 64, "response_headers": {}},
                {"name": "train.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "b" * 64, "response_headers": {}},
                {"name": "test.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "c" * 64, "response_headers": {}},
            ]}
            return script, b"", test, source_info

        with patch.object(runmod.dspy, "LM", spy_lm), \
                patch("comparison.dspy.banking77.run.fetch_banking77_sources", side_effect=reordered_fetch):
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

    def test_valid_prediction_ok_and_correct(self):
        """Valid label matching gold → ok, exact_valid=True, counted correct."""
        # select_banking77_cases(cases, 3, seed=20260919) picks cases 1, 5, 2
        # Their gold labels are labels[1], labels[5], labels[2]
        # Predicting labels[1] for all 3 → correct for case 1 only → accuracy 1/3
        label = _signature_labels()[1]  # "age_limit"
        lm = _FakeLMFactory.valid(label, n=3)
        result, out, lm_calls = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["ok"], 3)
        self.assertEqual(result["counts"]["invalid"], 0)
        self.assertEqual(result["counts"]["error"], 0)
        self.assertEqual(result["counts"]["evaluated"], 3)
        self.assertAlmostEqual(result["quality"]["top1_accuracy"], 1.0 / 3)
        self.assertAlmostEqual(result["quality"]["strict_schema_adherence"], 1.0)

    def test_valid_prediction_wrong_label(self):
        """Valid label that does NOT match any gold → ok but 0 correct."""
        # labels[76] = "wrong_exchange_rate_for_cash_withdrawal" is not in the selected golds
        label = _signature_labels()[76]
        lm = _FakeLMFactory.valid(label, n=3)
        result, out, _ = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["ok"], 3)
        self.assertAlmostEqual(result["quality"]["top1_accuracy"], 0.0)

    def test_oov_label_error(self):
        """Out-of-vocabulary label → ValueError → error (excluded from the
        accuracy denominator; known accepted consequence, matches the old
        adapter exactly)."""
        lm = _FakeLMFactory.oov(n=3)
        result, out, _ = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["error"], 3)
        self.assertEqual(result["counts"]["ok"], 0)
        self.assertEqual(result["counts"]["evaluated"], 0)
        self.assertIsNone(result["quality"]["top1_accuracy"])

    def test_unparseable_text_error(self):
        """Unparseable model text → AdapterParseError, but under the installed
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
            self.assertIsNone(result["quality"]["top1_accuracy"])

    def test_connection_error_error(self):
        """LM that raises ConnectionError → error, error_code dspy_provider_error,
        excluded from evaluated."""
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
            self.assertIsNone(result["quality"]["top1_accuracy"])

    def test_mixed_statuses(self):
        """Mixed: 1 ok (correct), 1 error (out-of-vocabulary), 1 error (transport)
        → exact counts; errors are excluded from the evaluated denominator."""
        # Selected golds (seed=20260919, 3 from 10): age_limit, balance_not_updated_after_bank_transfer, apple_pay_or_google_pay
        # Call 1 → age_limit (matches gold of case 1) → ok, correct
        # Call 2 → OOV → ValueError → error (dspy_provider_error)
        # Call 3 → ConnectionError → error (dspy_provider_error)
        correct_label = "age_limit"  # labels[1], gold of first selected case

        class _MixedLM(DummyLM):
            def __init__(self):
                super().__init__([], adapter=dspy.JSONAdapter())
                self._calls = 0

            def _format_answer_fields(self, field_names_and_values):
                self._calls += 1
                if self._calls == 1:
                    return f'{{"intent": "{correct_label}"}}'
                elif self._calls == 2:
                    return '{"intent": "not_a_real"}'
                else:
                    raise ConnectionError("timeout")

        lm = _MixedLM()
        result, out, _ = self._run(lm, limit=3)
        self.assertEqual(result["counts"]["ok"], 1)
        self.assertEqual(result["counts"]["invalid"], 0)
        self.assertEqual(result["counts"]["error"], 2)
        self.assertEqual(result["counts"]["attempted"], 3)
        self.assertEqual(result["counts"]["evaluated"], 1)
        # evaluated = 1 (ok only); 1 correct out of 1 → 1.0
        self.assertAlmostEqual(result["quality"]["top1_accuracy"], 1.0)
        self.assertAlmostEqual(result["quality"]["strict_schema_adherence"], 1.0)

    def test_model_and_lm_kwargs_reach_dspy_lm(self):
        """Verify model string and lm_kwargs are forwarded to dspy.LM; defaults
        are merged so a caller may override temperature/cache without a
        duplicate-keyword TypeError."""
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=2)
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
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=1)
        result, out, lm_calls = self._run(lm, limit=1)
        self.assertEqual(lm_calls[0][1]["temperature"], 0)
        self.assertEqual(lm_calls[0][1]["cache"], False)
        self.assertEqual(result["settings"]["temperature"], 0)
        self.assertEqual(result["settings"]["cache"], False)
        self.assertEqual(result["settings"]["lm_kwargs_keys"], [])

    def test_limit_rejects_zero_or_negative(self):
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=1)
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
        lm = _FakeLMFactory.valid(_signature_labels()[1], n=7)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                result = run(model="test/model", limit=3, out=Path(tmp),
                             repetitions=2, warmup=1)
            rows = json.loads((Path(tmp) / "predictions.json").read_text())
            # Re-derive the expected selection (seed 20260919, 3 of 10).
            from comparison.multi_field.dataset import normalize_banking77, select_banking77_cases, fetch_banking77_sources
            dest = Path(tmp) / "rederive"
            script, _train, test, _ = _fake_fetch(dest)
            cases = normalize_banking77(test, script)
            selected = select_banking77_cases(cases, 3, seed=20260919)
            expected = [(case.case_id, rep) for rep in range(2) for case in selected]
        self.assertEqual(len(rows), 6)
        self.assertEqual([(r["case_id"], r["repetition"]) for r in rows], expected)
        # The 7th model call is the discarded warmup on the first selected case;
        # the kept rows start at the first full repetition pass.
        self.assertEqual(expected[0][0], selected[0].case_id)
        self.assertEqual([r["repetition"] for r in rows], [0, 0, 0, 1, 1, 1])
        # Counts cover all kept attempts: 3 cases x 2 repetitions.
        self.assertEqual(result["counts"]["attempted"], 6)
        self.assertEqual(result["counts"]["ok"], 6)
        self.assertEqual(result["selection"]["repetitions"], 2)
        self.assertEqual(result["selection"]["warmup"], 1)

    def test_repetitions_and_warmup_reject_invalid_values(self):
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=1)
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
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, _ = _patch_lm_and_fetch(lm)
            with patch_lm, patch_fetch:
                run(model="test/model", limit=3, out=Path(tmp))

            pred_rows = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(pred_rows), 3)
            self.assertIn("case_id", pred_rows[0])
            self.assertIn("gold", pred_rows[0])
            self.assertIn("status", pred_rows[0])
            self.assertIn("latency_ms", pred_rows[0])

            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["model"], "test/model")
            self.assertIn("quality_denominator", summary)
            self.assertEqual(summary["selection"]["helper"], "select_banking77_cases")
            self.assertEqual(summary["selection"]["seed"], 20260919)
            self.assertIn("source_hashes", summary)
            self.assertNotIn("api_key", json.dumps(summary))

    def test_label_mismatch_from_fetched_data(self):
        """If the fetched script declares 77 labels different from the signature, run() raises ValueError from our check."""
        # The script declares 77 labels where one differs from the signature.
        # The CSV uses a category from THIS script's labels, so normalize_banking77 passes.
        # Then run()'s _validate_labels catches the mismatch with the signature.
        sig_labels = _signature_labels()
        altered = ["NOT_IN_SIGNATURE"] + sig_labels[1:]
        self.assertNotIn("NOT_IN_SIGNATURE", sig_labels)

        names = "\n".join(f'                        "{l}",' for l in altered)
        bad_script = (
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
        # CSV uses a category from the altered script (so normalize passes)
        bad_test = b"text,category\nsome text,NOT_IN_SIGNATURE\n"

        def _bad_fetch(destination: Path):
            destination.mkdir(parents=True, exist_ok=True)
            train = b"text,category\nsample,NOT_IN_SIGNATURE\n"
            source_info = {"sources": [
                {"name": "banking77.py", "url": "http://fake", "final_url": "http://fake", "sha256": "a" * 64, "response_headers": {}},
                {"name": "train.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "b" * 64, "response_headers": {}},
                {"name": "test.csv", "url": "http://fake", "final_url": "http://fake", "sha256": "c" * 64, "response_headers": {}},
            ]}
            return bad_script, train, bad_test, source_info

        lm = _FakeLMFactory.valid(sig_labels[0], n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, _, lm_calls = _patch_lm_and_fetch(lm)
            with patch_lm, patch("comparison.dspy.banking77.run.fetch_banking77_sources", side_effect=_bad_fetch):
                with self.assertRaisesRegex(ValueError, "label mismatch"):
                    run(model="test/model", limit=1, out=Path(tmp))
            # dspy.LM was never called (error raised before LM construction)
            self.assertEqual(lm_calls, [])


if __name__ == "__main__":
    unittest.main()
