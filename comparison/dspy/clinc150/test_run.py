"""Offline tests for comparison.dspy.clinc150.run — exercises the real Predict + JSONAdapter path."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import dspy
from dspy.utils import DummyLM

import comparison.dspy.clinc150.run as clinc_run
from comparison.dspy.clinc150.run import run, _validate_labels, _signature_labels

_REAL_PARQUET = (Path(__file__).resolve().parents[3] / "comparison" / "results"
                 / "camp-dspy-off-clinc150" / "source" / "clinc_oos_test_imbalanced.parquet")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clinc_card(labels: list[str]) -> bytes:
    """Build a minimal HF card with a class_label names block over the given labels."""
    lines = "\n".join(f"    '{i}': '{l}'" for i, l in enumerate(labels))
    return (
        "config_name: imbalanced\n"
        "features:\n"
        "  - class_label:\n"
        "    names:\n" + lines + "\n"
    ).encode("utf-8")


def _make_reader_rows(n: int = 10) -> list[tuple[str, str, int]]:
    """Synthetic reader rows in the real (source_id, text, intent_index) format."""
    return [(str(i), f"sample text {i}", i % 151) for i in range(n)]


def _fake_fetch(card: bytes | None = None, reader_rows: list[tuple[str, str, int]] | None = None):
    """Fetch side effect returning (parquet, card, source_info) in the real format."""
    def fake(destination: Path):
        destination.mkdir(parents=True, exist_ok=True)
        source_info = {"sources": [
            {"name": "clinc_oos_test_imbalanced.parquet", "url": "http://fake", "final_url": "http://fake", "sha256": "a" * 64, "response_headers": {}},
            {"name": "clinc_oos_hf_card.md", "url": "http://fake", "final_url": "http://fake", "sha256": "b" * 64, "response_headers": {}},
        ]}
        card_bytes = _make_clinc_card(_signature_labels()) if card is None else card
        return b"fake-parquet-bytes", card_bytes, source_info

    return fake


class _FakeLMFactory:
    """Creates a DummyLM or subclass for a given answer sequence or error."""

    @staticmethod
    def valid(label: str, n: int = 3) -> DummyLM:
        return DummyLM([{"intent": label}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def oov(n: int = 3) -> DummyLM:
        return DummyLM([{"intent": "not_a_real_label"}] * n, adapter=dspy.JSONAdapter())

    @staticmethod
    def non_string(n: int = 3) -> DummyLM:
        """Answer with a non-string intent value (wrong-type output)."""
        class _NonString(DummyLM):
            def _format_answer_fields(self, field_names_and_values):
                return '{"intent": 42}'
        return _NonString([{"intent": 42}] * n, adapter=dspy.JSONAdapter())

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
    def sequence(answers: list[str]) -> DummyLM:
        """Each string is one raw answer body; must be N strings for N calls."""
        class _Seq(DummyLM):
            def __init__(self, answers):
                super().__init__([], adapter=dspy.JSONAdapter())
                self._answers = list(answers)
                self._calls = 0

            def _format_answer_fields(self, field_names_and_values):
                answer = self._answers[self._calls]
                self._calls += 1
                return answer
        return _Seq(answers)


def _patch_lm_and_fetch(lm_instance, card: bytes | None = None,
                        reader_rows: list[tuple[str, str, int]] | None = None):
    """Return (patch_lm, patch_fetch, patch_reader, lm_calls) that patch dspy.LM,
    fetch_clinc150_sources and the pyarrow reader."""
    lm_calls = []
    rows = reader_rows if reader_rows is not None else _make_reader_rows(10)

    def fake_lm(model, **kwargs):
        lm_calls.append((model, dict(kwargs)))
        return lm_instance

    return (patch.object(clinc_run.dspy, "LM", side_effect=fake_lm),
            patch.object(clinc_run, "fetch_clinc150_sources", side_effect=_fake_fetch(card)),
            patch.object(clinc_run, "_pyarrow_reader", side_effect=lambda data: list(rows)),
            lm_calls)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSignatureLabels(unittest.TestCase):
    def test_151_unique_labels(self):
        labels = _signature_labels()
        self.assertEqual(len(labels), 151)
        self.assertEqual(len(set(labels)), 151)

    def test_oos_present(self):
        self.assertIn("oos", _signature_labels())

    def test_validate_labels_raises_on_mismatch(self):
        schema = {"intent": {"type": "enum", "description": "x", "choices": _signature_labels() + ["extra"]}}
        with self.assertRaises(ValueError):
            _validate_labels(schema)

    def test_validate_labels_raises_on_missing(self):
        schema = {"intent": {"type": "enum", "description": "x", "choices": _signature_labels()[:-1]}}
        with self.assertRaises(ValueError):
            _validate_labels(schema)

    def test_reordered_labels_raise_before_dspy_lm(self):
        """Same 151 labels in a different order: run() must raise our ValueError
        (naming that it is an ORDER mismatch, not a name mismatch) before any
        dspy.LM is constructed."""
        labels = list(_signature_labels())
        reordered = list(labels)
        # Swap two adjacent labels to keep the same set but a different order.
        reordered[0], reordered[1] = reordered[1], reordered[0]
        self.assertEqual(set(reordered), set(labels), "must be the same 151 names")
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
        constructions = []

        def spy_lm(model, **kwargs):
            constructions.append((model, dict(kwargs)))
            raise AssertionError("dspy.LM must not be constructed when labels are reordered")

        rows = _make_reader_rows(10)
        with patch.object(clinc_run.dspy, "LM", spy_lm), \
                patch.object(clinc_run, "fetch_clinc150_sources",
                             side_effect=_fake_fetch(_make_clinc_card(reordered))), \
                patch.object(clinc_run, "_pyarrow_reader", side_effect=lambda data: list(rows)):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as run_ctx:
                    run(model="openai/gpt-4o", limit=1, out=Path(tmp))
        self.assertEqual(constructions, [], "dspy.LM must not be constructed")
        self.assertIn("different order", str(run_ctx.exception))
        self.assertIsInstance(run_ctx.exception, ValueError)


def _pyarrow_importable() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


class TestPyarrowReader(unittest.TestCase):
    def test_missing_pyarrow_gives_clear_error(self):
        """With pyarrow un-importable, _pyarrow_reader raises RuntimeError naming pyarrow.

        pyarrow may well be installed in the environment (it is, in the project
        venv), so the absence is simulated: the reader module is imported under
        its own name and a side effect raises ImportError, making the reader's
        `import pyarrow.parquet` fail exactly as it would without pyarrow."""
        import importlib
        real = importlib.import_module("comparison.dspy.clinc150.run")
        import sys as _sys
        import types as _types
        # A fresh module object holding the reader's function, so the import
        # mechanism is not involved in the import-under-test (a fresh copy of
        # the module itself would fail on its relative imports at the top).
        module = _types.ModuleType("__clinc150_run_without_pyarrow__")
        module.__dict__.update({k: v for k, v in real.__dict__.items()
                               if not k.startswith("__") or k in ("__name__", "__file__")})

        def no_pyarrow(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "pyarrow" or name.startswith("pyarrow."):
                raise ImportError("simulated absence of pyarrow")
            return _sys.modules[name]

        with patch("builtins.__import__", side_effect=no_pyarrow, create=True):
            with self.assertRaises(RuntimeError) as ctx:
                module._pyarrow_reader(b"whatever")
        self.assertIn("pyarrow", str(ctx.exception))
        # The reader itself is the real function from the real module.
        self.assertIs(module._pyarrow_reader, real._pyarrow_reader)

    @unittest.skipUnless(
        _pyarrow_importable(),
        "pyarrow is not installed in this environment; the real parquet read cannot be tested")
    def test_reader_on_in_memory_parquet(self):
        """The real reader on real parquet bytes: build a tiny parquet in memory
        with pyarrow and read it back through _pyarrow_reader."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({"text": ["hello one", "hello two", "hello three"],
                          "intent": [3, 0, 150]})
        buffer = pa.BufferOutputStream()
        pq.write_table(table, buffer)
        rows = clinc_run._pyarrow_reader(buffer.getvalue())
        self.assertEqual(rows, [("0", "hello one", 3), ("1", "hello two", 0), ("2", "hello three", 150)])
        for row in rows:
            self.assertIsInstance(row[0], str)
            self.assertIsInstance(row[1], str)
            self.assertIsInstance(row[2], int)

    @unittest.skipUnless(
        _REAL_PARQUET.is_file(),
        "retained CLINC150 parquet capture (comparison/results/camp-dspy-off-clinc150/source) not present; "
        "this stronger-evidence test is skipped on a fresh clone")
    def test_reader_on_retained_real_parquet(self):
        """The real reader on the retained 5500-row CLINC-OOS parquet: row count
        and the observed first row, as verified by the controller."""
        rows = clinc_run._pyarrow_reader(_REAL_PARQUET.read_bytes())
        self.assertEqual(len(rows), 5500)
        self.assertEqual(rows[0], ("0", "how would you say fly in italian", 61))

    def test_reader_rows_with_fake_pyarrow(self):
        """Given a fake pyarrow module, the reader returns (str(row_index), text, int(intent)) rows in order."""
        class _Table:
            def to_pylist(self):
                return [{"text": "hello one", "intent": 3}, {"text": "hello two", "intent": 0}]

        class _PQ:
            @staticmethod
            def read_table(data):
                return _Table()

        fake_modules = {
            "pyarrow": types.ModuleType("pyarrow"),
            "pyarrow.parquet": _PQ,
        }
        fake_modules["pyarrow"].parquet = _PQ
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "pyarrow" or k.startswith("pyarrow.")}
        try:
            sys.modules.update(fake_modules)
            rows = clinc_run._pyarrow_reader(b"fake-bytes")
        finally:
            sys.modules.update(saved)
            for k in fake_modules:
                sys.modules.pop(k, None)
        self.assertEqual(rows, [("0", "hello one", 3), ("1", "hello two", 0)])
        for row in rows:
            self.assertIsInstance(row[0], str)
            self.assertIsInstance(row[1], str)
            self.assertIsInstance(row[2], int)


class TestRealPredictPath(unittest.TestCase):
    """Tests go through the real dspy.Predict + dspy.JSONAdapter with a fake LM."""

    def _run(self, lm, limit: int = 3, lm_kwargs: dict | None = None,
             card: bytes | None = None, reader_rows=None, **run_kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            patch_lm, patch_fetch, patch_reader, lm_calls = _patch_lm_and_fetch(
                lm, card=card, reader_rows=reader_rows)
            with patch_lm, patch_fetch, patch_reader:
                result = run(model="test/model", limit=limit, out=tmp_path, lm_kwargs=lm_kwargs, **run_kwargs)
            # Capture the output files before the temporary directory is removed.
            predictions = json.loads((tmp_path / "predictions.json").read_text())
            summary = json.loads((tmp_path / "summary.json").read_text())
        return result, predictions, summary, lm_calls

    def test_valid_prediction_ok_and_correct(self):
        """Valid label matching one gold → ok for all 3, exact accuracy 1/3.

        Reader rows carry intent indices 1, 2, 3 (golds labels[1], labels[2],
        labels[3]); predicting labels[1] for all 3 is correct only for row 0.
        """
        rows = [("0", "text 0", 1), ("1", "text 1", 2), ("2", "text 2", 3)]
        label = _signature_labels()[1]
        lm = _FakeLMFactory.valid(label, n=3)
        result, preds, summ, lm_calls = self._run(lm, limit=3, reader_rows=rows)
        self.assertEqual(result["counts"]["ok"], 3)
        self.assertEqual(result["counts"]["invalid"], 0)
        self.assertEqual(result["counts"]["error"], 0)
        self.assertEqual(result["counts"]["evaluated"], 3)
        self.assertAlmostEqual(result["quality"]["top1_accuracy"], 1.0 / 3)
        self.assertAlmostEqual(result["quality"]["strict_schema_adherence"], 1.0)

    def test_valid_prediction_wrong_label(self):
        """Valid label that does NOT match any gold → ok but 0 correct."""
        rows = [("0", "text 0", 0), ("1", "text 1", 1), ("2", "text 2", 2)]
        lm = _FakeLMFactory.valid(_signature_labels()[150], n=3)  # "oos"
        result, preds, summ, _ = self._run(lm, limit=3, reader_rows=rows)
        self.assertEqual(result["counts"]["ok"], 3)
        self.assertAlmostEqual(result["quality"]["top1_accuracy"], 0.0)

    def test_oov_label_error(self):
        """Out-of-vocabulary label → ValueError → error (excluded from the
        accuracy denominator; known accepted consequence, matches the old
        adapter exactly)."""
        rows = [("0", "text 0", 0), ("1", "text 1", 1), ("2", "text 2", 2)]
        lm = _FakeLMFactory.oov(n=3)
        result, preds, summ, _ = self._run(lm, limit=3, reader_rows=rows)
        self.assertEqual(result["counts"]["error"], 3)
        self.assertEqual(result["counts"]["ok"], 0)
        self.assertEqual(result["counts"]["evaluated"], 0)
        self.assertIsNone(result["quality"]["top1_accuracy"])

    def test_non_string_value_error(self):
        """Non-string intent value → wrong-type ValueError → error (the old
        adapter maps it the same way; see test_parity.py)."""
        rows = [("0", "text 0", 0), ("1", "text 1", 1), ("2", "text 2", 2)]
        lm = _FakeLMFactory.non_string(n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, patch_reader, _ = _patch_lm_and_fetch(lm, reader_rows=rows)
            with patch_lm, patch_fetch, patch_reader:
                result = run(model="test/model", limit=3, out=Path(tmp))
            rows_out = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(rows_out), 3)
            self.assertTrue(all(r["status"] == "error" for r in rows_out))
            self.assertTrue(all(r["error_code"] == "dspy_provider_error" for r in rows_out))
            self.assertEqual(result["counts"]["error"], 3)
            self.assertEqual(result["counts"]["evaluated"], 0)

    def test_unparseable_text_error(self):
        """Unparseable model text → AdapterParseError, but under the installed
        dspy 3.2.1 the classification lookup (getattr(dspy, 'AdapterParseError',
        ())) yields the empty tuple, so both the old and the new path map it to
        error / dspy_provider_error (see test_parity.py)."""
        rows = [("0", "text 0", 0), ("1", "text 1", 1), ("2", "text 2", 2)]
        lm = _FakeLMFactory.garbage(n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, patch_reader, _ = _patch_lm_and_fetch(lm, reader_rows=rows)
            with patch_lm, patch_fetch, patch_reader:
                result = run(model="test/model", limit=3, out=Path(tmp))
            rows_out = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(rows_out), 3)
            self.assertTrue(all(r["status"] == "error" for r in rows_out))
            self.assertTrue(all(r["error_code"] == "dspy_provider_error" for r in rows_out))
            self.assertTrue(all(r["prediction"] is None for r in rows_out))
            self.assertEqual(result["counts"]["error"], 3)
            self.assertEqual(result["counts"]["evaluated"], 0)
            self.assertIsNone(result["quality"]["top1_accuracy"])

    def test_connection_error_error(self):
        """LM that raises ConnectionError → error, error_code dspy_provider_error,
        excluded from evaluated."""
        rows = [("0", "text 0", 0), ("1", "text 1", 1), ("2", "text 2", 2)]
        lm = _FakeLMFactory.connection_error(n=3)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, patch_reader, _ = _patch_lm_and_fetch(lm, reader_rows=rows)
            with patch_lm, patch_fetch, patch_reader:
                result = run(model="test/model", limit=3, out=Path(tmp))
            rows_out = json.loads((Path(tmp) / "predictions.json").read_text())
            self.assertEqual(len(rows_out), 3)
            self.assertTrue(all(r["status"] == "error" for r in rows_out))
            self.assertTrue(all(r["error_code"] == "dspy_provider_error" for r in rows_out))
            self.assertEqual(result["counts"]["error"], 3)
            self.assertEqual(result["counts"]["ok"], 0)
            self.assertEqual(result["counts"]["invalid"], 0)
            self.assertEqual(result["counts"]["evaluated"], 0)
            self.assertIsNone(result["quality"]["top1_accuracy"])

    def test_mixed_statuses(self):
        """Mixed: 1 ok (correct), 1 error (out-of-vocabulary), 1 error (transport)
        → exact counts; errors are excluded from the evaluated denominator."""
        rows = [("0", "text 0", 1), ("1", "text 1", 2), ("2", "text 2", 3)]
        # Reproduce the selection to find which case is predicted first and match its gold.
        from comparison.multi_field.dataset import normalize_clinc150, select_banking77_cases
        card = _make_clinc_card(_signature_labels())
        cases = normalize_clinc150(b"fake-parquet-bytes", card, reader=lambda data: list(rows))
        first_selected = select_banking77_cases(cases, 3, seed=20260919)[0]
        correct_label = first_selected.gold["intent"]

        class _Mixed(DummyLM):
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

        lm = _Mixed()
        result, preds, summ, _ = self._run(lm, limit=3, reader_rows=rows)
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
        rows = [("0", "text 0", 1), ("1", "text 1", 2)]
        lm = _FakeLMFactory.valid(_signature_labels()[1], n=2)
        result, preds, summ, lm_calls = self._run(lm, limit=2, reader_rows=rows,
                                          lm_kwargs={"max_tokens": 100, "temperature": 0.5, "cache": True})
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
        rows = [("0", "text 0", 1)]
        lm = _FakeLMFactory.valid(_signature_labels()[1], n=1)
        result, preds, summ, lm_calls = self._run(lm, limit=1, reader_rows=rows)
        self.assertEqual(lm_calls[0][1]["temperature"], 0)
        self.assertEqual(lm_calls[0][1]["cache"], False)
        self.assertEqual(result["settings"]["temperature"], 0)
        self.assertEqual(result["settings"]["cache"], False)
        self.assertEqual(result["settings"]["lm_kwargs_keys"], [])

    def test_limit_rejects_zero_or_negative(self):
        rows = [("0", "text 0", 1)]
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, patch_reader, _ = _patch_lm_and_fetch(lm, reader_rows=rows)
            with patch_lm, patch_fetch, patch_reader:
                with self.assertRaises(ValueError):
                    run(model="test/model", limit=0, out=Path(tmp))
                with self.assertRaises(ValueError):
                    run(model="test/model", limit=-1, out=Path(tmp))

    def test_repetitions_and_warmup_call_order_and_rows(self):
        """limit 3, repetitions 2, warmup 1 -> 7 model calls and 6 rows, in the
        historical order: 1 discarded warmup call on the first selected case,
        then two full passes over the selected cases in order."""
        rows_in = [(str(i), f"text {i}", i % 151) for i in range(10)]
        lm = _FakeLMFactory.valid(_signature_labels()[1], n=7)
        result, preds, summ, lm_calls = self._run(lm, limit=3, reader_rows=rows_in,
                                                  repetitions=2, warmup=1)
        # Re-derive the expected selection (seed 20260919, 3 of 10).
        from comparison.multi_field.dataset import normalize_clinc150, select_banking77_cases
        cases = normalize_clinc150(b"fake-parquet-bytes", _make_clinc_card(_signature_labels()),
                                   reader=lambda data: list(rows_in))
        selected = select_banking77_cases(cases, 3, seed=20260919)
        expected = [(case.case_id, rep) for rep in range(2) for case in selected]
        self.assertEqual(len(preds), 6)
        self.assertEqual([(r["case_id"], r["repetition"]) for r in preds], expected)
        self.assertEqual([r["repetition"] for r in preds], [0, 0, 0, 1, 1, 1])
        # One LM instance serves all 7 predictions (1 warmup + 6 kept); the
        # DummyLM's 7-answer sequence is fully consumed, so the call count is
        # proven by the run completing without exhausting the answers.
        self.assertEqual(len(lm_calls), 1)
        self.assertEqual(lm_calls[0][0], "test/model")
        self.assertEqual(result["counts"]["attempted"], 6)
        self.assertEqual(result["counts"]["ok"], 6)
        self.assertEqual(result["selection"]["repetitions"], 2)
        self.assertEqual(result["selection"]["warmup"], 1)

    def test_repetitions_and_warmup_reject_invalid_values(self):
        rows = [("0", "text 0", 1)]
        lm = _FakeLMFactory.valid(_signature_labels()[0], n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, patch_reader, lm_calls = _patch_lm_and_fetch(lm, reader_rows=rows)
            with patch_lm, patch_fetch, patch_reader:
                with self.assertRaisesRegex(ValueError, "repetitions must be >= 1"):
                    run(model="test/model", limit=1, out=Path(tmp), repetitions=0)
                with self.assertRaisesRegex(ValueError, "repetitions must be >= 1"):
                    run(model="test/model", limit=1, out=Path(tmp), repetitions=-1)
                with self.assertRaisesRegex(ValueError, "warmup must be >= 0"):
                    run(model="test/model", limit=1, out=Path(tmp), warmup=-1)
            self.assertEqual(lm_calls, [], "no LM may be constructed after a bounds error")

    def test_output_files_and_fields(self):
        """predictions.json has clinc150-<row index> case IDs and gold; summary.json has quality_denominator and selection."""
        rows = [("0", "text 0", 1), ("1", "text 1", 2), ("2", "text 2", 3)]
        lm = _FakeLMFactory.valid(_signature_labels()[1], n=3)
        result, preds, summ, _ = self._run(lm, limit=3, reader_rows=rows)
        pred_rows = preds
        self.assertEqual(len(pred_rows), 3)
        case_ids = {r["case_id"] for r in pred_rows}
        self.assertEqual(case_ids, {"clinc150-0", "clinc150-1", "clinc150-2"})
        for r in pred_rows:
            self.assertIn("gold", r)
            self.assertIn("status", r)
            self.assertIn("latency_ms", r)

        summary = summ
        self.assertEqual(summary["model"], "test/model")
        self.assertIn("quality_denominator", summary)
        self.assertEqual(summary["selection"]["helper"], "select_banking77_cases")
        self.assertEqual(summary["selection"]["seed"], 20260919)
        self.assertEqual(summary["selection"]["cases_loaded"], 3)
        self.assertEqual(summary["selection"]["cases_selected"], 3)
        self.assertEqual(len(summary["source_hashes"]), 2)
        self.assertNotIn("api_key", json.dumps(summary))

    def test_label_mismatch_from_fetched_data(self):
        """If the fetched card declares a label the signature lacks, run() raises
        ValueError from our check, before dspy.LM is constructed."""
        labels = _signature_labels()
        altered = ["NOT_IN_SIGNATURE"] + labels[1:]
        self.assertNotIn("NOT_IN_SIGNATURE", labels)
        bad_card = _make_clinc_card(altered)
        rows = [("0", "text 0", 0)]

        lm = _FakeLMFactory.valid(labels[0], n=1)
        with tempfile.TemporaryDirectory() as tmp:
            patch_lm, patch_fetch, patch_reader, lm_calls = _patch_lm_and_fetch(lm, card=bad_card, reader_rows=rows)
            with patch_lm, patch_fetch, patch_reader:
                with self.assertRaisesRegex(ValueError, "label mismatch"):
                    run(model="test/model", limit=1, out=Path(tmp))
            # dspy.LM was never called (error raised before LM construction)
            self.assertEqual(lm_calls, [])


if __name__ == "__main__":
    unittest.main()
