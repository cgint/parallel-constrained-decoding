"""Offline test of the paired smoke script: no network, fake transport."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import dspy.clients.lm as dspy_lm
from litellm import ModelResponse

from comparison.dspy.banking77.signature import Banking77Label
from comparison.dspy.parity_smoke import smoke

LABELS = list(get_args(Banking77Label))
SCRIPT = ("ClassLabel(names=" + repr(LABELS) + ")").encode()
TEST_CSV = ("text,category\n" + "".join(f"sample text {i},{LABELS[i]}\n" for i in range(10))).encode()


def _fake_fetch(destination: Path):
    """Write synthetic sources in the real format, like the real fetch helper does."""
    destination.mkdir(parents=True, exist_ok=True)
    files = {"banking77.py": SCRIPT, "train.csv": TEST_CSV, "test.csv": TEST_CSV}
    for name, data in files.items():
        (destination / name).write_bytes(data)
    info = {"sources": [{"name": name, "sha256": "0" * 64} for name in files]}
    return SCRIPT, TEST_CSV, TEST_CSV, info


def _transport(answers: list[str], seen: list[dict]):
    """litellm.completion stand-in: records each request, returns the next canned text."""
    def fake(**request):
        seen.append(request)
        text = answers[(len(seen) - 1) % len(answers)]
        return ModelResponse(choices=[{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}])
    return fake


class TestParitySmoke(unittest.TestCase):
    def _smoke(self, answers: list[str], historical: Path | None = None):
        seen: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ), \
                patch("comparison.dspy.banking77.run.fetch_banking77_sources", side_effect=_fake_fetch), \
                patch.object(dspy_lm.litellm, "completion", _transport(answers, seen)):
            os.environ.pop("OPENAI_API_KEY", None)
            result = smoke("banking77", "fake-model@127.0.0.1:9", True, 3, Path(tmp), historical)
            written = json.loads((Path(tmp) / "parity.json").read_text())
        return result, written, seen

    def test_same_answers_are_reported_equal_and_both_paths_call_the_model(self):
        result, written, seen = self._smoke(['{"intent": "age_limit"}'])
        self.assertEqual(result, written)
        self.assertEqual((result["cases"], result["equal"], result["unequal_case_ids"]), (3, 3, []))
        self.assertEqual(len(seen), 6)  # 3 cases through the new runner, then 3 through the previous adapter
        self.assertEqual(seen[0]["model"], "openai/fake-model")
        self.assertEqual(seen[0]["api_base"], "http://127.0.0.1:9/v1")
        self.assertEqual(seen[0]["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        # Same case, new request (index 0) and previous request (index 3) are equal.
        self.assertEqual(seen[0], seen[3])
        self.assertEqual(result["rows"][0]["new"], {"status": "ok", "error_code": None, "prediction": {"intent": "age_limit"}})
        self.assertNotIn("unused", json.dumps(written))  # the placeholder api_key is never written

    def test_different_answers_are_reported_unequal(self):
        # New runner gets three valid answers; the previous adapter then gets one different,
        # one out-of-vocabulary and one identical answer.
        answers = ['{"intent": "age_limit"}'] * 3 + ['{"intent": "atm_support"}', '{"intent": "nope"}', '{"intent": "age_limit"}']
        result, _, _ = self._smoke(answers)
        self.assertEqual(result["equal"], 1)
        self.assertEqual(len(result["unequal_case_ids"]), 2)
        self.assertEqual(result["rows"][0]["old"]["prediction"], {"intent": "atm_support"})
        self.assertEqual(result["rows"][1]["old"], {"status": "error", "error_code": "dspy_provider_error", "prediction": None})

    def test_historical_rows_and_source_hashes_are_compared(self):
        with tempfile.TemporaryDirectory() as hist:
            hist = Path(hist)
            _fake_fetch(hist / "source")
            (hist / "source" / "test.csv").write_bytes(b"different bytes")
            first, _, _ = self._smoke(['{"intent": "age_limit"}'])
            case_id = first["rows"][0]["case_id"]
            row = {"case_id": case_id, "status": "ok", "error_code": None, "prediction": {"intent": "age_limit"}, "gold": {"intent": "x"}}
            (hist / "results.jsonl").write_text(json.dumps(row) + "\n" + json.dumps({**row, "case_id": "other"}) + "\n")
            result, _, _ = self._smoke(['{"intent": "age_limit"}'], historical=hist)
        h = result["historical"]
        self.assertEqual(h["source_files_identical"], {"banking77.py": True, "test.csv": False, "train.csv": True})
        self.assertEqual(h["rows"][case_id], [{"status": "ok", "error_code": None, "prediction": {"intent": "age_limit"}}])
        self.assertEqual(sum(len(v) for v in h["rows"].values()), 1)

    def test_refuses_when_openai_api_key_is_set(self):
        seen: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OPENAI_API_KEY": "dummy-not-a-key"}), \
                patch.object(dspy_lm.litellm, "completion", _transport(["{}"], seen)):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                smoke("banking77", "fake-model@127.0.0.1:9", True, 3, Path(tmp))
        self.assertEqual(seen, [])

    def test_plain_model_name_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop("OPENAI_API_KEY", None)
            with self.assertRaisesRegex(ValueError, "NAME@HOST:PORT"):
                smoke("banking77", "gemini/some-model", True, 3, Path(tmp))


if __name__ == "__main__":
    unittest.main()
