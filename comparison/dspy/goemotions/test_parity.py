"""Offline parity tests: the new GoEmotionsLabels path must send the same requests
and produce the same status/error codes as the previous DSPyStructuredAdapter in
comparison/multi_field/adapters.py.

The NEW side is exercised through run() itself: run(model, limit=1, out=tmp,
lm_kwargs=...) is called with only the fetch helper and litellm.completion
patched, so the code in run() that actually constructs the LM (the
defaults-plus-lm_kwargs merge) and the dspy.context is what produces the
captured request. The OLD side is the real, unmodified
DSPyStructuredAdapter.predict fed the very same selected case (same context
text), run with the equivalent LM construction arguments. No network is used.

The tests are self-contained: they use synthetic GoEmotions sources in the real
format (an emotions.txt with the 28 canonical labels and a test.tsv), so they
run on a fresh clone without any local capture. ONE additional test uses the
real local capture under comparison/results/camp-dspy-on-goemotions/source (when
present) for stronger evidence; it is skipped when that directory is absent.

The old adapter builds its signature dynamically from the dataset schema; its
field order IS the schema order. The new signature declares the 28 fields in the
canonical order. The 28-field prompt content is compared for equality,
including order: the system prompt lists the 28 output field descriptions in
order, and (under the installed dspy 3.2.1) for a model that supports response
schemas the structured response_format schema lists the 28 field names in
order.

Interception point: litellm.completion, reached via the real
dspy.LM.forward -> dspy.clients.lm.litellm_completion path (patch.object on
dspy.clients.lm.litellm.completion; no other part of litellm is touched). The
captured kwargs are exactly what a real dspy.LM hands to its transport: model,
messages, and every other request field, including response_format when DSPy
sends one (a pydantic structured-output model for models DSPy believes support
response schemas, or {"type": "json_object"} on the fallback attempt). When the
fake raises, JSONAdapter falls back from structured output to JSON mode, so a
predict on such a model produces two captured attempts; every attempt is
compared.

Status/error-code parity: for the same fake model answer, the new status,
error_code and prediction are read from what run() wrote to predictions.json
and compared with the real old adapter's result for the same case.

Known fact asserted by the tests: the installed dspy (3.2.1) does not export
AdapterParseError at the top level of the dspy module, so BOTH the old
adapter's lookup (getattr(self._dspy, 'AdapterParseError', ())) and the new
path's (identical lookup) yield the empty tuple; consequently an unparseable
model text maps to error / dspy_provider_error under the installed version,
exactly like the old code.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import dspy
import dspy.clients.lm as dspy_lm
from comparison.dspy.goemotions.run import run
from comparison.dspy.goemotions.signature import GoEmotionsLabels
from comparison.multi_field.adapters import DSPyStructuredAdapter, split_model_endpoint
from comparison.multi_field.dataset import normalize, select_cases

# gpt-4o: DSPy sends a structured-output response_format first, then (if that
# attempt raises) falls back to {"type": "json_object"} -- two attempts to compare.
# The plain parity name: response_format is {"type": "json_object"} only.
_GPT4O_MODEL = "openai/gpt-4o"
_PLAIN_MODEL = "openai/parity-model"
_ENDPOINT_MODEL = "parity-model@127.0.0.1:9999"
_SOURCE_DIR = Path(__file__).resolve().parents[3] / "comparison" / "results" / "camp-dspy-on-goemotions" / "source"


def _labels() -> list[str]:
    """The 28 canonical field names, in the canonical emotions.txt order."""
    return list(GoEmotionsLabels.output_fields.keys())


def _all_false() -> dict[str, bool]:
    return {label: False for label in _labels()}


def _make_emotions_txt(labels: list[str]) -> bytes:
    return ("\n".join(labels) + "\n").encode("utf-8")


def _make_test_tsv(n: int = 20) -> bytes:
    """Build a minimal test.tsv. Row i has a single label at index (i % 28) set."""
    lines = []
    for i in range(n):
        label_ids = str(i % 28)
        lines.append(f"sample text {i}\t{label_ids}\trow-{i}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _synthetic_fetch(destination: Path):
    """Self-contained fetch: return synthetic GoEmotions sources in the real
    format (28 labels matching the signature, in order)."""
    destination.mkdir(parents=True, exist_ok=True)
    test = _make_test_tsv(20)
    label_bytes = _make_emotions_txt(_labels())
    source_info = {"sources": [
        {"name": "test.tsv", "url": "local-synthetic", "final_url": "local-synthetic", "sha256": "a" * 64, "response_headers": {}},
        {"name": "emotions.txt", "url": "local-synthetic", "final_url": "local-synthetic", "sha256": "b" * 64, "response_headers": {}},
    ]}
    return test, label_bytes, source_info


def _selected_case() -> Any:
    """The same single case run() selects (limit 1, select_cases) from the
    synthetic sources: the first positive of the first field."""
    cases = normalize(_make_test_tsv(20), _make_emotions_txt(_labels()))
    return select_cases(cases, 1)[0]


def _normalize_request(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Serialise one captured request to a JSON-comparable dict.

    A pydantic response_format is serialised to its JSON schema (which carries
    the 28 output field names in order); everything else compares by value.
    """
    out = dict(kwargs)
    rf = out.get("response_format")
    if rf is not None and hasattr(rf, "model_json_schema"):
        out["response_format"] = rf.model_json_schema()
    return out


def _fake_completion(behavior: str, captured: list[dict[str, Any]]):
    """litellm.completion stand-in.

    behavior "raise" -> capture and raise (no network); behavior
    "text:<content>" -> capture and return a real litellm ModelResponse with
    that content, shaped so the genuine dspy.LM.forward and BaseLM response
    processing consume it unchanged.
    """
    def fake(**kwargs):
        captured.append(kwargs)
        if behavior == "raise":
            raise ConnectionError("parity stop (no network)")
        from litellm import ModelResponse
        from pydantic import BaseModel

        class _Msg(BaseModel):
            content: str
        class _Choice(BaseModel):
            message: _Msg
            finish_reason: str = "stop"
        return ModelResponse(choices=[_Choice(message=_Msg(content=behavior[len("text:"):]))])

    return fake


def _patch_completion(behavior: str):
    """Return (patcher, captured): patch litellm.completion in dspy.clients.lm's
    namespace; every captured call is appended to the returned list."""
    captured: list[dict[str, Any]] = []
    return patch.object(dspy_lm.litellm, "completion", _fake_completion(behavior, captured)), captured


def _new_run_capture(behavior: str, model: str, lm_kwargs: dict[str, Any] | None = None):
    """Run run() itself (limit=1) and return (captured_requests, row).

    Only the fetch helper and litellm.completion are patched; the LM
    construction (defaults-plus-lm_kwargs merge) and dspy.context come from
    run.py. The selected case is the same one the old adapter receives.
    """
    patcher, captured = _patch_completion(behavior)
    with patcher, patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=_synthetic_fetch):
        with tempfile.TemporaryDirectory() as tmp:
            run(model=model, limit=1, out=Path(tmp), lm_kwargs=lm_kwargs)
            rows = json.loads((Path(tmp) / "predictions.json").read_text())
            assert len(rows) == 1
    return captured, rows[0]


def _old_predict(behavior: str, model: str, no_thinking: bool, case: Any):
    """Run the real, unmodified old adapter for one case and return its
    StructuredPrediction."""
    adapter = DSPyStructuredAdapter(model=model, no_thinking=no_thinking)
    patcher, _ = _patch_completion(behavior)
    with patcher:
        return adapter.predict(case)


class TestOutgoingRequestParity(unittest.TestCase):
    """run() (new side) and the real old adapter (old side) send equal requests
    for the same selected case, including the 28 output fields in order."""

    def _assert_same(self, old_caps, new_caps, label):
        self.assertEqual(len(old_caps), len(new_caps), f"{label}: attempt counts differ")
        for i, (o, n) in enumerate(zip(old_caps, new_caps)):
            self.assertEqual(_normalize_request(o), _normalize_request(n),
                             f"{label}: attempt {i} request differs: "
                             f"old={json.dumps(_normalize_request(o), default=str)[:800]} "
                             f"new={json.dumps(_normalize_request(n), default=str)[:800]}")

    def test_plain_model_name(self):
        """Plain model name (no @endpoint): run() and the old adapter send identical requests."""
        case = _selected_case()
        adapter = DSPyStructuredAdapter(model=_PLAIN_MODEL)
        patcher_old, old = _patch_completion("raise")
        with patcher_old:
            adapter.predict(case)
        new_caps, _row = _new_run_capture("raise", _PLAIN_MODEL)
        self._assert_same(old, new_caps, "plain")
        req = _normalize_request(new_caps[0])
        self.assertIn("response_format", req)
        self.assertEqual(req["model"], _PLAIN_MODEL)
        # The 28 output fields must all be present in the system prompt with
        # their canonical descriptions, in canonical order -- the
        # order-sensitive part of the parity.
        sys_msg = [m for m in new_caps[0]["messages"] if m["role"] == "system"][0]["content"]
        for i, label in enumerate(_labels()):
            self.assertIn(f"{i + 1}. `{label}` (bool)", sys_msg)
            self.assertIn(f": Whether the text expresses {label}.", sys_msg)
        # ...and in the exact canonical order (each field listed after the previous one).
        positions = [sys_msg.index(f"{i + 1}. `{label}` (bool)") for i, label in enumerate(_labels())]
        self.assertEqual(positions, sorted(positions), "output field listing is out of canonical order")
        # The request must carry the real selected context text, so the test
        # cannot pass on a stale or empty prompt.
        user_msg = [m for m in new_caps[0]["messages"] if m["role"] == "user"][0]["content"]
        self.assertIn(case.context, user_msg)

    def test_endpoint_form_with_no_thinking(self):
        """name@host:port via lm_kwargs (the caller's equivalent of the old
        adapter's no_thinking=True): run() and the old adapter send identical requests."""
        case = _selected_case()
        model_name, base = split_model_endpoint(_ENDPOINT_MODEL)
        import os
        lm_kwargs = {
            "api_base": base,
            "api_key": os.environ.get("OPENAI_API_KEY") or "unused",
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        adapter = DSPyStructuredAdapter(model=_ENDPOINT_MODEL, no_thinking=True)
        patcher_old, old = _patch_completion("raise")
        with patcher_old:
            adapter.predict(case)
        new_caps, _row = _new_run_capture("raise", f"openai/{model_name}", lm_kwargs)
        self._assert_same(old, new_caps, "endpoint")
        req = _normalize_request(new_caps[0])
        # Endpoint-specific fields must actually be present so the test cannot
        # pass vacuously.
        self.assertEqual(req["model"], f"openai/{model_name}")
        self.assertEqual(req["api_base"], "http://127.0.0.1:9999/v1")
        self.assertEqual(req["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertIn("response_format", req)

    def test_structured_output_and_fallback_attempts_compared(self):
        """With a model DSPy believes supports response schemas, both paths make
        two attempts (structured output first, JSON-object fallback); both must match."""
        case = _selected_case()
        adapter = DSPyStructuredAdapter(model=_GPT4O_MODEL)
        patcher_old, old = _patch_completion("raise")
        with patcher_old:
            adapter.predict(case)
        new_caps, _row = _new_run_capture("raise", _GPT4O_MODEL)
        self._assert_same(old, new_caps, "gpt-4o")
        self.assertEqual(len(new_caps), 2, "expected a structured attempt and a fallback attempt")
        # The structured attempt carries a pydantic response model whose schema
        # lists the 28 output field names in canonical order.
        first = _normalize_request(new_caps[0])
        self.assertIsInstance(first["response_format"], dict)
        self.assertEqual(list(first["response_format"]["properties"].keys()), _labels(),
                         "the 28 output field names must appear in canonical order")
        # The fallback attempt is plain JSON mode.
        self.assertEqual(_normalize_request(new_caps[1])["response_format"], {"type": "json_object"})

    def test_old_adapter_configure_cache_does_not_change_request(self):
        """The old adapter calls dspy.configure_cache globally inside predict;
        run() does not. The outgoing request must be unaffected: with and
        without the old adapter's cache configuration active, run()'s captured
        request is identical (the cache only wraps the completion call; it does
        not alter the request dict)."""
        before, _ = _new_run_capture("raise", _GPT4O_MODEL)
        # Run the real old adapter once so its dspy.configure_cache call is in
        # effect globally, then capture run() again.
        _old_predict("raise", _GPT4O_MODEL, False, _selected_case())
        after, _ = _new_run_capture("raise", _GPT4O_MODEL)
        self.assertEqual(len(before), len(after), "attempt counts changed after configure_cache")
        for i, (b, a) in enumerate(zip(before, after)):
            self.assertEqual(_normalize_request(b), _normalize_request(a),
                             f"attempt {i} changed after old adapter's configure_cache")

    def test_deliberate_instruction_difference_reports_unequal(self):
        """With a different instruction text (patched onto the signature run()
        uses) the comparison must report unequal (proves the comparison can
        fail)."""
        case = _selected_case()
        adapter = DSPyStructuredAdapter(model=_GPT4O_MODEL)
        patcher_old, old = _patch_completion("raise")
        with patcher_old:
            adapter.predict(case)

        # Alter the NEW side only: run() must use a signature with the same
        # 28 fields but a different instruction.
        fields = {"context": (str, dspy.InputField(desc="Text to classify."))}
        for label in _labels():
            fields[label] = (bool, dspy.OutputField(desc=f"Whether the text expresses {label}."))
        bad_sig = dspy.Signature(fields, "A deliberately different instruction so parity must fail.")
        patcher_new, new = _patch_completion("raise")
        with tempfile.TemporaryDirectory() as tmp:
            with patcher_new, patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=_synthetic_fetch), \
                    patch("comparison.dspy.goemotions.run.GoEmotionsLabels", bad_sig):
                run(model=_GPT4O_MODEL, limit=1, out=Path(tmp), lm_kwargs=None)

        self.assertEqual(len(old), len(new), "attempt counts must match")
        self.assertNotEqual(_normalize_request(old[0]), _normalize_request(new[0]),
                            "requests must differ when the instruction differs")
        # Both sides must actually carry their respective instructions, so the
        # test cannot pass by capturing nothing.
        old_sys = [m for m in old[0]["messages"] if m["role"] == "system"][0]["content"]
        new_sys = [m for m in new[0]["messages"] if m["role"] == "system"][0]["content"]
        self.assertIn("Return every field as a native JSON value matching its declared type.", old_sys)
        self.assertIn("A deliberately different instruction so parity must fail.", new_sys)


@unittest.skipUnless(_SOURCE_DIR.is_dir(),
                     "real GoEmotions source capture (comparison/results/camp-dspy-on-goemotions/source) not present; "
                     "this stronger-evidence test is skipped on a fresh clone")
class TestRealSourceParity(unittest.TestCase):
    """One additional test using the real local GoEmotions capture (when present)
    for stronger evidence: run() and the real old adapter send identical
    requests for the same selected case from the real data."""

    def test_real_source_request_parity(self):
        test = (_SOURCE_DIR / "test.tsv").read_bytes()
        label_bytes = (_SOURCE_DIR / "emotions.txt").read_bytes()
        cases = normalize(test, label_bytes)
        case = select_cases(cases, 1)[0]

        def real_fetch(destination: Path):
            destination.mkdir(parents=True, exist_ok=True)
            source_info = {"sources": [
                {"name": "test.tsv", "url": "local", "final_url": "local", "sha256": "a" * 64, "response_headers": {}},
                {"name": "emotions.txt", "url": "local", "final_url": "local", "sha256": "b" * 64, "response_headers": {}},
            ]}
            return test, label_bytes, source_info

        adapter = DSPyStructuredAdapter(model=_GPT4O_MODEL)
        patcher_old, old = _patch_completion("raise")
        with patcher_old:
            adapter.predict(case)

        patcher_new, new = _patch_completion("raise")
        with patcher_new, patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=real_fetch):
            with tempfile.TemporaryDirectory() as tmp:
                run(model=_GPT4O_MODEL, limit=1, out=Path(tmp))

        self.assertEqual(len(old), len(new), "attempt counts differ")
        for i, (o, n) in enumerate(zip(old, new)):
            self.assertEqual(_normalize_request(o), _normalize_request(n),
                             f"real-source attempt {i} request differs")
        user_msg = [m for m in new[0]["messages"] if m["role"] == "user"][0]["content"]
        self.assertIn(case.context, user_msg)


class TestStatusAndErrorCodeParity(unittest.TestCase):
    """For the same fake model answer, run() (new side, read back from
    predictions.json) and the real old adapter give the same status,
    error_code and prediction for the same selected case."""

    def _run_both(self, behavior: str, model: str = _GPT4O_MODEL):
        case = _selected_case()
        _caps, row = _new_run_capture(behavior, model)
        old_pred = _old_predict(behavior, model, False, case)
        return old_pred, row

    def test_valid_answer(self):
        old, row = self._run_both("text:" + json.dumps(_all_false()))
        # New side equals old side.
        self.assertEqual(row["status"], old.status)
        self.assertEqual(row["error_code"], old.error_code)
        self.assertEqual(row["prediction"], old.prediction)
        # Exact expected values under the installed version.
        self.assertEqual(old.status, "ok")
        self.assertIsNone(old.error_code)
        self.assertEqual(old.prediction, _all_false())
        self.assertEqual(row["status"], "ok")
        self.assertIsNone(row["error_code"])
        self.assertEqual(row["prediction"], _all_false())

    def test_non_boolean_answer(self):
        """A field with a non-Boolean value (a string where a bool is declared).

        Probed and asserted under dspy 3.2.1: pydantic coerces the string to a
        Boolean (e.g. "yes" -> True), so both paths produce a valid, complete
        object and return ok -- old and new are equal, and that equality is the
        parity result (not a fix)."""
        bad = _all_false()
        bad[_labels()[0]] = "yes"
        old, row = self._run_both("text:" + json.dumps(bad))
        self.assertEqual(row["status"], old.status)
        self.assertEqual(row["error_code"], old.error_code)
        self.assertEqual(row["prediction"], old.prediction)
        # Exact expected values under the installed dspy 3.2.1.
        expected = _all_false()
        expected[_labels()[0]] = True
        self.assertEqual(old.status, "ok")
        self.assertIsNone(old.error_code)
        self.assertEqual(old.prediction, expected)
        self.assertEqual(row["status"], "ok")
        self.assertIsNone(row["error_code"])
        self.assertEqual(row["prediction"], expected)

    def test_missing_field(self):
        """An answer that omits one of the 28 fields.

        Probed and asserted under the installed dspy 3.2.1: the adapter raises
        AdapterParseError (a plain Exception, NOT a ValueError), the
        structured attempt fails so there is a JSON-mode fallback attempt, and
        the old code's own lookup (getattr on the dspy module, empty-tuple
        default) finds nothing -- so BOTH paths map it to error /
        dspy_provider_error, exactly like the old code. Such answers are
        excluded from the quality denominator; do not \"fix\" it."""
        missing = {k: v for k, v in _all_false().items() if k != _labels()[0]}
        self.assertEqual(len(missing), 27)
        old, row = self._run_both("text:" + json.dumps(missing))
        self.assertEqual(row["status"], old.status)
        self.assertEqual(row["error_code"], old.error_code)
        self.assertEqual(row["prediction"], old.prediction)
        # Exact expected values under the installed dspy 3.2.1.
        self.assertEqual(old.status, "error")
        self.assertEqual(old.error_code, "dspy_provider_error")
        self.assertIsNone(old.prediction)
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["error_code"], "dspy_provider_error")
        self.assertIsNone(row["prediction"])

    def test_unparseable_text(self):
        old, row = self._run_both("text:this is not valid json at all")
        self.assertEqual(row["status"], old.status)
        self.assertEqual(row["error_code"], old.error_code)
        self.assertEqual(row["prediction"], old.prediction)
        # Exact expected values under the installed dspy 3.2.1: the
        # AdapterParseError lookup (getattr on the dspy module, empty-tuple
        # default) finds nothing, so both paths map unparseable text to
        # error / dspy_provider_error, exactly like the old code does here.
        self.assertEqual(old.status, "error")
        self.assertEqual(old.error_code, "dspy_provider_error")
        self.assertIsNone(old.prediction)
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["error_code"], "dspy_provider_error")
        self.assertIsNone(row["prediction"])

    def test_transport_exception(self):
        old, row = self._run_both("raise")
        self.assertEqual(row["status"], old.status)
        self.assertEqual(row["error_code"], old.error_code)
        self.assertEqual(row["prediction"], old.prediction)
        # Exact expected values under the installed version.
        self.assertEqual(old.status, "error")
        self.assertEqual(old.error_code, "dspy_provider_error")
        self.assertIsNone(old.prediction)
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["error_code"], "dspy_provider_error")
        self.assertIsNone(row["prediction"])


class TestLmKwargsMerge(unittest.TestCase):
    """lm_kwargs can override temperature and cache without a duplicate-keyword
    TypeError, and the summary records the values actually used.

    The new side is run() itself; a spy on dspy.LM observes the exact
    construction arguments run() passes (the defaults-plus-lm_kwargs merge),
    and the summary run() writes records the values actually used."""

    def _run_with_lm_spy(self, lm_kwargs: dict[str, Any] | None):
        import comparison.dspy.goemotions.run as runmod
        original_lm = runmod.dspy.LM
        real_lms = []

        def spy_lm(model, **kwargs):
            instance = original_lm(model, **kwargs)
            real_lms.append((model, dict(kwargs), instance))
            return instance

        behavior = "text:" + json.dumps(_all_false())
        patcher, _ = _patch_completion(behavior)
        with patcher, patch.object(runmod.dspy, "LM", spy_lm), \
                patch("comparison.dspy.goemotions.run.fetch_sources", side_effect=_synthetic_fetch):
            with tempfile.TemporaryDirectory() as tmp:
                summary = runmod.run(model=_GPT4O_MODEL, limit=1, out=Path(tmp), lm_kwargs=lm_kwargs)
        return real_lms, summary

    def test_override_temperature_and_cache(self):
        real_lms, summary = self._run_with_lm_spy({"temperature": 0.7, "cache": True})
        # No duplicate-keyword TypeError was raised (we are here). The LM was
        # built with the caller's values, not the defaults.
        self.assertEqual(len(real_lms), 1)
        model, kwargs, _instance = real_lms[0]
        self.assertEqual(model, _GPT4O_MODEL)
        self.assertEqual(kwargs["temperature"], 0.7)
        self.assertIs(kwargs["cache"], True)
        # The summary records the values actually used, not hardcoded defaults.
        self.assertEqual(summary["settings"]["temperature"], 0.7)
        self.assertEqual(summary["settings"]["cache"], True)
        self.assertEqual(summary["settings"]["lm_kwargs_keys"], ["cache", "temperature"])

    def test_defaults_when_no_override(self):
        real_lms, summary = self._run_with_lm_spy(None)
        self.assertEqual(len(real_lms), 1)
        _model, kwargs, _instance = real_lms[0]
        self.assertEqual(kwargs["temperature"], 0)
        self.assertIs(kwargs["cache"], False)
        self.assertEqual(summary["settings"]["temperature"], 0)
        self.assertEqual(summary["settings"]["cache"], False)
        self.assertEqual(summary["settings"]["lm_kwargs_keys"], [])


if __name__ == "__main__":
    unittest.main()
