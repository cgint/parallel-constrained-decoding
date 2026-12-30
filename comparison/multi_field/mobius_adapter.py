"""Mobius adapter: vllm-sr/mobius-1-flash served via vllm-srun /v1/decisions.

Mobius-1-Flash is an open-weights looped decision transformer (Qwen3.5 backbone,
Apache-2.0) trained specifically for typed decisions (`choice`, `noul`, `set`,
etc.) and served via `vllm-srun` over HTTP (`POST /v1/decisions`).

Contract (verified against vllm-srun 0.2.0):
  health:   GET /health -> {"status": "ready", ...}
  request:  {"model": <str>, "state": <str>, "questions": {<id>: {...}}}
    - enum:    {"type": "choice", "instructions": <str>,
                "criteria": {<choice>: null, ...}}
    - boolean: one `noul` question per field in a single request:
               {"type": "noul", "instructions": "Does this text express <label>?"}
  response: {"model": <str>, "answers": {<id>: {...}}, "usage": {...}}
    - choice: {"type": "choice", "choice": <str>, "confidence": <float>,
               "probabilities": {<choice>: <float>, ...}}
    - noul:   {"type": "noul", "noul": <float>}  # P(yes); threshold >= 0.5

Why 28x `noul` instead of `set` for GoEmotions:
  Live probes on a LAN NVIDIA GB10 host showed identical predictions on all tested cases,
  full per-label probabilities persisted for threshold reanalysis, ~34% lower
  latency (~1.4s vs ~2.1s), and direct contract parity with the Jev Noul lane.

Latency: client-side wall-clock in ms (includes the LAN hop to the GPU host),
matching the other grid arms.
"""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from .models import StructuredCase, StructuredPrediction

DEFAULT_MOBIUS_MODEL = 'vllm-sr/mobius-1-flash-FP8'


def _all_boolean(schema: dict[str, dict[str, Any]]) -> bool:
    return bool(schema) and all(spec['type'] == 'boolean' for spec in schema.values())


class MobiusStructuredAdapter:
    provider = 'mobius'

    def __init__(
        self,
        endpoint: str,
        model: str = DEFAULT_MOBIUS_MODEL,
        timeout_s: float = 60.0,
    ):
        """endpoint: base URL of the vllm-srun service, e.g. http://localhost:8100."""
        self.model = model
        self.endpoint = endpoint.rstrip('/')
        self.timeout_s = timeout_s

    def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode('utf-8')
        request = urllib.request.Request(
            f'{self.endpoint}/v1/decisions',
            data=body,
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read().decode('utf-8'))

    @staticmethod
    def _valid_choice_prediction(value: Any, choices: list[str]) -> bool:
        return isinstance(value, str) and value in choices

    @staticmethod
    def _valid_boolean_prediction(value: Any) -> bool:
        return type(value) is bool

    def availability(self) -> bool:
        """Readiness probe: GET /health must return HTTP 200 with status=='ready'."""
        try:
            request = urllib.request.Request(f'{self.endpoint}/health', method='GET')
            with urllib.request.urlopen(request, timeout=min(5.0, self.timeout_s)) as response:
                if response.status != 200:
                    return False
                data = json.loads(response.read().decode('utf-8'))
                return data.get('status') == 'ready'
        except Exception:
            return False

    def predict(self, case: StructuredCase) -> StructuredPrediction:
        """Predict one StructuredCase via POST /v1/decisions."""
        schema = case.schema
        fields = list(schema)

        if _all_boolean(schema):
            lane = 'boolean'
        elif len(schema) == 1 and schema[fields[0]]['type'] == 'enum':
            lane = 'enum'
        else:
            return StructuredPrediction.error(self.provider, self.model, 'invalid_case')

        if lane == 'boolean':
            questions: dict[str, Any] = {
                key: {
                    'type': 'noul',
                    'instructions': f"Does this text express {key.replace('_', ' ')}?",
                }
                for key in fields
            }
        else:
            key = fields[0]
            choices = list(schema[key]['choices'])
            questions = {
                key: {
                    'type': 'choice',
                    'instructions': schema[key].get('description', '') or f'Classify the {key}.',
                    'criteria': {c: None for c in choices},
                }
            }

        payload = {'model': self.model, 'state': case.context, 'questions': questions}

        started = time.perf_counter()
        try:
            response = self._post_decisions(payload)
        except Exception:
            latency = (time.perf_counter() - started) * 1000
            return StructuredPrediction.error(self.provider, self.model, 'provider_error', latency)
        latency = (time.perf_counter() - started) * 1000

        answers = response.get('answers') or {}
        try:
            if lane == 'boolean':
                noul_scores: dict[str, float] = {}
                for k in fields:
                    raw = answers[k]['noul']
                    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                        raise TypeError(f'expected float noul score for {k}')
                    noul_scores[k] = float(raw)
                prediction: dict[str, Any] = {k: (noul_scores[k] >= 0.5) for k in fields}
                exact = all(self._valid_boolean_prediction(prediction[k]) for k in fields)
                diagnostics: dict[str, Any] = {
                    'noul_scores': noul_scores,
                    'usage': response.get('usage'),
                    'model': response.get('model'),
                }
            else:
                key = fields[0]
                choice = answers[key]['choice']
                prediction = {key: choice}
                exact = self._valid_choice_prediction(choice, list(schema[key]['choices']))
                diagnostics = {
                    'confidence': answers[key].get('confidence'),
                    'probabilities': answers[key].get('probabilities'),
                    'usage': response.get('usage'),
                    'model': response.get('model'),
                }
        except (KeyError, TypeError, ValueError):
            return StructuredPrediction.invalid(self.provider, self.model, 'malformed_response', latency)

        if not exact:
            return StructuredPrediction.invalid(self.provider, self.model, 'out_of_enum', latency)

        return StructuredPrediction(
            self.provider,
            self.model,
            'ok',
            prediction,
            latency,
            exact_valid=True,
            diagnostics=diagnostics,
        )
