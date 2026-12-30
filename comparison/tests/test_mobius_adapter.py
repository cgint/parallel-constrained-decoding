"""Offline unit tests for MobiusStructuredAdapter (no live network calls)."""
from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from comparison.multi_field.mobius_adapter import MobiusStructuredAdapter
from comparison.multi_field.models import StructuredCase


def _mock_urlopen(status: int, payload: dict):
    cm = MagicMock()
    cm.__enter__.return_value = cm
    cm.__exit__.return_value = False
    cm.status = status
    cm.read.return_value = json.dumps(payload).encode('utf-8')
    return cm


class TestMobiusStructuredAdapter(unittest.TestCase):
    def test_enum_choice_maps_criteria_null_and_persists_probabilities(self):
        choices = [f'label_{i}' for i in range(77)]
        case = StructuredCase(
            case_id='b77-1',
            context='my card was declined',
            schema={'intent': {'type': 'enum', 'choices': choices, 'description': 'BANKING77 intent'}},
            gold={'intent': 'label_76'},
        )
        captured = {}

        def fake_post(payload):
            captured['payload'] = payload
            return {
                'model': 'mobius-1-flash-FP8',
                'answers': {
                    'intent': {
                        'type': 'choice',
                        'choice': 'label_76',
                        'confidence': 0.98,
                        'probabilities': {'label_76': 0.98, 'label_0': 0.02},
                    }
                },
                'usage': {'input_tokens': 320, 'output_tokens': 0},
            }

        ad = MobiusStructuredAdapter('http://localhost:8100')
        with patch.object(ad, '_post_decisions', side_effect=fake_post):
            pred = ad.predict(case)

        self.assertEqual(pred.status, 'ok')
        self.assertTrue(pred.exact_valid)
        self.assertEqual(pred.prediction, {'intent': 'label_76'})
        self.assertEqual(captured['payload']['questions']['intent']['criteria'], {c: None for c in choices})
        self.assertEqual(pred.diagnostics['probabilities']['label_76'], 0.98)

    def test_out_of_enum_marked_invalid(self):
        case = StructuredCase(
            case_id='c-1',
            context='hello',
            schema={'intent': {'type': 'enum', 'choices': ['a', 'b']}},
            gold={'intent': 'a'},
        )
        ad = MobiusStructuredAdapter('http://localhost:8100')
        with patch.object(ad, '_post_decisions', return_value={'answers': {'intent': {'choice': 'z'}}}):
            pred = ad.predict(case)

        self.assertEqual(pred.status, 'invalid')
        self.assertEqual(pred.error_code, 'out_of_enum')

    def test_boolean_noul_threshold_and_scores_persisted(self):
        case = StructuredCase(
            case_id='goe-1',
            context='Lol I love this!',
            schema={
                'amusement': {'type': 'boolean', 'description': 'Whether the text expresses amusement.'},
                'anger': {'type': 'boolean', 'description': 'Whether the text expresses anger.'},
                'love': {'type': 'boolean', 'description': 'Whether the text expresses love.'},
            },
            gold={'amusement': True, 'anger': False, 'love': True},
        )
        captured = {}

        def fake_post(payload):
            captured['payload'] = payload
            return {
                'model': 'mobius-1-flash-FP8',
                'answers': {
                    'amusement': {'type': 'noul', 'noul': 0.97},
                    'anger': {'type': 'noul', 'noul': 0.02},
                    'love': {'type': 'noul', 'noul': 0.50},
                },
            }

        ad = MobiusStructuredAdapter('http://localhost:8100')
        with patch.object(ad, '_post_decisions', side_effect=fake_post):
            pred = ad.predict(case)

        self.assertEqual(pred.status, 'ok')
        self.assertEqual(pred.prediction, {'amusement': True, 'anger': False, 'love': True})
        self.assertEqual(
            captured['payload']['questions']['amusement'],
            {'type': 'noul', 'instructions': 'Does this text express amusement?'},
        )
        self.assertEqual(pred.diagnostics['noul_scores'], {'amusement': 0.97, 'anger': 0.02, 'love': 0.5})

    def test_multi_enum_rejected_locally_without_http(self):
        case = StructuredCase(
            case_id='bad-1',
            context='text',
            schema={
                'a': {'type': 'enum', 'choices': ['x', 'y']},
                'b': {'type': 'enum', 'choices': ['p', 'q']},
            },
            gold={'a': 'x', 'b': 'p'},
        )
        ad = MobiusStructuredAdapter('http://localhost:8100')
        with patch.object(ad, '_post_decisions') as mock_post:
            pred = ad.predict(case)
        mock_post.assert_not_called()
        self.assertEqual(pred.status, 'error')
        self.assertEqual(pred.error_code, 'invalid_case')

    def test_malformed_response_marked_invalid(self):
        case = StructuredCase(
            case_id='bad-2',
            context='text',
            schema={'anger': {'type': 'boolean'}},
            gold={'anger': False},
        )
        ad = MobiusStructuredAdapter('http://localhost:8100')
        with patch.object(ad, '_post_decisions', return_value={'answers': {}}):
            pred = ad.predict(case)
        self.assertEqual(pred.status, 'invalid')
        self.assertEqual(pred.error_code, 'malformed_response')

    def test_availability_checks_health_ready(self):
        ad = MobiusStructuredAdapter('http://localhost:8100')
        with patch('urllib.request.urlopen', return_value=_mock_urlopen(200, {'status': 'ready'})):
            self.assertTrue(ad.availability())
        with patch('urllib.request.urlopen', return_value=_mock_urlopen(200, {'status': 'loading'})):
            self.assertFalse(ad.availability())
        with patch('urllib.request.urlopen', side_effect=OSError('refused')):
            self.assertFalse(ad.availability())


if __name__ == '__main__':
    unittest.main()
