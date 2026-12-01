"""Offline regression checks: run python -m unittest tests.test_web."""
import json
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app
from backend.config import DEFAULT_QUESTION
from backend.math_engine import equivalent
from backend.schemas import Solution, Calculation

class WebTests(unittest.TestCase):
    def test_count_comparison(self):
        self.assertTrue(equivalent('12 people', '12 people like both coffee and tea.'))
        self.assertTrue(equivalent('12 people', '12 people who like both tea and coffee'))
        for answer in ['13 people like both coffee and tea', '12 people do not like both coffee and tea', '12 people like both coffee and tea and 8 do not', '12 balloons']:
            self.assertFalse(equivalent('12 people', answer))
    def test_api(self):
        client = TestClient(app)
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.get('/assets/app.js').status_code, 200)
        self.assertEqual(client.get('/health').json(), {'status':'ok'})
        self.assertEqual(client.post('/api/solve', json={'question':''}).status_code, 422)
        def generate(self, payload, usage):
            usage.requests += 1
            return Solution(category='Set theory', plan=['Inclusion-exclusion'], formulas=[], steps=['12+15-15=12'], calculations=[Calculation(expression='12+15-15',result='12')], final_answer='12 people like both coffee and tea', assumptions=[])
        with patch('backend.groq_client.GroqClient.generate', generate):
            response = client.post('/api/solve', json={'question':DEFAULT_QUESTION})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.splitlines()]
        result = next(e['result'] for e in events if e['type']=='result')
        self.assertEqual(result['score'],70)
        self.assertEqual(result['requests'],1)
        self.assertEqual(result['independent']['values']['both'],12)
        self.assertTrue(any(e['type']=='usage' for e in events))

if __name__=='__main__':
    unittest.main()
