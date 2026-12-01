import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.security import QuotaLedger, LimitExceeded, RequestGuard, retry_seconds
from backend.groq_client import GroqClient, Usage, ProviderError


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'quota.sqlite3'
        self.now = 100000.0
        self.ledger = QuotaLedger(self.path, daily=4, minute=2, visitor=2, clock=lambda: self.now)

    def test_rolling_limits_and_reopen(self):
        for _ in range(2): self.ledger.reserve_call()
        with self.assertRaises(LimitExceeded): self.ledger.reserve_call()
        self.now += 61
        again = QuotaLedger(self.path, daily=4, minute=2, visitor=2, clock=lambda: self.now)
        self.assertEqual(again.snapshot()['used'], 2)
        for _ in range(2): again.reserve_call()
        self.now += 61
        with self.assertRaises(LimitExceeded): again.reserve_call()
        self.now += 86401
        again.reserve_call()
        self.assertEqual(again.snapshot()['used'], 1)

    def test_visitors_and_cooldown(self):
        for _ in range(2): self.ledger.admit_visitor('client-a')
        with self.assertRaises(LimitExceeded): self.ledger.admit_visitor('client-a')
        self.ledger.admit_visitor('client-b')
        self.ledger.cool_down(90)
        with self.assertRaises(LimitExceeded): self.ledger.reserve_call()
        self.now += 91
        self.ledger.reserve_call()
        self.ledger.admit_visitor('client-a')
        self.assertEqual(retry_seconds('1m2.5s'), 63)

    def test_atomic_concurrent_limit(self):
        def attempt(_):
            try: self.ledger.reserve_call(); return True
            except LimitExceeded: return False
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(attempt, range(8))), 2)

    def test_upstream_blocked_before_network(self):
        self.ledger.reserve_call(); self.ledger.reserve_call()
        with patch('backend.groq_client.requests.post') as post:
            with self.assertRaises(ProviderError): GroqClient('fake',guard=self.ledger).generate({},Usage())
            post.assert_not_called()

    def test_429_enforces_cooldown(self):
        response=Mock(status_code=429,headers={'retry-after':'120'})
        with patch('backend.groq_client.requests.post',return_value=response) as post:
            for _ in range(2):
                with self.assertRaises(ProviderError): GroqClient('fake',guard=self.ledger).generate({},Usage())
            self.assertEqual(post.call_count,1)
        self.assertEqual(self.ledger.snapshot()['cooldown_seconds'],120)


class GuardTests(unittest.TestCase):
    def setUp(self):
        app=FastAPI()
        app.add_middleware(RequestGuard,max_body=100)
        @app.post('/api/demo')
        def demo(data: dict): return data
        self.client=TestClient(app)

    def test_json_and_security_headers(self):
        r=self.client.post('/api/demo',json={'q':'hello'})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.headers['x-content-type-options'],'nosniff')
        self.assertIn("script-src 'self'",r.headers['content-security-policy'])
        self.assertEqual(self.client.post('/api/demo',json={},headers={'Origin':'https://evil.invalid'}).status_code,403)
        self.assertEqual(self.client.post('/api/demo',content='hello').status_code,415)

    def test_body_limit(self):
        self.assertEqual(self.client.post('/api/demo',json={'q':'a'*120}).status_code,413)
        self.assertEqual(self.client.post('/api/demo',content=iter([b'a'*60,b'b'*60]),headers={'content-type':'application/json'}).status_code,413)

if __name__=='__main__': unittest.main()
