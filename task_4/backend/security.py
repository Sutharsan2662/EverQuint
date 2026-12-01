"""Single-instance quota ledger and bounded public HTTP requests."""
import hashlib
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from starlette.responses import JSONResponse
from .config import BASE_DIR


def setting(name, default, low, high):
    value = int(os.getenv(name, str(default)))
    if not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}')
    return value


class LimitExceeded(RuntimeError):
    def __init__(self, message, seconds):
        super().__init__(message)
        self.seconds = max(1, math.ceil(seconds))


class QuotaLedger:
    """Atomic rolling windows. Counts attempted upstream calls, including failures."""
    def __init__(self, path, daily=100, minute=10, visitor=3, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.daily, self.minute, self.visitor, self.clock = daily, minute, visitor, clock
        with self.transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS events (kind TEXT, subject TEXT, stamp REAL)')
            db.execute('CREATE INDEX IF NOT EXISTS ix_events ON events(kind, subject, stamp)')
            db.execute('CREATE TABLE IF NOT EXISTS cooldown (id INTEGER PRIMARY KEY, until REAL)')

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _check(self, db, kind, subject, now, window, limit, message):
        count, oldest = db.execute('SELECT COUNT(*), MIN(stamp) FROM events WHERE kind=? AND subject=? AND stamp>?', (kind, subject, now-window)).fetchone()
        if count >= limit:
            raise LimitExceeded(message, oldest+window-now)

    def admit_visitor(self, peer):
        # Pseudonymous, not anonymous; no questions or API keys are stored.
        subject = hashlib.sha256(peer.encode()).hexdigest()
        now = self.clock()
        with self.transaction() as db:
            db.execute('DELETE FROM events WHERE stamp<=?', (now-86400,))
            self._check(db, 'visitor', subject, now, 60, self.visitor, 'Visitor limit reached. Please try again shortly.')
            db.execute('INSERT INTO events VALUES (?, ?, ?)', ('visitor', subject, now))

    def reserve_call(self):
        now = self.clock()
        with self.transaction() as db:
            db.execute('DELETE FROM events WHERE stamp<=?', (now-86400,))
            until = db.execute('SELECT until FROM cooldown WHERE id=1').fetchone()
            if until and until[0] > now:
                raise LimitExceeded('Groq is cooling down after a provider rate limit.', until[0]-now)
            self._check(db, 'call', '', now, 86400, self.daily, 'Demo request budget exhausted. Please return later.')
            self._check(db, 'call', '', now, 60, self.minute, 'Demo engine rate limit reached. Please try again shortly.')
            db.execute('INSERT INTO events VALUES (?, ?, ?)', ('call', '', now))

    def cool_down(self, seconds):
        until = self.clock() + max(1, min(86400, seconds))
        with self.transaction() as db:
            db.execute('INSERT INTO cooldown VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET until=MAX(cooldown.until, excluded.until)', (until,))

    def snapshot(self):
        now = self.clock()
        with self.transaction() as db:
            count = db.execute("SELECT COUNT(*) FROM events WHERE kind='call' AND stamp>?", (now-86400,)).fetchone()[0]
            row = db.execute('SELECT until FROM cooldown WHERE id=1').fetchone()
        return {'limit': self.daily, 'used': count, 'remaining': max(0, self.daily-count), 'window': 'rolling 24h', 'cooldown_seconds': max(0, math.ceil(row[0]-now)) if row else 0}


def retry_seconds(value, fallback=60):
    """Accept seconds or Groq duration strings (e.g. 1m2.5s)."""
    value = str(value or '').strip()[:80]
    if re.fullmatch(r'\d{1,9}(?:\.\d{1,9})?', value):
        return max(1, min(86400, math.ceil(float(value))))
    match = re.fullmatch(r'(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?', value)
    if match and any(match.groups()):
        h,m,s = match.groups()
        return max(1, min(86400, math.ceil(int(h or 0)*3600+int(m or 0)*60+float(s or 0))))
    return fallback


def create_ledger():
    return QuotaLedger(os.getenv('QUOTA_DB_PATH', str(BASE_DIR/'.runtime'/'limits.sqlite3')),
                       daily=setting('DEMO_DAILY_CALLS', 100, 1, 100000),
                       minute=setting('DEMO_CALLS_PER_MINUTE', 10, 1, 1000),
                       visitor=setting('DEMO_SOLVES_PER_MINUTE', 3, 1, 100))


class RequestGuard:
    """Reject oversized and cross-site API POSTs before request parsing."""
    def __init__(self, app, max_body=32768):
        self.app, self.max_body = app, max_body

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        async def secured_send(message):
            if message['type'] == 'http.response.start':
                # Local Swagger UI uses its bundled CDN scripts. It is disabled in public mode.
                csp = (b"default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data: https://fastapi.tiangolo.com; connect-src 'self'; frame-ancestors 'none'" if scope['path'] in ('/docs','/redoc') else b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
                message['headers'] = list(message.get('headers', [])) + [
                    (b'x-content-type-options', b'nosniff'), (b'referrer-policy', b'no-referrer'),
                    (b'x-frame-options', b'DENY'), (b'permissions-policy', b'camera=(), microphone=(), geolocation=()'),
                    (b'content-security-policy', csp)]
            await send(message)
        async def reject(code, detail):
            await JSONResponse({'detail':detail}, status_code=code)(scope, receive, secured_send)
        if scope['method']=='POST' and scope['path'].startswith('/api/'):
            origin = headers.get(b'origin')
            host = headers.get(b'host', b'')
            if headers.get(b'sec-fetch-site') == b'cross-site' or (origin and origin not in (b'http://'+host,b'https://'+host)):
                return await reject(403, 'Cross-site requests are not permitted.')
            if headers.get(b'content-type', b'').split(b';')[0].strip().lower() != b'application/json':
                return await reject(415, 'Use application/json.')
            length = headers.get(b'content-length')
            if length is not None:
                try:
                    declared = int(length)
                    if declared < 0: raise ValueError
                except ValueError:
                    return await reject(400,'Invalid content length.')
                if declared > self.max_body:
                    return await reject(413,'Request body too large.')
            body = bytearray()
            while True:
                part = await receive()
                if part['type']=='http.disconnect': return
                body.extend(part.get('body',b''))
                if len(body)>self.max_body:
                    return await reject(413,'Request body too large.')
                if not part.get('more_body',False): break
            delivered = False
            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type':'http.request','body':bytes(body),'more_body':False}
                return await receive()
            return await self.app(scope, replay, secured_send)
        return await self.app(scope, receive, secured_send)
