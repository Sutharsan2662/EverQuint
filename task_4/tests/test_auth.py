"""Offline auth regression tests use temporary SQLite; no real accounts or Groq calls."""
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select

from backend.auth import AuthStore, COOKIE, PH, SESSION_SECONDS, auth_router, sessions, users
from backend.security import RequestGuard


class AuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.admin_hash = PH.hash('local-test-admin-phrase')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = create_engine('sqlite:///' + str(Path(self.tmp.name) / 'auth.sqlite3'))
        self.addCleanup(self.engine.dispose)
        self.now = 1000000.0
        self.store = AuthStore(self.engine, 'owner', self.admin_hash, clock=lambda: self.now)
        self.app = FastAPI()
        self.app.add_middleware(RequestGuard)
        self.app.include_router(auth_router(self.store))
        @self.app.get('/protected')
        def protected(request: Request):
            return self.store.current(request)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def register(self, name='learner', password='local-test-user-phrase', accept=True):
        return self.client.post('/api/auth/register', json={'username':name,'password':password,'accept_activity_logging':accept})

    def login(self, name='learner', password='local-test-user-phrase'):
        return self.client.post('/api/auth/login', json={'username':name,'password':password})

    def test_register_and_hash(self):
        self.assertEqual(self.register().status_code,201)
        self.assertEqual(self.register('LEARNER').status_code,409)
        with self.engine.connect() as db:
            row=db.execute(select(users).where(users.c.username=='learner')).mappings().one()
        self.assertNotEqual(row['password_hash'],'local-test-user-phrase')
        self.assertTrue(PH.verify(row['password_hash'],'local-test-user-phrase'))
        self.assertEqual(row['role'],'user')

    def test_notice_and_role_injection(self):
        self.assertEqual(self.register(accept=False).status_code,422)
        self.assertEqual(self.register('owner').status_code,409)
        self.assertEqual(self.register('admin').status_code,409)
        self.assertEqual(self.client.post('/api/auth/register',json={'username':'hacker','password':'local-test-user-phrase','accept_activity_logging':True,'role':'admin'}).status_code,422)
        self.assertEqual(self.register(password='short').status_code,422)

    def test_login_logout_and_hashed_token(self):
        self.assertEqual(self.client.get('/protected').status_code,401)
        self.register()
        self.assertEqual(self.login(password='wrong').status_code,401)
        r=self.login(); self.assertEqual(r.status_code,200)
        self.assertNotIn('password_hash',r.json())
        self.assertIn('HttpOnly',r.headers['set-cookie'])
        self.assertIn('SameSite=strict',r.headers['set-cookie'])
        token=self.client.cookies.get(COOKIE)
        with self.engine.connect() as db:
            self.assertNotEqual(db.execute(select(sessions.c.token_hash)).scalar_one(),token)
        self.assertEqual(self.client.get('/protected').json()['username'],'learner')
        self.assertEqual(self.client.post('/api/auth/logout',json={}).status_code,200)
        self.client.cookies.set(COOKIE, token)
        self.assertEqual(self.client.get('/protected').status_code,401)

    def test_session_expiry(self):
        self.register(); self.login()
        self.now += SESSION_SECONDS + 1
        self.assertEqual(self.client.get('/api/auth/me').status_code,401)

    def test_admin_and_history_isolation(self):
        self.register(); self.register('another')
        a=self.login().json()['id']
        event=self.store.start_activity(a,'Example problem')
        self.store.finish_activity(event,{'solution':{'final_answer':'42','category':'Math'},'score':80},2,100,0.2)
        self.assertEqual(self.client.get('/api/history').json()[0]['answer'],'42')
        self.assertEqual(self.client.get('/api/admin/users').status_code,403)
        self.assertEqual(self.client.get('/api/admin/activity').status_code,403)
        self.assertEqual(self.client.get('/api/admin/logins').status_code,403)
        self.login('another')
        self.assertEqual(self.client.get('/api/history').json(),[])
        self.login('owner','local-test-admin-phrase')
        r=self.client.get('/api/admin/users'); self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()),3)
        self.assertNotIn('password_hash',str(r.json()))
        self.assertEqual(self.client.get('/api/admin/activity').json()[0]['api_calls'],2)
        self.assertEqual(self.client.get('/api/admin/logins',params={'user_id':a}).json()[0]['username'],'learner')

    def test_rate_limit(self):
        for _ in range(8):
            self.assertEqual(self.login(password='wrong').status_code,401)
        self.assertEqual(self.login(password='wrong').status_code,429)

    def test_cross_site_post_blocked(self):
        self.assertEqual(self.client.post('/api/auth/login',json={'username':'owner','password':'wrong'},headers={'Origin':'https://evil.invalid'}).status_code,403)

    def test_admin_password_rotation_revokes_session(self):
        self.login('owner','local-test-admin-phrase')
        AuthStore(self.engine,'owner',PH.hash('rotated-admin-test-phrase'),clock=lambda:self.now)
        self.assertEqual(self.client.get('/api/auth/me').status_code,401)
        self.assertEqual(self.login('owner','rotated-admin-test-phrase').status_code,200)

    def test_retention(self):
        self.register(); user_id=self.login().json()['id']
        event=self.store.start_activity(user_id,'Old question')
        self.store.finish_activity(event,api_calls=1,tokens=12)
        self.now += 31*86400
        self.assertEqual(self.store.history(user_id),[])
        self.assertEqual(self.store.login_history(user_id),[])

    def test_secure_cookie(self):
        self.store.secure_cookie=True
        self.register(); r=self.login()
        self.assertIn('Secure',r.headers['set-cookie'])


if __name__ == '__main__':
    unittest.main()
