"""Opt-in local account management; no passwords or session tokens in API output."""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone

from argon2 import PasswordHasher, extract_parameters
from argon2.exceptions import InvalidHashError, VerificationError
from argon2.low_level import Type
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import (Boolean, Column, Float, ForeignKey, Integer, MetaData,
                        String, Table, Text, URL, create_engine, delete, func,
                        insert, select, update)
from sqlalchemy.exc import IntegrityError

COOKIE = 'aptitudeiq_session'
SESSION_SECONDS = 12 * 60 * 60
NOTICE = ('Questions, generated answers, login events and usage statistics are recorded '
          'and may be reviewed by the administrator. Do not submit confidential information.')
PH = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1, type=Type.ID)
metadata = MetaData()
users = Table('users', metadata,
    Column('id', Integer, primary_key=True),
    Column('username', String(40), nullable=False, unique=True),
    Column('password_hash', Text, nullable=False),
    Column('role', String(10), nullable=False),
    Column('active', Boolean, nullable=False, default=True),
    Column('created_at', Float, nullable=False))
sessions = Table('sessions', metadata,
    Column('token_hash', String(64), primary_key=True),
    Column('user_id', Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True),
    Column('expires_at', Float, nullable=False, index=True))
logins = Table('login_history', metadata,
    Column('id', Integer, primary_key=True),
    Column('user_id', Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True),
    Column('timestamp', Float, nullable=False, index=True),
    Column('success', Boolean, nullable=False))
activity = Table('activity_history', metadata,
    Column('id', Integer, primary_key=True),
    Column('user_id', Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True),
    Column('timestamp', Float, nullable=False, index=True),
    Column('question', Text, nullable=False),
    Column('answer', Text), Column('category', String(100)),
    Column('status', String(40), nullable=False),
    Column('score', Integer), Column('api_calls', Integer, nullable=False, default=0),
    Column('tokens', Integer, nullable=False, default=0), Column('latency', Float))


def username_key(value):
    value = value.strip().lower()
    if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{2,39}', value):
        raise HTTPException(422, 'Username must contain 3–40 letters, numbers, dots, underscores or hyphens.')
    return value


def password_ok(value):
    if not 12 <= len(value) <= 128:
        raise HTTPException(422, 'Password must be 12–128 characters.')


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def iso(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat() if stamp is not None else None


def public_user(row):
    return {'id': row['id'], 'username': row['username'], 'role': row['role'],
            'active': row['active'], 'created_at': iso(row['created_at'])}


def record(row):
    result = dict(row)
    result['timestamp'] = iso(result['timestamp'])
    return result


class AttemptLimiter:
    """Bounded, rolling in-process throttle for the existing single-worker deployment."""
    def __init__(self, clock=time.time):
        self.clock, self.lock, self.events = clock, threading.Lock(), {}

    def admit(self, *rules):
        now = self.clock()
        with self.lock:
            for key in list(self.events):
                keep = [t for t in self.events[key] if t > now - 900]
                if keep:
                    self.events[key] = keep
                else:
                    del self.events[key]
            for key, limit in rules:
                if len(self.events.get(key, [])) >= limit:
                    raise HTTPException(429, 'Too many authentication attempts. Try again later.',
                                        headers={'Retry-After': '900'})
            if len(self.events) + len(rules) > 4096:
                raise HTTPException(429, 'Authentication is temporarily busy.')
            for key, _ in rules:
                self.events.setdefault(key, []).append(now)


class Credentials(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=1, max_length=40)
    password: str = Field(min_length=1, max_length=128)


class Registration(Credentials):
    accept_activity_logging: bool = False


class AuthStore:
    def __init__(self, engine, admin_username, admin_password_hash, secure_cookie=False,
                 clock=time.time, retention_days=30):
        self.engine, self.clock, self.secure_cookie = engine, clock, secure_cookie
        self.retention_days = retention_days
        self.admin_username = username_key(admin_username)
        if extract_parameters(admin_password_hash).type is not Type.ID:
            raise ValueError('Administrator password hash must use Argon2id.')
        self.dummy_hash = PH.hash(secrets.token_urlsafe(32))
        self.limiter = AttemptLimiter(clock)
        metadata.create_all(engine)
        with engine.begin() as db:
            admins = db.execute(select(users).where(users.c.role == 'admin')).mappings().all()
            existing = db.execute(select(users).where(users.c.username == self.admin_username)).mappings().first()
            if any(a['username'] != self.admin_username for a in admins) or (existing and existing['role'] != 'admin'):
                raise ValueError('Administrator username conflicts with an existing account. Resolve it manually.')
            if not existing:
                db.execute(insert(users).values(username=self.admin_username, password_hash=admin_password_hash,
                           role='admin', active=True, created_at=clock()))
            elif existing['password_hash'] != admin_password_hash:
                db.execute(update(users).where(users.c.id == existing['id']).values(password_hash=admin_password_hash))
                db.execute(delete(sessions).where(sessions.c.user_id == existing['id']))

    def prune(self, db):
        now = self.clock()
        cutoff = now - self.retention_days * 86400
        db.execute(delete(sessions).where(sessions.c.expires_at <= now))
        db.execute(delete(logins).where(logins.c.timestamp < cutoff))
        db.execute(delete(activity).where(activity.c.timestamp < cutoff))

    def register(self, data, peer):
        name = username_key(data.username)
        password_ok(data.password)
        if not data.accept_activity_logging:
            raise HTTPException(422, 'Please acknowledge the activity logging notice.')
        self.limiter.admit(('register-global', 60), ('register:' + digest(peer), 5))
        if name == self.admin_username or name == 'admin':
            raise HTTPException(409, 'Username is unavailable.')
        try:
            with self.engine.begin() as db:
                self.prune(db)
                db.execute(insert(users).values(username=name, password_hash=PH.hash(data.password),
                           role='user', active=True, created_at=self.clock()))
        except IntegrityError as exc:
            raise HTTPException(409, 'Username is unavailable.') from exc
        return {'username': name, 'role': 'user'}

    def login(self, data, peer):
        name = username_key(data.username)
        self.limiter.admit(('login-global', 120), ('login-peer:' + digest(peer), 20), ('login-name:' + digest(name), 8))
        with self.engine.begin() as db:
            self.prune(db)
            row = db.execute(select(users).where(users.c.username == name)).mappings().first()
            try:
                valid = PH.verify(row['password_hash'] if row else self.dummy_hash, data.password)
            except (VerificationError, InvalidHashError):
                valid = False
            success = bool(row and valid and row['active'])
            if row:
                db.execute(insert(logins).values(user_id=row['id'], timestamp=self.clock(), success=success))
            if success:
                token = secrets.token_urlsafe(32)
                db.execute(insert(sessions).values(token_hash=digest(token), user_id=row['id'],
                           expires_at=self.clock() + SESSION_SECONDS))
                if row['role'] == 'user' and PH.check_needs_rehash(row['password_hash']):
                    db.execute(update(users).where(users.c.id == row['id']).values(password_hash=PH.hash(data.password)))
                return public_user(row), token
        raise HTTPException(401, 'Invalid username or password.')

    def current(self, request, admin=False):
        token = request.cookies.get(COOKIE, '')
        if not token or len(token) > 128:
            raise HTTPException(401, 'Please sign in.')
        with self.engine.connect() as db:
            row = db.execute(select(users).join(sessions, users.c.id == sessions.c.user_id).where(
                sessions.c.token_hash == digest(token), sessions.c.expires_at > self.clock(), users.c.active.is_(True)
            )).mappings().first()
        if not row:
            raise HTTPException(401, 'Session expired or invalid. Please sign in.')
        if admin and row['role'] != 'admin':
            raise HTTPException(403, 'Administrator access required.')
        return public_user(row)

    def logout(self, request):
        token = request.cookies.get(COOKIE, '')
        if token and len(token) <= 128:
            with self.engine.begin() as db:
                db.execute(delete(sessions).where(sessions.c.token_hash == digest(token)))

    def start_activity(self, user_id, question):
        with self.engine.begin() as db:
            self.prune(db)
            return db.execute(insert(activity).values(user_id=user_id, timestamp=self.clock(),
                question=question, status='started').returning(activity.c.id)).scalar_one()

    def finish_activity(self, event_id, result=None, api_calls=0, tokens=0, latency=None):
        fields = {'api_calls': max(0, int(api_calls)), 'tokens': max(0, int(tokens)), 'latency': latency,
                  'status': 'failed' if result is None else 'completed'}
        if result is not None:
            fields.update(answer=result['solution']['final_answer'], category=result['solution']['category'], score=result['score'])
        with self.engine.begin() as db:
            db.execute(update(activity).where(activity.c.id == event_id).values(**fields))

    def history(self, user_id=None, limit=50, offset=0):
        query = select(activity, users.c.username).join(users, users.c.id == activity.c.user_id)
        if user_id is not None:
            query = query.where(activity.c.user_id == user_id)
        with self.engine.begin() as db:
            self.prune(db)
            return [record(r) for r in db.execute(query.order_by(activity.c.id.desc()).limit(limit).offset(offset)).mappings()]

    def login_history(self, user_id=None, limit=50, offset=0):
        query = select(logins, users.c.username).join(users, users.c.id == logins.c.user_id)
        if user_id is not None:
            query = query.where(logins.c.user_id == user_id)
        with self.engine.begin() as db:
            self.prune(db)
            return [record(r) for r in db.execute(query.order_by(logins.c.id.desc()).limit(limit).offset(offset)).mappings()]

    def user_list(self, limit=50, offset=0):
        last_login = select(func.max(logins.c.timestamp)).where(logins.c.user_id == users.c.id, logins.c.success.is_(True)).scalar_subquery()
        count = select(func.count()).select_from(activity).where(activity.c.user_id == users.c.id, activity.c.status == 'completed').scalar_subquery()
        calls = select(func.coalesce(func.sum(activity.c.api_calls), 0)).where(activity.c.user_id == users.c.id).scalar_subquery()
        query = select(users.c.id, users.c.username, users.c.role, users.c.active, users.c.created_at,
                       last_login.label('last_login'), count.label('questions_solved'), calls.label('api_calls'))
        with self.engine.begin() as db:
            self.prune(db)
            return [{**public_user(r), 'last_login': iso(r['last_login']), 'questions_solved': r['questions_solved'],
                     'api_calls': r['api_calls']} for r in db.execute(query.order_by(users.c.id).limit(limit).offset(offset)).mappings()]


def create_store(public=False):
    """Only called when AUTH_ENABLED=true. Missing/invalid config stops startup."""
    url = URL.create('postgresql+psycopg', username=os.environ['DB_USER'], password=os.environ['DB_PASSWORD'],
                     host=os.environ.get('DB_HOST', 'localhost'), port=int(os.environ.get('DB_PORT', '5432')),
                     database=os.environ['DB_NAME'])
    engine = create_engine(url, pool_pre_ping=True, hide_parameters=True,
                           connect_args={'connect_timeout': 5})
    retention = int(os.environ.get('ACTIVITY_RETENTION_DAYS', '30'))
    if not 1 <= retention <= 365:
        raise ValueError('ACTIVITY_RETENTION_DAYS must be 1–365.')
    return AuthStore(engine, os.environ['ADMIN_USERNAME'], os.environ['ADMIN_PASSWORD_HASH'],
                     secure_cookie=public or os.environ.get('AUTH_SECURE_COOKIE', 'false').lower() == 'true',
                     retention_days=retention)


def auth_router(store):
    router = APIRouter(prefix='/api', tags=['Authentication and activity'])
    def peer(request):
        return request.client.host if request.client else 'unknown'

    def json_response(data, status=200):
        return JSONResponse(data, status_code=status, headers={'Cache-Control': 'no-store'})

    @router.get('/auth/notice')
    def notice():
        return json_response({'notice': NOTICE, 'retention_days': store.retention_days})

    @router.post('/auth/register', status_code=201)
    def register(data: Registration, request: Request):
        return json_response(store.register(data, peer(request)), 201)

    @router.post('/auth/login')
    def login(data: Credentials, request: Request):
        user, token = store.login(data, peer(request))
        store.logout(request)  # revoke the previous cookie if switching accounts
        response = json_response(user)
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=store.secure_cookie, samesite='strict', path='/')
        return response

    @router.post('/auth/logout')
    def logout(request: Request, data: dict):
        store.logout(request)
        response = json_response({'status': 'signed out'})
        response.delete_cookie(COOKIE, httponly=True, secure=store.secure_cookie, samesite='strict', path='/')
        return response

    @router.get('/auth/me')
    def me(request: Request):
        return json_response(store.current(request))

    @router.get('/history')
    def history(request: Request, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)):
        user = store.current(request)
        return json_response(store.history(user['id'], limit, offset))

    @router.get('/admin/users')
    def admin_users(request: Request, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)):
        store.current(request, admin=True)
        return json_response(store.user_list(limit, offset))

    @router.get('/admin/activity')
    def admin_activity(request: Request, user_id: int | None = None, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)):
        store.current(request, admin=True)
        return json_response(store.history(user_id, limit, offset))

    @router.get('/admin/logins')
    def admin_logins(request: Request, user_id: int | None = None, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)):
        store.current(request, admin=True)
        return json_response(store.login_history(user_id, limit, offset))

    return router
