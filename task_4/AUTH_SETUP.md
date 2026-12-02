# AptitudeIQ authentication backend — v1.1.0 development

This is a **local-development update** based on the v1.0.0 FastAPI application. It is not a production release. Existing solver, visualizations, Groq quota protection, Dockerfile and CI/CD are retained. Authentication is opt-in; without `AUTH_ENABLED=true`, v1.0.0 API behavior remains available. With authentication enabled, `/api/config` and `/api/solve` require a valid session, while the benchmark is admin-only (and still forbidden in public mode).

## Files

Copy the included `task_4` folder's contents into the existing `task_4` directory. The archive includes `backend/main.py`, new `backend/auth.py`, `requirements-web.txt`, `.env.example`, `setup_admin.py`, `tests/test_auth.py`, and this guide. It does **not** contain your real `.env`, virtual environment, or database. Do not overwrite your real `.env`.

## Setup (Windows CMD)

```cmd
cd /d D:\Personnel\EverQuint\task_4
uv pip install -r requirements-web.txt -r requirements-ci.txt
python setup_admin.py
```

The admin script prompts for a username and a password (12–128 characters), stores only the password hash in `.env`, and does not show the entered password. Re-running with the same admin username rotates the password and revokes existing admin sessions on restart. The username is fixed; public registration can only create a normal user.

Preserve your current database and Groq environment variables. Add or update these lines in your existing `.env`:

```env
AUTH_ENABLED=true
AUTH_SECURE_COOKIE=false
PUBLIC_DEMO=false
ENABLE_BENCHMARK=false
ACTIVITY_RETENTION_DAYS=30
```

Keep your existing `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `ADMIN_USERNAME`, and `ADMIN_PASSWORD_HASH`. `AUTH_SECURE_COOKIE=false` is for HTTP on localhost only. Start the app locally:

```cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Tables are created automatically in the `aptitudeiq` database: `users`, `sessions`, `login_history`, `activity_history`.

## Test via Swagger UI

Open http://127.0.0.1:8000/docs. Expand an endpoint, click **Try it out**, enter a JSON request, then **Execute**. The browser stores the session cookie automatically. Use the same browser and hostname for all requests. Do not enter your real admin credentials in an example or screenshot.

1. `GET /api/auth/notice` — privacy notice and retention.
2. `POST /api/auth/register` — create a test user, replacing the example password with your own unique test password:

```json
{"username":"learner01","password":"replace-with-a-unique-test-password","accept_activity_logging":true}
```

3. `POST /api/auth/login` — login with the new user's username and password.
4. `GET /api/auth/me` — confirm role `user`.
5. `GET /api/admin/users` — must return 403 for a regular user.
6. `POST /api/solve` — submit a normal aptitude question (uses your Groq quota). Example:

```json
{"question":"A can complete a task in 10 days and B in 15 days. How long will they take together?","hint":"","repair":true,"verified":true}
```

7. `GET /api/history` — shows your saved question, final answer, score, API calls, tokens and latency.
8. `POST /api/auth/logout` with body `{}` — invalidates the session.
9. `POST /api/auth/login` — login using the configured admin account.
10. `GET /api/admin/users`, `GET /api/admin/logins`, `GET /api/admin/activity` — inspect accounts and recorded activity. Optionally pass `user_id` to the latter two. All results are paginated.
11. Logout again.

The frontend is unchanged in this backend phase. The existing solver page can be used after signing in through Swagger on the same origin, but it has no integrated login/logout screen or admin dashboard yet. Current `web/app.js` uses same-origin requests, so the cookie accompanies them automatically. The old in-browser History screen is still session-local.

## Regression tests

The 10 new auth tests run against a temporary SQLite database, not your real PostgreSQL. They do not require a Groq API key.

```cmd
python -m unittest discover -s tests -p "test_auth.py" -v
```

To run the existing offline regression tests without requiring a live DB/login, stop the local server and temporarily override the environment variable in CMD:

```cmd
set AUTH_ENABLED=false
python -m unittest discover -s tests -p "test_*.py" -v
python agent_app_1.py --self-test
set AUTH_ENABLED=
```

This does not edit `.env`. The new auth tests instantiate their own isolated store even when the global flag is off. The existing 33 tests should run as before; the new 10 tests increase the expected total to 43. Run the complete suite locally to confirm.

## Limitations and privacy

- Login/registration throttling is process-local and resets on restart. It is appropriate for this single-process local experiment, not a distributed production security guarantee.
- Questions and final answers (not passwords or raw session tokens) are stored and visible to the administrator. The registration notice explains this; no email is required. Retention defaults to 30 days and expired activity is pruned on subsequent database activity, not by a scheduled background job. Accounts are not automatically deleted.
- User history includes accepted solve attempts and outcomes; requests rejected before solver admission are not recorded. Known-account successful and failed login attempts are logged. Login history does not imply live presence. Counts reflect retained records.
- The current API quota ledger remains SQLite; the original global provider budget and visitor limit are retained, with a separate per-account admission limit added. Public multi-instance deployment would need additional quota and authentication hardening.
- This is not a production-ready login system. A real public deployment needs HTTPS, durable reachable PostgreSQL, production rate limiting, a data deletion/account recovery process, and end-to-end security testing.
- Render cannot access your laptop's `localhost` PostgreSQL. Keep this on the feature branch and do not merge it into the auto-deploying main branch until the database hosting decision and production tests are resolved. Do not expose local PostgreSQL directly to the public internet.
- Never commit the real `.env`, password hashes, database credentials, or local test data. No actual PostgreSQL server was accessible in the authoring environment; the included tests use SQLite. Verify the real DB integration locally before proceeding.
