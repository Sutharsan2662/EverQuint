# AptitudeIQ v1.1.0 — Authentication UI

The authentication frontend is included in the repository and production Docker image. It uses the existing authentication APIs and does not require separate frontend deployment.

## Run locally (Windows CMD)

1. Stop Uvicorn with Ctrl+C if running.
2. Use the v1.1.0 source and follow [AUTH_SETUP.md](AUTH_SETUP.md) for PostgreSQL and admin configuration.
3. Keep `AUTH_ENABLED=true`, `AUTH_SECURE_COOKIE=false`, `PUBLIC_DEMO=false`, `ENABLE_BENCHMARK=false`, your existing `DB_*` variables, `ADMIN_USERNAME`, `ADMIN_PASSWORD_HASH`, and Groq configuration in `.env`.
4. From `task_4`, run `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`.
5. Open `http://127.0.0.1:8000/` and hard-refresh (Ctrl+F5). A valid existing session from Swagger may take you directly into the workspace; sign out to view the login screen.

## Acceptance checks

- User: create an account with a unique 3–40 character username, password of 12–128 characters, and explicit activity-logging acknowledgement; then sign in.
- Submit a question and check History > Saved activity. Stored records contain summaries, not full worked solution steps. The session view retains full worked solutions until logout/reload; clearing it does not delete the server's activity record.
- Refresh the page; login should persist until session expiry. Sign out and check that the login screen returns.
- Administrator: use the preconfigured username and password, without registering. Review Users, Questions, and Logins; use View to filter activity by user. The server determines role, not the login tab. The administrator can also use the solver.
- A regular user must not see the Admin navigation option, and direct requests to `/api/admin/users` must return 403. After logout, protected APIs must return 401.
- Check light/dark themes and mobile viewport.
- For authentication disabled, the original solver remains available. No registration or admin navigation appears.

## Verification status

JavaScript syntax checks passed. The authentication feature merge passed 43 offline unit tests including ten authentication tests against isolated SQLite, plus container smoke tests. Local browser integration was reported working; verify production browser interactions separately.

## Deployment boundary

The Render deployment uses a separate hosted PostgreSQL database and HTTPS session cookies. See [AUTH_SETUP.md](AUTH_SETUP.md). Never expose the local database directly to the Internet or commit `.env` or password hashes. The existing admin APIs are read-only: the UI does not implement disabling accounts or password reset.
