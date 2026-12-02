# Changelog

## [1.1.0] - 2026-12-02

### Added
- Username/password registration, login, logout and server-side session management.
- Argon2id password hashing, hashed session tokens and role-based administrator access.
- PostgreSQL-backed account, session, login-event and question-activity storage.
- Saved activity history and read-only administrator dashboard with usage statistics.
- Responsive authentication UI with light/dark themes and session-expiry handling.
- Separate local PostgreSQL and hosted Neon PostgreSQL configuration for Render.
- Ten isolated authentication regression tests.

### Changed
- Authentication remains opt-in for fresh installations; enabled through production environment settings.
- Protected solver and configuration endpoints when authentication is enabled.
- Configurable activity retention (30-day default; current hosted configuration uses 60 days).
- API version and deployment documentation updated to 1.1.0.

### Validation
- Authentication feature merge CI: 43 unit tests passed, 29 offline fixtures checked, configured Bandit scan and dependency audit passed, production Docker smoke test passed.
- Render deployment with hosted PostgreSQL reported live. Offline CI does not exercise the live database or inference service.

### Known limitations
- Admin dashboard is read-only; account disabling, deletion and password recovery are not implemented.
- Activity cleanup is operation-triggered; login events do not indicate live presence.
- Authentication throttling is process-local; quota ledger is SQLite-backed.
- AI answers may be incorrect or lack sufficient independent evidence.

## [1.0.0] - 2026-12-02

- Initial stable release: LangGraph/Groq aptitude solver, independent mathematical checks, evidence scoring, visual explanations, FastAPI web UI, Docker and GitHub Actions/GHCR/Render delivery.
