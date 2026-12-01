# AptitudeIQ 0.5 — deployment readiness

Overlay this ZIP at the **EverQuint repository root**, not inside task_4. This merged archive is based on the supplied task_4 source. It contains the existing benchmark datasets and merged .gitignore, but excludes the real .env and cache files. Extract over the existing repository without deleting your .env or virtual environment.

## Local verification (Windows Command Prompt)

From task_4, with the existing venv active:

```
uv pip install --no-cache -r requirements-web.txt -r requirements-ci.txt
set QUOTA_DB_PATH=%TEMP%\aptitudeiq-ci-%RANDOM%.sqlite3
set PUBLIC_DEMO=false
set ENABLE_BENCHMARK=true
set DEMO_SOLVES_PER_MINUTE=100
python -m unittest discover -s tests -p "test_*.py" -v
python agent_app_1.py --self-test
bandit -r backend -ll -ii
pip-audit --strict
set QUOTA_DB_PATH=
set DEMO_SOLVES_PER_MINUTE=
set ENABLE_BENCHMARK=
set PUBLIC_DEMO=
```

Use an otherwise empty development venv for dependency audits; Docker's test stage is a cleaner audit environment. Bandit gate is medium-or-higher severity and confidence, not a comprehensive security audit. No actual Groq calls in the offline tests. Check errors before merging; do not disable gates to make a failing build green.

The merged .gitignore already includes `.runtime/` and `*.sqlite3*`; keep `.env`, `.env.*` (except safe examples), `.venv/`, and `__pycache__/` ignored. Never stage a real key. `deploy.env.example` is safe to commit as provided.

## Public settings

`PUBLIC_DEMO=true` disables the benchmark endpoint and interactive API docs regardless of ENABLE_BENCHMARK. The dashboard distinguishes the rolling application budget from Groq headers (last response only). Default global budget: 100 attempted calls per rolling 24h, 10 per minute, and 3 solve admissions per peer per minute. The ledger counts each attempted provider call before network I/O, even failed calls and repairs. Provider 429 cooldown is respected. Existing graph bounds work to at most 3 upstream calls per solve. Only one operation runs at a time. Requests are bounded to 32 KiB and 2000 question characters / 500 hint characters. The CSP permits inline CSS required by diagrams, not inline JS; public demo cannot be framed by other sites. Same-origin checks are not authentication; direct clients can still call the API. A dedicated Groq project/key on a non-billed/free account is necessary to avoid unexpected charges; the app has no way to establish billing status. Provider token limits remain enforced by Groq; local hard cap is on calls, not tokens. Current SQL ledger stores hashed connection peer identifiers and timestamps, not questions or API keys. IP hashes are pseudonymous; they are not anonymous.

The Docker command deliberately disables proxy headers. Behind Render's proxy, visitors may share a single rate limit. Do not trust arbitrary forwarded headers; configure verified trusted ingress/proxy information before enabling per-visitor identification. The global limit still holds while the ledger exists. Free Render disks are ephemeral; the ledger can reset on redeploy/restart. A true cross-restart global cap requires durable shared storage. For local Docker, mount a named volume or suitable writable path to /app/.runtime. Run one worker/instance only; do not scale without distributed concurrency control and storage. Use provider-level quotas as the final guard. No guarantee of free or unlimited operation.

## Docker (run in task_4)

```
docker build --target test -t aptitudeiq:test .
docker build --target runtime -t aptitudeiq:local .
docker run --rm --name aptitudeiq -p 127.0.0.1:8001:8000 --env-file .env -e PUBLIC_DEMO=true -e ENABLE_BENCHMARK=false -v aptitudeiq-quota:/app/.runtime aptitudeiq:local
```

Docker runtime uses Python 3.11 slim (latest patch in tag), single worker, non-root UID 10001. It does not install Streamlit or copy models, .env, or venv. Avoid setting a conflicting PORT or QUOTA_DB_PATH in your .env; remove local database override or set it to /app/.runtime/limits.sqlite3. Docker test stage includes mock tests, Bandit and dependency audit. It is not the deployed image. Check http://127.0.0.1:8001/health, /, /api/config; /docs should be 404, POST /api/benchmark should be 403. Stop with Ctrl+C or docker stop aptitudeiq.

## CI / future Render deployment

Workflow must be in EverQuint/.github/workflows/aptitudeiq-ci.yml. Runs on changes to task_4 or itself and manually. Read-only permissions, no Groq secrets, offline tests, Bandit and pip-audit, runtime build, container health/public-mode checks. It builds but does not push an image or auto-deploy. Merge only after passing checks. Render can build from the main branch using root directory task_4, Dockerfile ./Dockerfile, health path /health, PUBLIC_DEMO=true and the real key configured in Render environment variables; use a non-billed demo project. Do not enable auto-deploy until CI passes. Free instance limitations apply. Portfolio should open a link to the live app rather than iframe it under current CSP.

Validation in the packaging environment: 21 standalone tests passed, syntax checks passed. Docker, full LangGraph integration, actual CI, live Groq, Bandit and pip-audit were not run there. Requirements are version ranges, not a fully locked dependency graph. Validate in your environment before hosting.
