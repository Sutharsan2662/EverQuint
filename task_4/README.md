# AptitudeIQ — v1.1.0

**Reason with clarity — an agentic AI aptitude tutor with independent mathematical checks.**

[![CI/CD](https://github.com/Sutharsan2662/EverQuint/actions/workflows/aptitudeiq-ci.yml/badge.svg?branch=main)](https://github.com/Sutharsan2662/EverQuint/actions/workflows/aptitudeiq-ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-233B42)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

[Source code](https://github.com/Sutharsan2662/EverQuint/tree/main/task_4) · [GHCR package](https://github.com/Sutharsan2662/EverQuint/pkgs/container/aptitudeiq) · [CI/CD runs](https://github.com/Sutharsan2662/EverQuint/actions/workflows/aptitudeiq-ci.yml)

[Changelog](CHANGELOG.md) · [Authentication setup](AUTH_SETUP.md) · [Authentication UI](AUTH_UI_SETUP.md)

## Overview

AptitudeIQ combines LLM-generated worked solutions with deterministic mathematics, independent problem formulation and evidence-based evaluation. It explains how an answer was obtained, identifies disagreements and distinguishes checked results from answers that lack sufficient verification.

Originally a Streamlit-based solver, the project evolved into a modular FastAPI application with a browser frontend, LangGraph orchestration, containerized delivery and automated deployment. Inference runs through Groq, without requiring a large local language model.

## Features

- **Custom aptitude questions:** Quantitative, logical and verbal reasoning, with optional hints.
- **Worked solutions:** Final answers, formulas, assumptions, step navigation and streamed progress.
- **Independent verification:** Deterministic templates or a blind LLM formulation executed through bounded Python/SymPy tools in deep verification mode.
- **Evidence-based repair:** Five weighted checks, explicit verification outcomes and an optional bounded correction attempt.
- **Visual explanations:** Specialized diagrams for selected sets, speed, time-and-work and profit questions; generic bars, sequences, flows or calculation fallback for other questions.
- **Evaluation and usage:** Local benchmark mode, session history, latency, API calls, tokens and quota information.
- **Optional accounts:** Username/password registration, Argon2id password hashes, 12-hour server-side sessions and role-based access.
- **Saved activity and administration:** PostgreSQL-backed question/answer summaries, login events and read-only administrative views, with configurable retention and registration notice.
- **Public-demo controls:** Server-side credentials, input limits, throttling and disabled public benchmarking/API documentation.

## Architecture

```mermaid
flowchart TD
    UI[Browser frontend] --> API[FastAPI / NDJSON streaming]
    API --> Guard[Request and quota guards]
    Guard --> Solve[LangGraph: solve with Groq]
    Solve --> Match{Supported deterministic template?}
    Match -->|Yes| Compute[Independent computation]
    Match -->|No, deep verification| Blind[Blind Groq formulation]
    Blind --> Compute
    Match -->|No, fast mode| Eval[Evaluate available evidence]
    Compute --> Eval
    Eval --> Repair{Failed checks and repair available?}
    Repair -->|Yes, at most once| Solve
    Repair -->|No| Best[Return best candidate and evidence]
    Best --> UI
```

### Reasoning and verification

1. **Solve:** Groq returns a structured solution validated by Pydantic.
2. **Check independently:** Supported exact templates are solved locally. Otherwise, in deep verification mode, a separate request receives only the original question, formulates a mathematical plan, and local tools attempt to compute the required quantities.
3. **Evaluate:** Compare the final answer, source grounding, method, calculations and units. Unsupported evidence is reported as unverified.
4. **Repair:** If a check fails and repair is enabled, request one revised solution using the failure details. Reuse existing independent evidence and retain the best candidate.

Both model formulations can share interpretation errors. Independent mathematical computation is a cross-check, not a proof of correctness for every question.

### Evidence scoring

| Check | Weight |
| --- | ---: |
| Independent answer agreement | 30 |
| Input grounding | 15 |
| Method corroboration | 20 |
| Mathematical evidence | 25 |
| Output units and consistency | 10 |
| **Total** | **100** |

Only passed checks contribute to the score. This is an evidence score, **not a probability of correctness**. Different valid methods may not produce an exact method match. Statuses include `Answer independently checked`, `Needs review` and `Not independently verified`.

### Example

> A can complete a task in 10 days and B in 15 days. How long will they take together?

The combined work rate is `1/10 + 1/15 = 1/6` of the task per day, so they require **6 days**, assuming constant independent work rates. For this supported template, the application computes the answer locally and can illustrate individual and combined rates.

## Technology stack

| Layer | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript, SVG |
| Backend | Python 3.11, FastAPI, Uvicorn |
| Orchestration | LangGraph |
| Inference | Groq API, default `openai/gpt-oss-120b` |
| Validation | Pydantic |
| Mathematical computation | Python fractions, SymPy |
| Authentication | Argon2id, opaque session cookies, role-based access |
| Accounts and activity | PostgreSQL, SQLAlchemy, Psycopg; Neon in production |
| Quota persistence | SQLite |
| Tests and security | unittest, Bandit, pip-audit |
| Container | Multi-stage Docker, Linux AMD64 |
| CI/CD | GitHub Actions, GHCR, Render deploy hook |
| Hosting | Render image-backed web service |

## Project structure

```text
EverQuint/
├── .github/workflows/aptitudeiq-ci.yml
└── task_4/
    ├── backend/
    │   ├── auth.py              # Accounts, sessions and activity
    │   ├── main.py              # FastAPI endpoints and streaming
    │   ├── agent.py             # LangGraph orchestration
    │   ├── config.py            # Runtime configuration
    │   ├── groq_client.py       # Inference and prompts
    │   ├── schemas.py           # Structured response validation
    │   ├── math_engine.py       # Deterministic solvers
    │   ├── math_tools.py        # Bounded mathematical tools
    │   ├── semantic_verifier.py # Independent formulation and evidence
    │   ├── verifier.py         # Verification helpers
    │   ├── evaluation.py       # Benchmark execution
    │   └── security.py         # Request guards and quota ledger
    ├── web/                    # Browser frontend
    ├── tests/                  # Offline tests
    ├── test_cases.json
    ├── benchmark_extended.json
    ├── agent_app_1.py           # Compatibility launcher / self-test
    ├── requirements-web.txt
    ├── requirements-ci.txt
    ├── .env.example
    ├── .dockerignore
    ├── Dockerfile
    └── README.md
```

## Local setup

Prerequisites: Python 3.11, [uv](https://docs.astral.sh/uv/) or equivalent, and a [Groq API key](https://console.groq.com/keys) for live inference. Docker Desktop is optional.

### Windows Command Prompt

```cmd
git clone https://github.com/Sutharsan2662/EverQuint.git
cd EverQuint\task_4
uv venv --python 3.11.15
.venv\Scripts\activate.bat
uv pip install -r requirements-web.txt
copy .env.example .env
```

Edit `.env` locally and set `GROQ_API_KEY` to your own key. Never commit the file.

```cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Local API documentation is at <http://127.0.0.1:8000/docs> when public-demo mode is disabled.

### Docker

From `task_4`, with a configured `.env`:

```cmd
docker pull ghcr.io/sutharsan2662/aptitudeiq:latest
docker run --rm --name aptitudeiq -p 127.0.0.1:8000:8000 --env-file .env ghcr.io/sutharsan2662/aptitudeiq:latest
```

Alternatively build from source:

```cmd
docker build --platform linux/amd64 --target runtime -t aptitudeiq:local .
docker run --rm --name aptitudeiq -p 127.0.0.1:8000:8000 --env-file .env aptitudeiq:local
```

`latest` tracks current production; CI also publishes commit-specific `sha-<full-commit-sha>` tags. The supplied environment variables override image defaults.

### Optional authentication

For local development, create a PostgreSQL database and role with table-creation privileges, configure `DB_*` in `.env`, and run `python setup_admin.py`. Enable `AUTH_ENABLED=true` and use `AUTH_SECURE_COOKIE=false` only for localhost HTTP. For Docker on Windows, use `host.docker.internal` rather than `localhost` for a host database and configure PostgreSQL to permit the container connection privately. See [authentication setup](AUTH_SETUP.md) for production settings. Authentication disabled remains the default for a fresh install and offline solver tests.

### Environment variables

| Variable | Purpose | Default / intended value |
| --- | --- | --- |
| `GROQ_API_KEY` | Live inference authentication | Required; secret |
| `GROQ_MODEL` | Model | `openai/gpt-oss-120b` |
| `PUBLIC_DEMO` | Restrict public features | Local `false`, production `true` |
| `ENABLE_BENCHMARK` | Benchmark in non-public mode | Local `true`, production `false` |
| `DEMO_DAILY_CALLS` | Rolling 24-hour call budget | `100` |
| `DEMO_CALLS_PER_MINUTE` | Rolling minute call budget | `10` |
| `DEMO_SOLVES_PER_MINUTE` | Client-address request limit | `3` |
| `QUOTA_DB_PATH` | SQLite ledger location | `.runtime/limits.sqlite3` in project |
| `PORT` | Container listening port | `8000` |
| `AUTH_ENABLED` | Enable accounts and protected solver | `false` by default; `true` for authenticated deployment |
| `AUTH_SECURE_COOKIE` | HTTPS-only session cookie | `true` in production |
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | PostgreSQL connection fields | Separate development and production values; password is secret |
| `PGSSLMODE`, `PGCHANNELBINDING` | PostgreSQL transport settings | `require` for the configured Neon deployment |
| `ADMIN_USERNAME`, `ADMIN_PASSWORD_HASH` | Fixed administrator identity and Argon2id hash | Configure privately |
| `ACTIVITY_RETENTION_DAYS` | Login and question activity retention | Default `30`; production configured for `60`; allowed 1–365 |

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Browser application |
| GET | `/health` | Basic process health |
| GET | `/api/config` | Model, examples and usage/budget configuration |
| POST | `/api/solve` | Stream progress and results (NDJSON) |
| POST | `/api/benchmark` | Stream benchmark results; disabled publicly |
| GET | `/api/auth/notice`, `/api/auth/me` | Activity notice and current account |
| POST | `/api/auth/register`, `/api/auth/login`, `/api/auth/logout` | Account registration and session management |
| GET | `/api/history` | Current account's saved activity |
| GET | `/api/admin/users`, `/api/admin/activity`, `/api/admin/logins` | Administrator-only read views |

Authentication endpoints are available only when enabled; protected solver/config requests require a session in that mode.

Example JSON request to `/api/solve`:

```json
{
  "question": "A can complete a task in 10 days and B in 15 days. How long will they take together?",
  "hint": "",
  "verified": true,
  "repair": true
}
```

`/health` checks process availability, not live Groq inference.

## Testing and evaluation

Authentication feature merge CI validation ([run 46831643901](https://github.com/Sutharsan2662/EverQuint/actions/runs/46831643901)):

| Check | Result |
| --- | --- |
| Automated unit tests | 43/43 passed |
| Offline benchmark fixtures checked | 29 |
| Bandit configured scan | 1,400 backend lines; no reported issues with `-ll -ii` |
| Python dependency audit | Passed after packaging dependency upgrades |
| Production container smoke tests | Passed |

The 29 fixtures are **not a claim of 29 successful live LLM answers**. Offline smoke tests check fixture loading, supported deterministic answers and mocked solver behavior. Bandit flags restrict reporting to medium-or-higher severity and confidence; passing scans do not guarantee absence of vulnerabilities.

Run locally from `task_4`:

```cmd
uv pip install -r requirements-ci.txt
python -m unittest discover -s tests -p "test_*.py" -v
python agent_app_1.py --self-test
bandit -r backend -ll -ii
pip-audit --strict
```

Or run the Docker test stage used by CI:

```cmd
docker build --target test -t aptitudeiq:test .
```

Run solver regression tests with `AUTH_ENABLED=false` in the process environment (without editing the real `.env`). The ten dedicated authentication tests use isolated SQLite, not production PostgreSQL. Offline tests require no Groq key. Live benchmarks require an API key and consume quota. They report answer match, first-pass match, latency, API calls, tokens, retries and evidence scores. Public benchmarking is disabled.

## Security and resource management

- Validated requests and model responses; bounded input sizes and mathematical evaluation.
- Argon2id password hashing, hashed opaque session tokens, HttpOnly/SameSite cookies and HTTPS-only cookies in public mode. Server-side role enforcement; authentication throttling is process-local.
- Server-side API credentials; `.env` files excluded from Docker context and not to be committed.
- SQLite-backed rolling call budgets and client-address throttling; one active operation per process.
- At most one primary-solution repair, with optional independent formulation.
- Public mode disables benchmark, Swagger UI, ReDoc and OpenAPI endpoints.
- Production container runs as non-root UID 10001.
- Bandit and dependency audit checks gate publishing and deployment.

## CI/CD and deployment

```mermaid
flowchart LR
    Dev[Feature branch] --> PR[Pull request]
    PR --> CI[CI checks]
    CI -->|Pass and merge| Main[Main branch]
    Main --> Verify[Tests, scans, image build and smoke tests]
    Verify -->|Pass| GHCR[Publish tested image to GHCR]
    Verify -->|Fail| Stop[Stop release]
    GHCR --> Hook[Render deploy hook]
    Hook --> Render[Pull commit-specific image]
    Render --> Health[Health check /health]
```

GitHub Actions builds the test image and runs offline regression and security checks. It then builds and smoke-tests the non-root production image, checking `/health`, the homepage, disabled public benchmarks/docs and container UID.

Successful production-branch runs publish the tested image to `ghcr.io/sutharsan2662/aptitudeiq` with `latest` and commit-specific tags, then request Render deployment using the commit-specific tag. The built-in GitHub token authenticates registry publishing; `RENDER_DEPLOY_HOOK` is an Actions secret. A successful hook request is distinct from a successful Render startup and health check.

For a new Render image-backed web service, use the public GHCR image, set `/health` as the health check, leave the Docker command at its default, and configure the production environment variables. Keep the Groq key in Render's environment settings. The authenticated deployment uses separate Neon PostgreSQL credentials, `AUTH_ENABLED=true`, HTTPS cookies and encrypted database transport. See [AUTH_SETUP.md](AUTH_SETUP.md) and [deploy.env.example](deploy.env.example). No local database is exposed to the internet.

## Known limitations

- LLMs can make mistakes, and both formulations can share interpretation errors. Verification may abstain for unsupported problems.
- Specialized diagrams cover selected question templates; other problems may use generic model-derived visuals or calculation/solution-path fallback.
- Groq availability, latency and rate limits affect inference.
- Free Render services can spin down; ephemeral storage can reset the SQLite quota ledger. It is not durable cross-instance quota enforcement. Provider limits still apply.
- Activity cleanup is triggered by database operations, not a scheduled deletion job. Account deletion, password recovery and account disabling are not implemented. Login events are not live presence indicators.
- The deployment is a portfolio demo rather than a high-traffic assessment system.

## Author

Developed by [Sutharsan](https://github.com/Sutharsan2662) as an applied AI engineering project spanning agent orchestration, verification, web APIs, security testing, containerization and deployment automation.
