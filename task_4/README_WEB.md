# AptitudeIQ — web UI upgrade

Extract the ZIP directly into the existing EverQuint/task_4 folder, allowing replacement of backend/math_engine.py and backend/groq_client.py. Preserve .env, test_cases.json, .venv and existing Streamlit files. This is an upgrade, not a standalone archive of the earlier backend.

## Windows CMD

```cmd
cd /d D:\Personnel\EverQuint\task_4
.venv\Scripts\activate
uv pip install --no-cache -r requirements-web.txt
python run_web.py
```

Open http://127.0.0.1:8000. Existing GROQ_API_KEY and GROQ_MODEL values in .env are used by the backend only. Optional dark theme is remembered by the browser. History is per browser page session and clears when refreshed. Usage is server-process scoped, latest provider headers, not live polling. Benchmark uses your existing test_cases.json; each case consumes API quota. It can be disabled by setting ENABLE_BENCHMARK=false.

## Offline tests

```cmd
uv pip install --no-cache httpx
python -m unittest tests.test_web
python -m tests.smoke_test
```

The legacy Streamlit launcher remains unchanged. No API key is shipped. The count normalization handles a limited set of redundant people-count phrases, not every wording; independent verification is template-based. The progress events represent real backend stages, not private chain-of-thought. Diagrams are based on independent solver output where available; other questions show supplied calculations. The verification score is evidence, not probability.

## Hosting

A single web service can serve both layers using `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` from task_4. Before enabling a public demo, add authentication or per-user rate limits and a persistent global quota cap; disable public benchmark runs and configure secrets through the host. The development server currently serializes requests, but this is not public-demo abuse protection. Do not expose API keys or commit .env. This patch has not been deployed.
