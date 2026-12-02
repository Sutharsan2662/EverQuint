"""FastAPI transport for the existing reasoning engine and browser client."""
import os
import json
import queue
import threading
import time
from dataclasses import asdict
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from .config import BASE_DIR, MODEL, EXAMPLES, MAX_QUESTION, MAX_HINT
from .agent import ReasoningAgent
from .groq_client import GroqClient, Usage, ProviderError
from .evaluation import load_benchmark, run_benchmark
from .security import create_ledger, LimitExceeded, RequestGuard

public = os.getenv("PUBLIC_DEMO", "false").lower() == "true"
app = FastAPI(title="AptitudeIQ", version="1.1.0-dev", docs_url=None if public else "/docs", redoc_url=None if public else "/redoc", openapi_url=None if public else "/openapi.json")
app.add_middleware(RequestGuard)
ledger = create_ledger()
web = BASE_DIR / "web"
app.mount("/assets", StaticFiles(directory=web), name="assets")
usage = Usage()
# Serialize operations against the shared provider counter, in this process only.
operation = threading.Lock()
benchmark_enabled = not public and os.getenv("ENABLE_BENCHMARK", "true").lower() == "true"

auth_store = None
if os.getenv("AUTH_ENABLED", "false").lower() == "true":
    from .auth import auth_router, create_store
    auth_store = create_store(public=public)
    app.include_router(auth_router(auth_store))

    @app.exception_handler(RequestValidationError)
    async def redact_auth_validation(request: Request, exc: RequestValidationError):
        if request.url.path.startswith('/api/auth/'):
            return JSONResponse({'detail': 'Invalid authentication request.'}, status_code=422,
                                headers={'Cache-Control': 'no-store'})
        return await request_validation_exception_handler(request, exc)


def authenticated(request: Request, admin=False):
    return auth_store.current(request, admin=admin) if auth_store is not None else None


class SolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    hint: str = Field(default="", max_length=MAX_HINT)
    repair: bool = True
    verified: bool = True

class BenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repair: bool = False
    verified: bool = True


def usage_snapshot():
    return {"requests": usage.requests, "tokens": usage.tokens, "headers": dict(usage.headers), "budget": ledger.snapshot()}


def make_agent():
    return ReasoningAgent(GroqClient(os.getenv("GROQ_API_KEY", "").strip(), guard=ledger))


def result_dict(r):
    return {"question": r.question, "solution": r.solution.model_dump(),
            "checks": [asdict(c) for c in r.checks], "independent": asdict(r.independent) if r.independent else None,
            "score": r.score, "status": r.status, "latency": r.latency, "requests": r.requests,
            "tokens": r.tokens, "retries": r.retries, "history": r.history}


def stream_operation(worker, request, user=None):
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "The engine is busy. Try again after the current task finishes.")
    try:
        ledger.admit_visitor(request.client.host if request.client else 'unknown')
        if user is not None:
            ledger.admit_visitor('account:' + str(user['id']))
    except LimitExceeded as exc:
        operation.release()
        raise HTTPException(429, str(exc), headers={'Retry-After': str(exc.seconds)}) from exc
    except Exception:
        operation.release()
        raise
    events = queue.Queue()
    def emit(kind, **data):
        events.put({"type": kind, **data})
    def run():
        try:
            worker(emit)
        except ProviderError as exc:
            emit("error", message=str(exc))
        except (ValueError, OSError):
            emit("error", message="Invalid request or server configuration. Check the server logs.")
        except Exception:
            emit("error", message="Unexpected server error. Check the server logs.")
            import logging
            logging.exception("Operation failed")
        finally:
            try:
                emit("usage", usage=usage_snapshot())
            finally:
                events.put(None)
                operation.release()
    threading.Thread(target=run, daemon=True).start()
    def iterator():
        while True:
            item = events.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"
    return StreamingResponse(iterator(), media_type="application/x-ndjson", headers={"Cache-Control":"no-store", "X-Accel-Buffering":"no"})

@app.get("/")
def index():
    return FileResponse(web / "index.html", headers={"Cache-Control":"no-cache"})

@app.get("/api/config")
def config(request: Request):
    authenticated(request)
    try:
        count = len(load_benchmark()) if benchmark_enabled else 0
    except (OSError, ValueError):
        count = 0
    return JSONResponse({"model": MODEL, "configured": bool(os.getenv("GROQ_API_KEY", "").strip()), "examples": EXAMPLES,
            "benchmark_count": count, "benchmark_enabled": benchmark_enabled, "usage": usage_snapshot()}, headers={"Cache-Control":"no-store"})

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/api/solve")
def solve(data: SolveRequest, request: Request):
    user = authenticated(request)
    if not data.question.strip():
        raise HTTPException(422, "Enter a non-empty question.")
    def work(emit):
        event_id = auth_store.start_activity(user['id'], data.question) if user is not None else None
        start, calls, tokens = time.perf_counter(), usage.requests, usage.tokens
        payload = None
        try:
            result = make_agent().solve(data.question, [data.hint.strip()] if data.hint.strip() else [], usage,
                                       retry=data.repair, verified=data.verified, progress=lambda label,n: emit("progress", label=label, percent=n))
            payload = result_dict(result)
        finally:
            if event_id is not None:
                auth_store.finish_activity(event_id, payload, usage.requests-calls, usage.tokens-tokens,
                                           time.perf_counter()-start)
        emit("result", result=payload)
    return stream_operation(work, request, user)

@app.post("/api/benchmark")
def benchmark(data: BenchmarkRequest, request: Request):
    if not benchmark_enabled:
        raise HTTPException(403, "Benchmarking is disabled on this server.")
    user = authenticated(request, admin=True)
    def work(emit):
        cases = load_benchmark()
        rows, error = run_benchmark(make_agent(), cases, usage, repair=data.repair, verified=data.verified,
            progress=lambda n,total: emit("progress", label=f"Evaluating {n+1} of {total}", percent=100*n/total))
        emit("benchmark", rows=rows, error=error, total=len(cases))
    return stream_operation(work, request, user)
