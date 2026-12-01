
# ==========================================
# AptitudeIQ - Base Image
# ==========================================
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LANGGRAPH_TELEMETRY_ENABLED=false \
    LANGCHAIN_TRACING_V2=false \
    LANGSMITH_TRACING=false

WORKDIR /app

# Upgrade vulnerable packaging dependencies
RUN python -m pip install --no-cache-dir --upgrade \
    "pip>=26.2" \
    "setuptools>=84.1.0"

# Install application dependencies
COPY requirements-web.txt ./

RUN python -m pip install --no-cache-dir \
    -r requirements-web.txt

# Create secure non-root application user
RUN groupadd --gid 10001 aptitude \
    && useradd --uid 10001 --gid aptitude \
       --create-home aptitude \
    && mkdir -p /app/.runtime \
    && chown aptitude:aptitude /app/.runtime

# Copy application source
COPY backend/ ./backend/
COPY web/ ./web/
COPY test_cases.json benchmark_extended.json ./
COPY agent_app_1.py ./

USER 10001:10001


# ==========================================
# AptitudeIQ - Testing and Security Stage
# ==========================================
FROM base AS test

USER root

COPY requirements-ci.txt ./

RUN python -m pip install --no-cache-dir \
    -r requirements-ci.txt

COPY tests/ ./tests/

USER 10001:10001

ENV PUBLIC_DEMO=false \
    ENABLE_BENCHMARK=true \
    QUOTA_DB_PATH=/tmp/aptitudeiq-test.sqlite3 \
    DEMO_SOLVES_PER_MINUTE=100

# Automated regression tests
RUN python -m unittest discover \
    -s tests -p 'test_*.py' -v

RUN python agent_app_1.py --self-test

# Static security analysis
RUN bandit -r backend -ll -ii

# Dependency vulnerability analysis
RUN pip-audit --strict \
    --cache-dir /tmp/pip-audit-cache \
    --progress-spinner off


# ==========================================
# AptitudeIQ - Production Runtime
# ==========================================
FROM base AS runtime

ENV PUBLIC_DEMO=true \
    ENABLE_BENCHMARK=false \
    PORT=8000 \
    QUOTA_DB_PATH=/app/.runtime/limits.sqlite3

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
    --start-period=30s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health',timeout=3).close()"

CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1 --no-proxy-headers --no-access-log"]
