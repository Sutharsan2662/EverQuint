# AptitudeIQ — modular Streamlit prototype

Copy these files into the existing `EverQuint/task_4` directory. Keep your existing `.env`, `.env.example`, `.gitignore`, virtual environment and `test_cases.json`. No secrets are included. On Windows, the original `Requirements.txt` differs from `requirements.txt` only in case; rename the tracked file through a temporary name before replacing it.

From `task_4` in your activated environment:

```cmd
uv pip install --no-cache -r requirements.txt
python agent_app_1.py --self-test
python -m streamlit run agent_app_1.py
```

The backend does not import Streamlit. The frontend calls the backend directly; a separate FastAPI HTTP server is not yet introduced. Groq requests use the REST API, not the SDK. Verification is limited to supported deterministic templates and arithmetic evidence. Usage and history are session scoped. Do not expose the demo publicly until server-side quotas and abuse protection are implemented.
