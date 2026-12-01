# AptitudeIQ — mathematical evidence upgrade

Apply after the modular, web and general solver updates. Copy contents into task_4. The patch does not replace the web UI, .env, existing test_cases.json, or virtual environment.

```cmd
uv pip install --no-cache -r requirements-web.txt
python -m unittest tests.test_web tests.test_general_solver tests.test_math_tools -v
python agent_app_1.py --self-test
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The existing Groq call supplies structured calculation claims and optional small linear systems. A bounded AST interpreter computes exact rational results; SymPy solves linear equations using constructed rational matrices, not model-generated Python or arbitrary SymPy strings. Unsupported claims are unverified, numerical mismatches fail and can trigger the existing bounded repair mechanism. Supported grammar includes + - * /, integer powers from -12 to 12, factorial/comb/perm with arguments up to 50, and rational square roots. Linear systems use one or two variables (x/y) and at most three equations. Irrational roots and nonlinear systems are not verified in this release.

The score remains 70 points for independent answer agreement and 30 for mathematical evidence. A model-supplied equation or arithmetic expression does not establish that it correctly represents the problem or that the final answer follows. No new automatic provider calls beyond existing repair. Existing UI displays evidence details. The additional 20 cases in benchmark_extended.json are loaded together with the original nine when present. Exact answer matching is conservative and can mark equivalent free-text answers as misses; review them manually. The benchmark consumes live API quota when run.

Offline tests ran with mocked Groq transport; live API integration and hosting were not tested. No changes to GitHub were made.
