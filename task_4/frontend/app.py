"""Streamlit entry UI; application logic lives under backend."""
import os
from backend.config import MODEL, DEFAULT_QUESTION, EXAMPLES, MAX_QUESTION, MAX_HINT
from backend.groq_client import GroqClient, Usage, ProviderError
from backend.agent import ReasoningAgent
from backend.evaluation import load_benchmark
from .components import render_result, run_benchmark, show_benchmark


def main():
    import streamlit as st
    st.set_page_config(page_title="AptitudeIQ",page_icon="🧠",layout="wide")
    st.markdown("# AptitudeIQ")
    st.caption("AGENTIC APTITUDE WORKSPACE  /  PLAN · SOLVE · VERIFY")
    if "usage" not in st.session_state:
        st.session_state.usage=Usage()
    if "history" not in st.session_state:
        st.session_state.history=[]
    if "benchmark" not in st.session_state:
        st.session_state.benchmark=[]
    if "question_input" not in st.session_state:
        st.session_state.question_input=DEFAULT_QUESTION
    usage=st.session_state.usage
    key=os.getenv("GROQ_API_KEY","").strip()
    agent=ReasoningAgent(GroqClient(key))
    with st.sidebar:
        st.header("Engine settings")
        st.code(MODEL,language=None)
        st.caption("Groq Cloud · no local model weights")
        if not key:
            st.warning("Set GROQ_API_KEY in the project .env file, then restart the app.")
        repair=st.toggle("Automatic repair (max 1)",value=True)
        st.caption("One API call normally; up to two when a check fails or JSON is invalid.")
        quota_slot=st.empty()
        st.divider()
        st.caption("Local development prototype. Public deployment requires server-side rate limits and shared quota controls.")
    def show_quota():
        with quota_slot.container():
            st.subheader("Provider usage")
            st.metric("Session API calls",usage.requests)
            st.metric("Session reported tokens",usage.tokens)
            rem=usage.headers.get("x-ratelimit-remaining-requests")
            limit=usage.headers.get("x-ratelimit-limit-requests")
            st.write(f"Daily request quota remaining: **{rem if rem is not None else 'Unknown'} / {limit if limit is not None else 'Unknown'}**")
            if rem and limit:
                try:
                    st.progress(max(0.0,min(1.0,1-int(rem)/int(limit))))
                except (ValueError,ZeroDivisionError):
                    pass
            st.write(f"Remaining tokens/min: **{usage.headers.get('x-ratelimit-remaining-tokens','Unknown')}**")
            st.caption(f"Request reset: {usage.headers.get('x-ratelimit-reset-requests','Unknown')} · Token reset: {usage.headers.get('x-ratelimit-reset-tokens','Unknown')}")
            st.caption("Latest provider headers, not live polling. Session counts reset on a new session; quota may be shared across users.")
    show_quota()
    solver_tab, bench_tab, history_tab=st.tabs(["Solver workspace","Evaluation suite","History"])
    with solver_tab:
        def select_example():
            st.session_state.question_input=EXAMPLES[st.session_state.example]
            st.session_state.hint_input=""
        st.selectbox("Example problems",list(EXAMPLES),key="example",on_change=select_example)
        with st.form("solve_form"):
            question=st.text_area("Enter an aptitude problem",key="question_input",height=145,max_chars=MAX_QUESTION)
            hint=st.text_input("Optional corrective hint",key="hint_input",max_chars=MAX_HINT)
            solve=st.form_submit_button("Solve problem",type="primary",disabled=not bool(key))
        if solve:
            progress=st.progress(0,text="Starting")
            try:
                result=agent.solve(question,[hint.strip()] if hint.strip() else [],usage,retry=repair,progress=lambda label,n:progress.progress(n,text=label))
                st.session_state.history.append(result)
                st.session_state.history=st.session_state.history[-30:]
            except (ProviderError,ValueError) as exc:
                progress.empty(); st.error(str(exc))
            finally:
                show_quota()
        if st.session_state.history:
            latest=st.session_state.history[-1]
            if latest.question==question.strip():
                render_result(st,latest,str(len(st.session_state.history)))
            else:
                st.info("Solve the current question to see its result. Previous solutions are in History.")
    with bench_tab:
        st.subheader("Benchmark the original test cases")
        try:
            cases=load_benchmark()
        except (OSError,ValueError) as exc:
            st.warning(f"Benchmark unavailable: {exc}")
            cases=[]
        if cases:
            st.write(f"{len(cases)} test cases · normally one API call per case.")
            repair_eval=st.checkbox("Enable repair during evaluation",value=False)
            if st.button("Run benchmark",disabled=not bool(key)):
                st.session_state.benchmark=run_benchmark(st,agent,cases,usage,repair_eval)
                show_quota()
        show_benchmark(st,st.session_state.benchmark)
    with history_tab:
        st.subheader("Current session history")
        if st.button("Clear history"):
            st.session_state.history=[]
            st.rerun()
        for i,r in reversed(list(enumerate(st.session_state.history,1))):
            with st.expander(f"{i}. {r.question[:100]}"):
                st.write(r.solution.final_answer)
                st.caption(f"{r.status} · Score {r.score}/100 · {r.latency:.2f}s")
                for s in r.solution.steps:
                    st.write(s)
