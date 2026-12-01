"""Reusable Streamlit result and evaluation components."""
from backend.agent import Result
from backend.config import MODEL
from backend.evaluation import run_benchmark as evaluate
from .visualizations import render_visual


def render_result(st, result: Result, key: str):
    sol = result.solution
    st.subheader(sol.category)
    cols = st.columns(4)
    cols[0].metric("Final answer", sol.final_answer)
    cols[1].metric("Verification score", f"{result.score}/100")
    cols[2].metric("Latency", f"{result.latency:.2f} s")
    cols[3].metric("API calls", result.requests)
    if result.status == "Answer independently checked":
        st.success(result.status)
    elif result.status == "Needs review":
        st.warning("Needs review — one or more evidence checks failed.")
    else:
        st.info("No independent solver matched this question; the answer may be incorrect.")
    st.caption("Evidence score, not a calibrated probability of correctness. Missing evidence earns no points.")
    st.progress(result.score/100)
    tabs = st.tabs(["Worked solution", "Visual explanation", "Verification", "Technical details"])
    with tabs[0]:
        for i, step in enumerate(sol.steps, 1):
            st.write(f"**{i}.** {step}")
        if sol.formulas:
            st.markdown("**Formulas**")
            for formula in sol.formulas:
                st.code(formula, language=None)
        if sol.assumptions:
            st.markdown("**Assumptions and limitations**")
            for assumption in sol.assumptions:
                st.write(assumption)
    with tabs[1]:
        n=len(sol.steps)
        step=st.slider("Reveal worked steps",1,n,n,key=f"steps_{key}") if n>1 else 1
        render_visual(st,result.independent,step,n)
        for i,s in enumerate(sol.steps[:step],1):
            st.write(f"**{i}.** {s}")
    with tabs[2]:
        for check in result.checks:
            fn={"pass":st.success,"fail":st.error,"unverified":st.info}[check.status]
            fn(f"{check.name} · {check.status.upper()} · {check.weight if check.status=='pass' else 0}/{check.weight}\n\n{check.detail}")
        if sol.calculations:
            st.dataframe([c.model_dump() for c in sol.calculations], hide_index=True, use_container_width=True)
    with tabs[3]:
        st.write("**Solution plan (educational outline)**")
        for i,s in enumerate(sol.plan,1):
            st.write(f"{i}. {s}")
        st.write(f"Model: {MODEL} | Tokens: {result.tokens} | Repair calls: {result.retries}")
        st.write("**Actual attempt log**")
        for line in result.history:
            st.text(line)
        st.json(sol.model_dump(), expanded=False)


def show_benchmark(st, rows):
    if not rows:
        return
    import pandas as pd
    df=pd.DataFrame(rows)
    cols=st.columns(4)
    cols[0].metric("Answer match rate",f"{df['Match'].mean():.1%}")
    cols[1].metric("First-pass match rate",f"{df['First pass'].mean():.1%}")
    cols[2].metric("Mean latency",f"{df['Latency (s)'].mean():.2f} s")
    cols[3].metric("API calls",int(df['API calls'].sum()))
    st.caption(f"{len(rows)} completed cases. Conservative answer matching may require manual review; these are not general model accuracy claims.")
    st.bar_chart(df.groupby("Category")["Match"].mean().rename("Match rate"))
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.download_button("Export benchmark CSV",df.to_csv(index=False).encode(),"aptitudeiq_benchmark.csv","text/csv")


def run_benchmark(st, agent, cases, usage, repair):
    bar = st.progress(0.0, text="Starting benchmark")
    rows, error = evaluate(
        agent, cases, usage, repair,
        progress=lambda done, total: bar.progress(done / total, text=f"Solving question {done + 1} of {total}"),
    )
    bar.progress(len(rows) / len(cases), text=f"Completed {len(rows)} of {len(cases)} questions")
    if error:
        st.error(error)
    return rows
