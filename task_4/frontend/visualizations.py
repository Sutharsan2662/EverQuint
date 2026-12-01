"""Visual worked solutions from independently extracted numerical data."""
from backend.math_engine import IndependentResult


def render_visual(st, independent: IndependentResult | None, step: int, total: int):
    if independent is None or independent.kind == "none":
        st.caption("No validated category-specific diagram is available for this question.")
        return
    v = independent.values
    # A diagram illustrates independently extracted inputs, not arbitrary LLM markup.
    if independent.kind == "sets":
        both = str(v["both"]) if step == total else "?"
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 340" width="640" height="340">
        <rect width="640" height="340" rx="18" fill="#101c30"/><rect x="24" y="24" width="592" height="292" rx="12" fill="none" stroke="#51637d"/>
        <g font-family="Arial" fill="#e4ecff"><text x="44" y="56" font-size="17">Total: {v['total']} people</text>
        <circle cx="253" cy="160" r="103" fill="#4878eb" fill-opacity=".43" stroke="#8aafff" stroke-width="2"/>
        <circle cx="387" cy="160" r="103" fill="#10b9a6" fill-opacity=".42" stroke="#65e9da" stroke-width="2"/>
        <text x="218" y="96" text-anchor="middle" font-size="17">Coffee</text><text x="422" y="96" text-anchor="middle" font-size="17">Tea</text>
        <text x="210" y="173" text-anchor="middle" font-size="32">{v['coffee_only'] if step==total else '?'}</text>
        <text x="320" y="173" text-anchor="middle" font-size="34" font-weight="bold" fill="#facc69">{both}</text>
        <text x="430" y="173" text-anchor="middle" font-size="32">{v['tea_only'] if step==total else '?'}</text>
        <text x="320" y="295" font-size="17" text-anchor="middle">Neither: {v['neither']} people</text></g></svg>'''
        st.image(svg, width=600)
        st.caption("Venn diagram • overlap revealed at the last worked step.")
    elif independent.kind == "speed":
        st.caption("Journey model • assumes a uniform illustrative speed.")
        st.progress(step/total, text=f"Illustrated distance: {v['distance']*step/total:.2f} of {v['distance']:g}")
        if step==total:
            st.metric("Average speed", f"{v['speed']:g} {v['unit']}")
        st.caption(f"Total travel time: {v['hours']:g} hours")
    elif independent.kind == "work":
        for label, value in [("A's daily work",v['a']),("B's daily work",v['b'])]:
            st.progress(min(1.0,value), text=f"{label}: {value:.2%} of total task")
        if step==total:
            st.progress(min(1.0,v['combined']), text=f"Combined daily work: {v['combined']:.2%}")
    elif independent.kind == "profit":
        import pandas as pd
        data = {"Cost price":v['cost'],"Selling price":v['selling']}
        if step==total:
            data["Profit"]=v['profit']
        st.bar_chart(pd.DataFrame({"Amount (₹)":data}))
    st.caption("Diagram generated from deterministic inputs; it is illustrative, not a private model trace.")
