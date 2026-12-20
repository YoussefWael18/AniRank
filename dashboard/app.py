"""AniRank dashboard: Streamlit page that embeds the React UI with the notebook's results.json."""

import json
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html

ROOT = Path(__file__).parent

st.set_page_config(page_title="AniRank", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    "<style>header,footer{display:none!important}"
    ".stMainBlockContainer{padding:0!important;max-width:none!important}"
    ".stApp{background:#fff9eb}</style>",
    unsafe_allow_html=True,
)

try:
    results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    bundle = (ROOT / "bundle.js").read_text(encoding="utf-8")
except FileNotFoundError as missing:
    st.error(f"Missing {Path(missing.filename).name}. Run AniRank.ipynb first; it writes dashboard/results.json.")
    st.stop()

css = (ROOT / "style.css").read_text(encoding="utf-8")
payload = json.dumps(results, ensure_ascii=False).replace("<", r"\u003c")
html(
    f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{css}</style></head>
<body><div id="app"></div><script>window.snapshot={payload}</script><script>{bundle}</script></body></html>""",
    height=1250,
    scrolling=True,
)
