import subprocess
import streamlit as st

from circular_desk import service, store

st.set_page_config(page_title="Circular Desk", layout="wide")
st.title("Circular Desk")
st.caption(
    "English evidence search · BM25 · Cached page reads · No live visual verification"
)
names = sorted(p.name for p in (store.ART / "collections").glob("*") if p.is_dir())
if not names:
    st.info("Run scripts/reproduce.sh smoke first.")
    st.stop()
name = st.selectbox("Collection", names)
if name == "demo":
    st.warning("Synthetic training documents only. No eligibility decisions.")
variants = [v for v in service.READERS if (store.folder(name) / (v + ".json")).exists()]
if "C" in variants and (store.folder(name) / "D.meta.json").exists():
    variants.append("D")
if not variants:
    st.info("Build a retrieval index for this collection.")
    st.stop()
v = st.radio(
    "Index",
    variants,
    horizontal=True,
    format_func=lambda v: {
        "A": "A · Tesseract",
        "B": "B · Patram flat",
        "C": "C · Patram structured",
        "D": "D · Hybrid (requires GPU for new queries)",
    }[v],
)
examples = [
    "What changed on 1 July 2026?",
    "What is the revised annual income ceiling?",
    "What is the workshop location?",
    "What is the pension amount?",
    "What is the archive reference?",
]
example = st.selectbox("Example", examples) if name == "demo" else ""
question = st.text_input("Question", example, key=f"{name}-{example}")
if not question.strip():
    st.stop()
try:
    result = service.ask(name, v, question)
    left, right = st.columns([2, 3])
    with left:
        st.subheader(result["status"].replace("_", " ").capitalize())
        if result["reason"]:
            st.write(result["reason"])
        for c in result["citations"]:
            st.text(c["quote"])
            st.caption(f"{c['title']} · PDF page {c['page']}")
        with st.expander("Compare available rankings"):
            for variant in variants:
                if variant == "D" and v != "D":
                    continue
                st.json(
                    service.ask(name, variant, question) if variant != v else result
                )
    with right:
        m = store.manifest(name)
        ids = list(
            dict.fromkeys(
                [c["page_id"] for c in result["citations"]] + result["ranked_page_ids"]
            )
        )

        def title(pid):
            p = m["pages"][pid]
            return f"{m['documents'][p['doc_id']]['title']} · PDF page {p['display_page_1']}"

        if ids:
            pid = st.selectbox(
                "Source pages · citations first",
                ids,
                format_func=title,
                key=f"{name}-{v}-{question}",
            )
            st.image(str(store.image(m["pages"][pid])), width="stretch")
except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
    st.error(f"Cannot load evidence. Check the manifest and rebuild the index. {exc}")
