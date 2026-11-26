import os

import streamlit as st

st.set_page_config(page_title="Document Assistant", page_icon="📄", layout="wide")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
KEY_NAME = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY",
            "azure": "AZURE_OPENAI_API_KEY"}.get(PROVIDER)
if KEY_NAME is None:
    st.error("LLM_PROVIDER must be one of: gemini, openai, azure.")
    st.stop()
if not os.getenv(KEY_NAME):
    st.error(f"`{KEY_NAME}` not found. Copy `.env.example` to `.env` and add your key.")
    st.stop()

from rag_pipeline import DocumentAssistant  # noqa: E402


@st.cache_resource
def get_assistant():
    return DocumentAssistant()


assistant = get_assistant()
if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "sources"}

# ---------------- Sidebar: document management ----------------
with st.sidebar:
    st.header("📁 Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process documents", type="primary", disabled=not uploads):
        with st.spinner("Extracting, chunking and embedding..."):
            report = assistant.add_pdfs([(f.name, f.getvalue()) for f in uploads])
        for name, n in report.items():
            if n > 0:
                st.success(f"{name}: {n} chunks indexed")
            elif n == 0:
                st.info(f"{name}: already indexed")
            else:
                st.warning(f"{name}: no extractable text (scanned PDF?)")

    st.subheader("Indexed")
    files = assistant.indexed_files()
    for f in files:
        st.write(f"• {f}")
    if not files:
        st.caption("No documents yet.")

    c1, c2 = st.columns(2)
    if c1.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if c2.button("Reset index", disabled=not files):
        assistant.clear()
        st.session_state.messages = []
        st.rerun()


# ---------------- Main: chat ----------------
st.title("📄 AI Document Assistant")
st.caption(f"Ask questions about your uploaded documents. Answers are grounded in their content. (LLM: {PROVIDER})")


def show_sources(sources):
    if sources:
        with st.expander(f"📚 Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**{s['file']}** — page {s['page']}")
                st.caption(s["snippet"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

if question := st.chat_input("e.g. How many paid leaves are available?"):
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            answer, sources = assistant.ask(question, history)
        src = [vars(s) for s in sources]
        st.markdown(answer)
        show_sources(src)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": src})
