"""Streamlit chat UI with a trace panel and retrieval inspector.

Talks to the API over HTTP, falls back to running the agent in-process if the API
isn't up, so `streamlit run` on its own still works.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

API_URL = os.getenv("API_URL", "http://localhost:8080")

st.set_page_config(page_title="Agentic RAG", page_icon="🔎", layout="wide")


# ----------------------------------------------------------------- backends
@st.cache_resource(show_spinner=False)
def local_rag():
    from agentic_rag.agent.pipeline import AgenticRAG

    return AgenticRAG()


def api_alive() -> bool:
    try:
        return httpx.get(f"{API_URL}/health", timeout=3.0).status_code == 200
    except httpx.HTTPError:
        return False


def ask(question: str, history: list[dict]) -> dict:
    if st.session_state.get("use_api", True) and api_alive():
        response = httpx.post(
            f"{API_URL}/chat",
            json={"question": question, "history": history[-8:]},
            timeout=300.0,
        )
        response.raise_for_status()
        return response.json()
    return local_rag().answer(question, history=history[-8:]).to_dict()


def health() -> dict:
    try:
        return httpx.get(f"{API_URL}/health", timeout=3.0).json()
    except httpx.HTTPError:
        try:
            instance = local_rag()
            return {
                "status": "local",
                "index": {"chunks": instance.retriever.vector_store.count()},
                "llm": {"model": instance.llm.model},
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("Agentic RAG")
    st.caption("Hybrid retrieval · self-correcting agent · open models")

    st.session_state.setdefault("use_api", True)
    st.toggle("Use API backend", key="use_api", help=f"POST {API_URL}/chat")

    info = health()
    status = info.get("status", "?")
    colour = {"ok": "🟢", "local": "🟡", "degraded": "🟠"}.get(status, "🔴")
    st.write(f"{colour} **{status}**")
    st.write(f"Indexed chunks: `{info.get('index', {}).get('chunks', '?')}`")
    st.write(f"Model: `{info.get('llm', {}).get('model', '?')}`")

    st.divider()
    st.subheader("Index documents")
    uploads = st.file_uploader(
        "Add files", accept_multiple_files=True, type=["pdf", "md", "txt", "html", "docx", "json"]
    )
    if uploads and st.button("Ingest uploaded files", use_container_width=True):
        target = Path("data/uploads")
        target.mkdir(parents=True, exist_ok=True)
        saved = []
        for upload in uploads:
            destination = target / upload.name
            destination.write_bytes(upload.getbuffer())
            saved.append(str(destination))
        with st.spinner("indexing…"):
            try:
                response = httpx.post(f"{API_URL}/ingest", json={"paths": saved}, timeout=600.0)
                result = response.json()
            except httpx.HTTPError:
                from agentic_rag.ingest.pipeline import IngestionPipeline

                result = IngestionPipeline().ingest_paths([Path(p) for p in saved]).to_dict()
        st.success(f"Indexed: {result}")
        st.cache_resource.clear()

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    with st.expander("Agent graph"):
        try:
            mermaid = httpx.get(f"{API_URL}/graph", timeout=5.0).json()["mermaid"]
        except httpx.HTTPError:
            mermaid = local_rag().mermaid()
        st.code(mermaid, language="mermaid")


# --------------------------------------------------------------------- chat
st.session_state.setdefault("messages", [])

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("payload"):
            render = message["payload"]
            with st.expander(
                f"Sources ({len(render['citations'])}) · "
                f"confidence {render['confidence']:.2f} · {render['latency_ms']:.0f} ms"
            ):
                for citation in render["citations"]:
                    st.markdown(
                        f"**[{citation['marker']}] {citation['title']}**  \n"
                        f"`{Path(citation['source']).name}`  \n{citation['snippet']}…"
                    )

question = st.chat_input("Ask about the indexed documents…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]
    ]
    with st.chat_message("assistant"):
        with st.spinner("planning · retrieving · grading · generating…"):
            try:
                payload = ask(question, history)
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                payload = None

        if payload:
            st.markdown(payload["answer"])

            steps = " → ".join(step["node"] for step in payload["steps"])
            st.caption(
                f"`{steps}` · confidence **{payload['confidence']:.2f}** · "
                f"{sum(payload['usage'].values())} tokens · {payload['latency_ms']:.0f} ms"
            )

            left, right = st.columns(2)
            with left, st.expander(f"Sources ({len(payload['citations'])})", expanded=True):
                for citation in payload["citations"]:
                    st.markdown(
                        f"**[{citation['marker']}] {citation['title']}**  \n"
                        f"`{Path(citation['source']).name}`  \n{citation['snippet']}…"
                    )
            with right, st.expander("Retrieval detail"):
                for context in payload["contexts"][:8]:
                    st.markdown(
                        f"`{context['score']:.3f}` **{context['title']}** · "
                        f"{json.dumps(context['scores'])}"
                    )
                    st.caption(context["text"][:260] + "…")

            with st.expander("Trace"):
                st.write(f"trace id: `{payload['trace_id']}`")
                st.json(payload["steps"], expanded=False)
                try:
                    spans = httpx.get(
                        f"{API_URL}/traces/{payload['trace_id']}", timeout=5.0
                    ).json()["spans"]
                    st.dataframe(
                        [
                            {
                                "span": s["name"],
                                "ms": s["duration_ms"],
                                "status": s["status"],
                                "attributes": json.dumps(s["attributes"])[:120],
                            }
                            for s in spans
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                except httpx.HTTPError:
                    pass

            st.session_state.messages.append(
                {"role": "assistant", "content": payload["answer"], "payload": payload}
            )
