"""
Streamlit frontend — connects to FastAPI backend.

Features:
  - Multi-format document upload (async with progress)
  - Chat with SSE streaming
  - Multi-turn conversation memory (session_id)
  - Source citations in expandable sections
  - Document list in sidebar
"""

import contextlib
import json
import os
import time
import uuid

import httpx
import streamlit as st

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")

# ── Visual polish (colors, shadows, borders only) ─────────────────────

st.markdown("""<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #FAFAFA !important;
}
[data-testid="stSidebar"] {
    background-color: #F5F5F7 !important;
    border-right: 1px solid #E8E8ED !important;
}
.stButton > button {
    border: 1px solid #D1D1D6 !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
}
.stButton > button:hover {
    box-shadow: 0 3px 10px rgba(0,0,0,0.08) !important;
    border-color: #B0B0B5 !important;
}
.stButton > button[kind="primary"] {
    background-color: #1D1D1F !important;
    color: #FFF !important;
    border-color: #1D1D1F !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.10) !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #333336 !important;
    box-shadow: 0 4px 14px rgba(0,0,0,0.14) !important;
}
[data-testid="stChatMessage"] {
    border: 1px solid #ECECF0 !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
}
[data-testid="stExpander"] {
    border: 1px solid #E8E8ED !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03) !important;
}
.stAlert { border-radius: 10px !important; box-shadow: 0 1px 4px rgba(0,0,0,0.05) !important; }
hr { border-color: #ECECF0 !important; }
.stDeployButton { display: none !important; }
</style>""", unsafe_allow_html=True)

# ── Config ────────────────────────────────────────────────────────────

ACCEPTED_TYPES = [
    "pdf", "docx", "pptx", "xlsx", "epub", "odt", "rtf",
    "txt", "md", "csv", "html", "htm", "json", "xml",
    "rst", "log", "yaml", "yml", "ini", "cfg", "toml",
]

_default_api = os.getenv("API_URL", "http://localhost:8000")

# ── Session state ─────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents" not in st.session_state:
    st.session_state.documents = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ── Sidebar ───────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Settings")
    api_url = st.text_input("API URL", value=_default_api)

    st.divider()

    st.header("📤 Upload Document")
    uploaded = st.file_uploader(
        "Choose a file (PDF, DOCX, TXT, etc.)",
        type=ACCEPTED_TYPES,
    )
    if uploaded and st.button("Upload & Process", type="primary", use_container_width=True):
        try:
            resp = httpx.post(
                f"{api_url}/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")},
                timeout=30.0,
            )
            if resp.status_code == 202:
                task = resp.json()
                task_id = task["task_id"]
                _STAGE_LABELS = {
                    "processing": "⏳ Queued…",
                    "extracting": "📑 Extracting text…",
                    "chunking": "✂️ Chunking…",
                    "embedding": "🧠 Embedding…",
                    "indexing": "💾 Indexing in vector DB…",
                    "completed": "✅ Done!",
                    "failed": "❌ Failed",
                }
                with st.status("Processing…", expanded=True) as status:
                    prev_stage = None
                    progress_ph = st.empty()
                    while True:
                        poll = httpx.get(f"{api_url}/upload/status/{task_id}/poll", timeout=10.0)
                        if poll.status_code != 200:
                            status.update(label="Error polling status", state="error")
                            break
                        info = poll.json()
                        stage = info.get("status", "processing")
                        label = _STAGE_LABELS.get(stage, stage)
                        if info.get("progress"):
                            label += f"  ({info['progress']})"

                        if stage != prev_stage:
                            if prev_stage is not None:
                                progress_ph.write(
                                    _STAGE_LABELS.get(prev_stage, prev_stage) + " ✓"
                                )
                                progress_ph = st.empty()
                            prev_stage = stage
                        progress_ph.write(label)

                        if stage == "completed":
                            result = info.get("result")
                            if result:
                                st.session_state.documents.append(result)
                            status.update(
                                label=f"✅ {task['filename']} uploaded",
                                state="complete",
                            )
                            break
                        if stage == "failed":
                            status.update(
                                label=f"❌ {info.get('error', 'Unknown error')}",
                                state="error",
                            )
                            break
                        time.sleep(0.8)
            elif resp.status_code in (400, 422):
                detail = resp.json().get("detail", "Unknown error")
                st.error(f"Upload rejected: {detail}")
            else:
                st.error(f"Upload failed ({resp.status_code})")
        except httpx.ConnectError:
            st.error(f"Cannot connect to backend at {api_url}")
        except Exception as e:
            st.error(f"Error: {e}")

    st.divider()

    st.header("📚 Documents")
    if st.button("Refresh list", use_container_width=True):
        try:
            resp = httpx.get(f"{api_url}/documents", timeout=10.0)
            if resp.status_code == 200:
                st.session_state.documents = resp.json()
        except Exception:
            st.caption("Could not fetch documents")

    if st.session_state.documents:
        for doc in st.session_state.documents:
            st.caption(f"📄 **{doc['filename']}** — {doc['chunks']} chunks")
    else:
        st.caption("No documents uploaded yet")

    st.divider()

    st.caption(f"🔑 Session: `{st.session_state.session_id[:8]}...`")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear chat", type="secondary", use_container_width=True):
            with contextlib.suppress(Exception):
                httpx.delete(f"{api_url}/sessions/{st.session_state.session_id}", timeout=5.0)
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("New session", type="secondary", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()

# ── Chat ──────────────────────────────────────────────────────────────

st.title("📄 Document Q&A")
st.caption("Upload a document and ask questions — the AI remembers your conversation")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    label = f"**{s['document']}**"
                    if s.get("page"):
                        label += f" (page {s['page']})"
                    label += f" — score: {s['score']}"
                    st.caption(label)
                    st.text(s["excerpt"][:200])

# ── Input (streaming with SSE, fallback to sync) ─────────────────────

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources = []
        try:
            with httpx.stream(
                "POST",
                f"{api_url}/ask/stream",
                json={"question": prompt, "session_id": st.session_state.session_id},
                timeout=120.0,
            ) as response:
                placeholder = st.empty()
                full_text = ""

                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    if event["type"] == "sources":
                        sources = event["sources"]
                    elif event["type"] == "token":
                        full_text += event["content"]
                        placeholder.markdown(full_text + "▌")

                placeholder.markdown(full_text)

                if sources:
                    with st.expander(f"Sources ({len(sources)})"):
                        for s in sources:
                            label = f"**{s['document']}**"
                            if s.get("page"):
                                label += f" (page {s['page']})"
                            label += f" — score: {s['score']}"
                            st.caption(label)
                            st.text(s["excerpt"][:200])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_text,
                    "sources": sources,
                })

        except httpx.ConnectError:
            st.error(f"Cannot connect to {api_url}. Is the backend running?")
        except Exception as e:
            st.warning(f"Streaming failed: {e}. Trying non-streaming...")
            try:
                resp = httpx.post(
                    f"{api_url}/ask",
                    json={"question": prompt, "session_id": st.session_state.session_id},
                    timeout=120.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.markdown(data["answer"])
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["answer"],
                        "sources": data.get("sources", []),
                    })
            except Exception as e2:
                st.error(f"Backend error: {e2}")
