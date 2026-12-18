import queue
import hashlib
import os
import tempfile
import uuid

import streamlit as st
from backend import chatbot, index_pdf_file, retrieve_all_threads, submit_async_task
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])

# ============================ Sidebar ============================
st.sidebar.title("LangGraph MCP Chatbot")

st.sidebar.header("Documents")
uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF to DocVerse", type=["pdf"], key="docverse_pdf_upload"
)

if "docverse_uploads" not in st.session_state:
    st.session_state["docverse_uploads"] = {}

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_fingerprint = hashlib.sha256(pdf_bytes).hexdigest()
    upload_status = st.session_state["docverse_uploads"].get(pdf_fingerprint)

    if upload_status is None or (
        upload_status["state"] == "error"
        and st.sidebar.button("Retry indexing", key=f"retry_{pdf_fingerprint}")
    ):
        temporary_pdf_path = None
        st.session_state["docverse_uploads"][pdf_fingerprint] = {
            "state": "indexing",
            "filename": uploaded_pdf.name,
        }
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary_pdf:
                temporary_pdf.write(pdf_bytes)
                temporary_pdf_path = temporary_pdf.name

            with st.sidebar.status("Indexing PDF in DocVerse…", expanded=True):
                index_pdf_file(temporary_pdf_path)
            st.session_state["docverse_uploads"][pdf_fingerprint] = {
                "state": "success",
                "filename": uploaded_pdf.name,
            }
        except Exception as exc:
            st.session_state["docverse_uploads"][pdf_fingerprint] = {
                "state": "error",
                "filename": uploaded_pdf.name,
                "message": str(exc),
            }
        finally:
            if temporary_pdf_path and os.path.exists(temporary_pdf_path):
                os.remove(temporary_pdf_path)

        st.rerun()

    upload_status = st.session_state["docverse_uploads"][pdf_fingerprint]
    if upload_status["state"] == "success":
        st.sidebar.success(f"{uploaded_pdf.name} is indexed and ready for questions.")
    elif upload_status["state"] == "error":
        st.sidebar.error(f"Could not index {uploaded_pdf.name}: {upload_status['message']}")
    elif upload_status["state"] == "indexing":
        st.sidebar.info(f"Indexing {uploaded_pdf.name}…")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages

# ============================ Main UI ============================

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()

            async def run_stream():
                try:
                    async for message_chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put((message_chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)

            submit_async_task(run_stream())

            while True:
                item = event_queue.get()
                if item is None:
                    break
                message_chunk, metadata = item
                if message_chunk == "error":
                    raise metadata

                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as exc:
            error_text = str(exc)
            if "413" in error_text or "rate_limit_exceeded" in error_text:
                st.error(
                    "Groq rejected this request because it exceeded the available "
                    "token limit. The app now limits conversation context; try again "
                    "in a new chat if this continues."
                )
            else:
                st.error(f"The assistant could not complete this response: {error_text}")
            ai_message = None

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Save assistant message
    if ai_message is not None:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )
