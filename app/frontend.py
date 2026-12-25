import json
import os
import uuid

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE_URL = os.getenv("CHAT_API_URL", "http://127.0.0.1:8000").rstrip("/")


def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    response = requests.get(f"{API_BASE_URL}/threads/{thread_id}", timeout=15)
    response.raise_for_status()
    return response.json().get("messages", [])


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    try:
        response = requests.get(f"{API_BASE_URL}/threads", timeout=15)
        response.raise_for_status()
        st.session_state["chat_threads"] = response.json().get("threads", [])
    except requests.RequestException:
        st.session_state["chat_threads"] = []

add_thread(st.session_state["thread_id"])

st.sidebar.title("LangGraph MCP Chatbot")
try:
    requests.get(f"{API_BASE_URL}/health", timeout=3).raise_for_status()
except requests.RequestException:
    st.sidebar.error(
        f"Chat API is unavailable at {API_BASE_URL}. Start the FastAPI server first."
    )

st.sidebar.header("Documents")
st.sidebar.file_uploader(
    "PDF upload temporarily unavailable",
    type=["pdf"],
    disabled=True,
    key="docverse_pdf_upload",
)
st.sidebar.info("DocVerse indexing is temporarily unavailable.")

with st.sidebar.expander("Long-term memory", expanded=False):
    st.caption("Saved facts and preferences are used across chats.")
    try:
        memory_response = requests.get(f"{API_BASE_URL}/memories", timeout=15)
        memory_response.raise_for_status()
        memories = memory_response.json().get("memories", [])
        if not memories:
            st.caption("No memories saved yet.")
        elif len(memories) >= 30:
            st.caption("Memory is full. Delete an entry to make room for another.")
        for memory in memories:
            memory_col, delete_col = st.columns([5, 1])
            memory_col.write(memory["fact"])
            if delete_col.button("×", key=f"delete_memory_{memory['id']}", help="Delete memory"):
                try:
                    delete_response = requests.delete(
                        f"{API_BASE_URL}/memories/{memory['id']}", timeout=15
                    )
                    delete_response.raise_for_status()
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Could not delete memory: {exc}")
    except requests.RequestException as exc:
        st.caption(f"Memory is unavailable: {exc}")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = str(thread_id)
        try:
            st.session_state["message_history"] = load_conversation(str(thread_id))
        except requests.RequestException as exc:
            st.sidebar.error(f"Could not load conversation: {exc}")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state["message_history"].append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.text(user_input)

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            with requests.post(
                f"{API_BASE_URL}/chat/stream",
                json={
                    "thread_id": str(st.session_state["thread_id"]),
                    "message": user_input,
                },
                stream=True,
                timeout=(15, None),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if event["type"] == "error":
                        raise RuntimeError(event["message"])
                    if event["type"] == "tool":
                        tool_name = event["name"]
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(
                                f"Using `{tool_name}`…", expanded=True
                            )
                        else:
                            status_holder["box"].update(
                                label=f"Using `{tool_name}`…",
                                state="running",
                                expanded=True,
                            )
                    elif event["type"] == "token":
                        yield event["content"]
                    elif event["type"] == "done":
                        break

        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as exc:
            st.error(f"The assistant could not complete this response: {exc}")
            ai_message = None

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Tool finished", state="complete", expanded=False
            )

    if ai_message is not None:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )
