import json
import queue
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from app.backend import (
    chatbot,
    delete_user_memory,
    list_user_memories,
    retrieve_all_threads,
    run_async,
    submit_async_task,
)

app = FastAPI(title="LangGraph Chatbot API", version="1.0.0")


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=255)
    message: str = Field(min_length=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/threads")
def list_threads() -> dict[str, list[str]]:
    return {"threads": retrieve_all_threads()}


async def _load_thread_messages(thread_id: str) -> list[dict[str, Any]]:
    state = await chatbot.aget_state(config={"configurable": {"thread_id": thread_id}})
    result = []
    for message in state.values.get("messages", []):
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage) and not message.tool_calls:
            role = "assistant"
        else:
            continue
        result.append({"role": role, "content": message.content})
    return result


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str) -> dict[str, Any]:
    messages = run_async(_load_thread_messages(thread_id))
    return {"thread_id": thread_id, "messages": messages}


@app.get("/memories")
def get_memories() -> dict[str, list[dict[str, Any]]]:
    return {"memories": list_user_memories()}


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str) -> dict[str, str]:
    delete_user_memory(memory_id)
    return {"deleted": memory_id}


@app.post("/chat/stream")
def stream_chat(request: ChatRequest) -> StreamingResponse:
    events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
    config = {
        "configurable": {"thread_id": request.thread_id},
        "metadata": {"thread_id": request.thread_id},
        "run_name": "chat_turn",
    }

    async def produce_events() -> None:
        try:
            async for message_chunk, _metadata in chatbot.astream(
                {"messages": [HumanMessage(content=request.message)]},
                config=config,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    events.put(("tool", {"name": message_chunk.name or "tool"}))
                elif isinstance(message_chunk, AIMessage):
                    content = message_chunk.content
                    if isinstance(content, str) and content:
                        events.put(("token", {"content": content}))
            events.put(("done", {"thread_id": request.thread_id}))
        except Exception as exc:
            events.put(("error", {"message": str(exc)}))
        finally:
            events.put(None)

    submit_async_task(produce_events())

    def event_stream():
        while True:
            event = events.get()
            if event is None:
                break
            event_type, payload = event
            yield f"data: {json.dumps({'type': event_type, **payload})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
