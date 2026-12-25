# System Design — LangGraph MCP Chatbot

## 1. System overview

This project is a conversational AI application with a Streamlit user interface, a FastAPI service, a LangGraph agent workflow, Groq-hosted LLM inference, external tools, and PostgreSQL-backed conversation persistence.

The frontend does not call the model or database directly. It sends chat requests to the FastAPI backend. The backend invokes the compiled LangGraph workflow and streams assistant output to the frontend using Server-Sent Events (SSE).

## 2. High-level architecture

```mermaid
flowchart TB
    U[User / Browser]
    FE[Streamlit Frontend]
    API[FastAPI REST API]
    G[LangGraph Workflow]
    LLM[Groq Chat Model]
    TOOLS[ToolNode]
    DDG[DuckDuckGo Search]
    AV[Alpha Vantage Stock API]
    MCP[MCP Expense Server]
    CP[AsyncPostgresSaver]
    POOL[psycopg AsyncConnectionPool]
    DB[(Neon PostgreSQL)]
    LS[LangSmith Tracing]

    U --> FE
    FE -->|HTTP: health, threads, chat| API
    API -->|astream messages| G
    G -->|ainvoke| LLM
    LLM -->|tool calls| TOOLS
    TOOLS --> DDG
    TOOLS --> AV
    TOOLS --> MCP
    TOOLS -->|tool result| G
    G -->|assistant messages| API
    API -->|SSE: token, tool, done, error| FE
    G <-->|checkpoint state| CP
    CP --> POOL
    POOL --> DB
    G -. traces when configured .-> LS
```

## 3. Main components

### A. Streamlit frontend — `frontend.py`

Responsibilities:
- Renders the chat interface and conversation sidebar.
- Creates a UUID for each new conversation.
- Maintains the currently displayed message history in Streamlit session state.
- Calls the backend health and thread endpoints.
- Sends user messages to `POST /chat/stream`.
- Reads SSE events and renders assistant text incrementally.
- Displays tool-use status when a tool event is received.

Configuration:
- `CHAT_API_URL` sets the backend base URL.
- Defaults to `http://127.0.0.1:8000`.

The frontend is a presentation layer. Durable conversation state is stored by the backend through LangGraph checkpointing, not in Streamlit session state.

### B. FastAPI service — `api.py`

Responsibilities:
- Exposes HTTP endpoints to the frontend.
- Validates chat requests using Pydantic.
- Invokes the LangGraph workflow.
- Converts graph message chunks into SSE events.
- Retrieves persisted thread messages and thread IDs.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Basic API health response |
| `/threads` | GET | List persisted conversation thread IDs |
| `/threads/{thread_id}` | GET | Load user and assistant messages for a thread |
| `/chat/stream` | POST | Run a chat turn and stream SSE events |

Chat request shape:

```json
{
  "thread_id": "conversation-uuid",
  "message": "User message"
}
```

SSE event types:
- `token`: assistant text chunk.
- `tool`: tool execution notification.
- `done`: chat turn completed, includes the thread ID.
- `error`: execution failed, includes an error message.

The API uses a thread-safe queue to bridge the asynchronous LangGraph producer and the synchronous streaming response generator.

### C. Agent and workflow — `backend.py`

The backend defines a LangGraph state machine.

**State**
- `ChatState` contains a `messages` list.
- `add_messages` appends and merges new messages into the graph state.

**Nodes and transitions**

```mermaid
flowchart TD
    S([START]) --> C[chat_node]
    C --> D{LLM requested a tool?}
    D -->|Yes| T[ToolNode]
    T --> C
    D -->|No| E([END])
```

The `chat_node`:
1. Reads the current message history.
2. Trims older messages to a budget of approximately 5,000 tokens, retaining the most recent context and starting on a human message.
3. Prepends the system instruction.
4. Calls the Groq model asynchronously.
5. Returns the model response to the graph.

The graph uses LangGraph's `tools_condition` to route tool calls to `ToolNode`. After tool execution, control returns to the model so it can interpret the tool result and respond.

### D. Model layer

- Integration: `langchain_groq.ChatGroq`.
- Configured model: `openai/gpt-oss-120b`.
- Maximum generated tokens: 1,024.
- The model is bound to the available tools using `bind_tools`.

The model is hosted by Groq; inference is not performed locally by this application.

### E. Tool layer

The current backend assembles these tools:

| Tool | Implementation | Responsibility |
|---|---|---|
| `duckduckgo_search` | `ddgs.DDGS` | Web search; returns up to five formatted results |
| `get_stock_price` | Alpha Vantage HTTP API | Retrieves a stock quote |
| MCP tools | `MultiServerMCPClient` | Discovers tools from the configured remote expense MCP server |

MCP connection:
- Transport: Streamable HTTP.
- Server endpoint is configured in `backend.py`.
- Tool discovery happens during backend module initialization.
- If MCP tool discovery raises an exception, the current code falls back to an empty MCP tool list.

The actual tools available to the model are the two locally defined tools plus successfully discovered MCP tools.

### F. Persistence layer

- Database: Neon-hosted PostgreSQL.
- Driver and pool: Psycopg 3 asynchronous connection pool.
- Checkpointer: `langgraph.checkpoint.postgres.aio.AsyncPostgresSaver`.
- Connection setting: `DATABASE_URL`.
- Pool configuration: minimum 1 connection, maximum 5 connections.
- `checkpointer.setup()` initializes the required checkpoint tables.
- Each conversation is isolated using the LangGraph configurable `thread_id`.

On a chat turn, the graph receives the thread ID in its config. The checkpointer uses it to load and persist the conversation state. This enables a conversation to be reopened after the frontend or backend process restarts.

The README states that the previous local `chatbot.db` is not migrated or used by this PostgreSQL-backed version.

### G. Observability

LangSmith tracing is enabled through environment configuration when credentials and tracing settings are supplied:
- `LANGCHAIN_TRACING_V2`
- `LANGCHAIN_ENDPOINT`
- `LANGCHAIN_API_KEY`
- `LANGCHAIN_PROJECT`

The graph run is named `chat_turn` and includes thread metadata, helping correlate traces with conversations. Do not place secrets or sensitive user content in trace metadata.

## 4. End-to-end request lifecycle

1. The user enters a message in Streamlit.
2. Streamlit sends the thread ID and message to FastAPI's `/chat/stream` endpoint.
3. FastAPI creates a graph config containing the thread ID and run metadata.
4. The backend schedules an asynchronous graph execution.
5. LangGraph loads the thread checkpoint from PostgreSQL.
6. The chat node trims the recent message history and calls the Groq model.
7. If the model requests a tool, LangGraph executes it through `ToolNode`.
8. Tool results are added to graph state and passed back to the model.
9. The graph emits message chunks. FastAPI converts assistant chunks and tool messages into SSE events.
10. Streamlit consumes the SSE stream and renders text as it arrives.
11. LangGraph persists the updated state through the PostgreSQL checkpointer.
12. The API emits a completion event and closes the stream.

## 5. Deployment topology

The repository supports separate frontend and backend processes.

```mermaid
flowchart LR
    Browser[User Browser] --> SF[Streamlit Hosting]
    SF -->|CHAT_API_URL / HTTPS| R[FastAPI on Render]
    R -->|DATABASE_URL / TLS| N[(Neon PostgreSQL)]
    R -->|LLM API| G[Groq]
    R -->|Tracing API| L[LangSmith]
    R -->|MCP over HTTPS| M[Expense MCP Server]
    R -->|HTTPS| E[DuckDuckGo / Alpha Vantage]
```

For local development:
- Start the API with `uvicorn api:app --reload`.
- Start the UI with `streamlit run frontend.py`.
- Set `CHAT_API_URL` when the API is not running at the default local address.

For hosted deployment:
- Deploy the Streamlit frontend and FastAPI backend separately.
- Set the frontend's `CHAT_API_URL` to the public HTTPS URL of the backend.
- Configure `DATABASE_URL`, `GROQ_API_KEY`, and optional LangSmith settings as backend environment variables.
- Configure database network access and SSL according to Neon connection settings.
- Keep all secrets out of source control and frontend-exposed configuration.

## 6. Configuration and secrets

Expected environment variables:

| Variable | Used by | Purpose |
|---|---|---|
| `DATABASE_URL` | Backend | Neon PostgreSQL connection |
| `GROQ_API_KEY` | LangChain Groq integration | Model API authentication |
| `CHAT_API_URL` | Frontend | FastAPI base URL |
| `LANGCHAIN_TRACING_V2` | LangSmith integration | Enable tracing |
| `LANGCHAIN_ENDPOINT` | LangSmith integration | Tracing endpoint |
| `LANGCHAIN_API_KEY` | LangSmith integration | Tracing authentication |
| `LANGCHAIN_PROJECT` | LangSmith integration | Project grouping |

A stock API credential is currently embedded directly in the source code. Move it to an environment variable (for example, `ALPHA_VANTAGE_API_KEY`) and rotate the exposed credential before sharing or deploying the repository.

## 7. Reliability, security, and scalability considerations

### Current implementation considerations

1. **Startup coupling:** `backend.py` creates the event-loop thread, discovers MCP tools, opens the PostgreSQL pool, and runs checkpointer setup during module import. This makes API startup dependent on external services and can complicate reloads, tests, and multi-worker deployment.
2. **MCP failure visibility:** MCP discovery errors are swallowed and replaced with an empty tool list. Log the exception and expose dependency/tool status through a diagnostic health endpoint.
3. **Health checks:** `/health` currently returns `{"status":"ok"}` without checking PostgreSQL, Groq, or MCP availability. Separate liveness from readiness/dependency checks.
4. **Error handling:** The SSE stream sends exception text to the client. Return safe, structured error messages to clients and log detailed exceptions server-side.
5. **Authentication and authorization:** The API currently has no user authentication or per-user authorization. Add authentication and enforce ownership checks before exposing thread IDs or conversation history.
6. **Secrets:** Remove the hardcoded stock API key, rotate it, and keep all credentials in backend-only environment variables.
7. **Blocking work:** The stock-price tool uses synchronous `requests.get` inside a tool that may run in an asynchronous graph. Use an async HTTP client or isolate blocking I/O.
8. **Resource lifecycle:** Add FastAPI lifespan management to open and close the database pool and manage MCP client resources explicitly.
9. **Concurrency:** Validate behavior under simultaneous requests, especially the shared event loop, connection pool, and per-thread conversation updates.
10. **Input and output limits:** Add request-size limits, rate limits, timeouts for external tools, and appropriate limits on streamed output.
11. **CORS and transport security:** Configure restrictive CORS if browser clients need it, and use HTTPS for hosted frontend-to-backend traffic.
12. **Observability:** Add structured logs, request IDs, latency metrics, model/tool error metrics, and trace correlation without logging secrets.

### Recommended next architecture improvements

- Move initialization and cleanup into FastAPI lifespan hooks.
- Use a typed settings object for environment configuration.
- Add a readiness endpoint that checks PostgreSQL and required dependencies.
- Add authentication and tenant-aware thread ownership.
- Add retries with bounded exponential backoff for transient external-service failures.
- Add automated tests for graph routing, tool failures, thread persistence, SSE event ordering, and API validation.
- Add per-user rate limits and usage/cost monitoring.
- Add a controlled MCP tool registry with explicit connection and discovery status.

## 8. Key design decisions

| Decision | Current approach | Rationale |
|---|---|---|
| UI/API separation | Streamlit + FastAPI | Keeps presentation separate from agent execution |
| Agent orchestration | LangGraph StateGraph | Explicit state, tool routing, and checkpoint support |
| Model inference | Groq via ChatGroq | Hosted inference through a provider API |
| Tool integration | LangChain tools + MCP | Combines local tools with a remote tool server |
| Streaming | Server-Sent Events | Incremental assistant output over HTTP |
| Conversation persistence | PostgreSQL checkpointer | Durable, thread-scoped graph state |
| Database hosting | Neon | Managed PostgreSQL |
| Observability | LangSmith | Tracing of model and graph runs |

## 9. Scope and limitations

- The PDF upload control is present in the UI but disabled; DocVerse indexing is currently unavailable in this repository.
- The system is a single-agent tool-using chatbot, not a multi-agent architecture.
- No vector database or retrieval-augmented generation pipeline is active in this repository.
- No user identity or multi-tenant access-control layer is currently implemented.
- The system depends on external Groq, Neon, and MCP services, plus external search and stock-data providers.

## 10. Repository source map

| File | System responsibility |
|---|---|
| `frontend.py` | Streamlit UI, session state, SSE client |
| `api.py` | FastAPI endpoints, request validation, SSE producer |
| `backend.py` | LangGraph workflow, LLM, tools, MCP discovery, PostgreSQL checkpointer |
| `requirements.txt` | Python dependencies |
| `.env` | Local secrets and runtime configuration; must not be committed |
| `README.md` | Setup and run instructions |

---
*This document describes the implementation in the repository at the time it was inspected. Recommendations are distinguished from currently implemented behavior.*
