# LangGraph Chatbot

A Streamlit chat application powered by a FastAPI backend, LangGraph, and Groq. It streams assistant responses, saves conversations in PostgreSQL, and can send run traces to LangSmith.

## Features

- **Streaming responses:** Assistant output is rendered as it arrives.
- **Persistent conversation storage:** LangGraph's PostgreSQL checkpointer stores chat state in Neon, allowing conversations to be reopened after restarting the app.
- **Long-term memory:** The chatbot saves up to 30 durable, non-sensitive user facts and preferences in a PostgreSQL store and can use them across chat threads. Memories can be reviewed and deleted in the sidebar.
- **Chat UI:** Streamlit interface with a conversation sidebar, new-chat button, and chat input.
- **FastAPI backend:** REST endpoints expose health, saved threads, streamed chat responses, and long-term memory management.
- **PDF upload placeholder:** The upload control remains visible in the sidebar, but is disabled while DocVerse integration is paused.
- **LangSmith observability:** LangChain tracing can capture model and graph runs, grouped under the configured LangSmith project.
- **Conversation threads:** Each chat has a thread ID, and saved threads can be selected from the sidebar.
- **Groq model integration:** Uses `openai/gpt-oss-120b` through `ChatGroq`.

## Requirements

- Python 3.10 or newer
- A Groq API key
- A LangSmith API key and project if you want traces in LangSmith

## Setup

1. Clone this repository and open its folder.
2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your credentials and LangSmith settings:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
   LANGCHAIN_API_KEY=your_langsmith_api_key
   LANGCHAIN_PROJECT=your_project_name
   DATABASE_URL=your_neon_postgresql_connection_string
   ```

   Copy the PostgreSQL connection string from your Neon project into `DATABASE_URL`. Use the pooled connection string for the app. Keep `.env` private; it is excluded from Git by `.gitignore`.

## Run

Start the API and Streamlit UI in separate terminals from the project folder.

Terminal 1:

```powershell
uvicorn api:app --reload
```

Terminal 2:

```powershell
streamlit run frontend.py
```

The API is available at `http://127.0.0.1:8000`, with interactive docs at `/docs`. Streamlit prints its local URL to open in your browser and connects to the API at `CHAT_API_URL` (defaults to `http://127.0.0.1:8000`). On API startup, the app connects to `DATABASE_URL` and initializes the LangGraph checkpoint tables in PostgreSQL. The previous local `chatbot.db` file is not migrated; it remains on disk and is no longer used.

The API provides `GET /health`, `GET /threads`, `GET /threads/{thread_id}`, `POST /chat/stream` (Server-Sent Events), `GET /memories`, and `DELETE /memories/{memory_id}`.

Long-term memory is currently one shared profile and is not authenticated. Anyone who can reach the public API can read or delete its memories. Do not store secrets or sensitive personal information in chat messages.

DocVerse integration is temporarily disabled in this project. The separate DocVerse server is not modified. Other chatbot features and MCP tools remain available.

## Project files

- `backend.py` — LangGraph workflow, Groq model, and PostgreSQL checkpoint storage.
- `api.py` — FastAPI service for chat, thread history, and health checks.
- `frontend.py` — Streamlit chat interface and conversation navigation.
- `.env` — Local API keys and LangSmith configuration (not committed).
