# LangGraph Chatbot

A Streamlit chat application powered by LangGraph and Groq. It streams assistant responses, saves conversations in PostgreSQL, and can send run traces to LangSmith.

## Features

- **Streaming responses:** Assistant output is rendered as it arrives.
- **Persistent conversation storage:** LangGraph's PostgreSQL checkpointer stores chat state in Neon, allowing conversations to be reopened after restarting the app.
- **Chat UI:** Streamlit interface with a conversation sidebar, new-chat button, and chat input.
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
   pip install streamlit langgraph langgraph-checkpoint-postgres "psycopg[binary,pool]" langchain-core langchain-groq langchain-mcp-adapters python-dotenv ddgs requests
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

From the project folder, run:

```powershell
streamlit run frontend.py
```

Streamlit prints the local URL to open in your browser. On startup, the app connects to `DATABASE_URL` and initializes the LangGraph checkpoint tables in PostgreSQL. The previous local `chatbot.db` file is not migrated; it remains on disk and is no longer used.

DocVerse integration is temporarily disabled in this project. The separate DocVerse server is not modified. Other chatbot features and MCP tools remain available.

## Project files

- `backend.py` — LangGraph workflow, Groq model, and PostgreSQL checkpoint storage.
- `frontend.py` — Streamlit chat interface and conversation navigation.
- `.env` — Local API keys and LangSmith configuration (not committed).
