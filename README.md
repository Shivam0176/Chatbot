# LangGraph Chatbot

A Streamlit chat application powered by LangGraph and Groq. It streams assistant responses, saves conversations in a local SQLite database, and can send run traces to LangSmith.

## Features

- **Streaming responses:** Assistant output is rendered as it arrives.
- **Persistent conversation storage:** LangGraph's SQLite checkpointer stores chat state in `chatbot.db`, allowing conversations to be reopened after restarting the app.
- **Chat UI:** Streamlit interface with a conversation sidebar, new-chat button, and chat input.
- **PDF upload and indexing:** Uploading a PDF in the sidebar automatically indexes it in DocVerse.
- **Document-aware answers:** Questions about indexed PDFs are routed to DocVerse, and answers identify the document and cite returned source pages. Unrelated questions are answered directly by the LLM.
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
   pip install streamlit langgraph langgraph-checkpoint-sqlite langchain-core langchain-groq langchain-mcp-adapters python-dotenv aiosqlite ddgs requests
   ```

4. Create a `.env` file in the project root with your credentials and LangSmith settings:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
   LANGCHAIN_API_KEY=your_langsmith_api_key
   LANGCHAIN_PROJECT=your_project_name
   ```

   Keep `.env` private. It is excluded from Git by `.gitignore`.

## Run

From the project folder, run:

```powershell
streamlit run frontend.py
```

Streamlit prints the local URL to open in your browser. The SQLite database is created locally as `chatbot.db` when the backend starts.

The DocVerse MCP server and its API must be available for PDF indexing and document questions. The uploaded PDF is temporarily saved for the local MCP server to read, then deleted after indexing completes. Failed indexing can be retried from the sidebar.

## Project files

- `backend.py` — LangGraph workflow, Groq model, and SQLite checkpoint storage.
- `frontend.py` — Streamlit chat interface and conversation navigation.
- `.env` — Local API keys and LangSmith configuration (not committed).
