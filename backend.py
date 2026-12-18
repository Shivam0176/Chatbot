from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from ddgs import DDGS
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
import aiosqlite
import requests
import asyncio
import threading

load_dotenv()

# Dedicated async loop for backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)


# -------------------
# 1. LLM
# -------------------

llm = ChatGroq(model='openai/gpt-oss-120b', max_tokens=1024)

SYSTEM_INSTRUCTIONS = (
    "For every user question, first check the uploaded/indexed documents using the "
    "DocVerse query_docverse tool, even if the question appears general or unrelated. "
    "If DocVerse provides an answer, answer using that result, state that the "
    "information came from the uploaded/indexed document, and cite the source page "
    "numbers DocVerse returned. Never invent page numbers; if no pages are returned, "
    "say so. If DocVerse has no relevant answer, answer from your own knowledge or "
    "use web search when current or sourced information is needed, and make clear "
    "that the answer was not found in the uploaded document."
)

# -------------------
# 2. Tools
# -------------------
@tool
def duckduckgo_search(query: str) -> str:
    """Search the internet using DuckDuckGo."""

    try:
        results = DDGS().text(
            query,
            region="us-en",
            max_results=5
        )

        if not results:
            return "No search results found."

        formatted_results = []

        for result in results:
            formatted_results.append(
                f"Title: {result.get('title')}\n"
                f"URL: {result.get('href')}\n"
                f"Description: {result.get('body')}"
            )

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Search failed: {str(e)}"


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()


client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",  # if this fails, try "sse"
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
        },
        "docverse": {
                    "transport": "stdio",
                    "command": "python",
                    "args": [r"A:\\Data Science Course\\Projects\DocVerse v2\\mcp_server.py"]
                }
    }
)


def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []


mcp_tools = load_mcp_tools()

for mcp_tool in mcp_tools:
    if mcp_tool.name.split("__")[-1] == "query_docverse":
        mcp_tool.description = (
            "Always use this tool first for every user question to check the "
            "uploaded/indexed DocVerse documents, even when the question seems "
            "general or unrelated. Return the answer and source page numbers when "
            "available. If the documents do not contain a relevant answer, say so."
        )

tools = [duckduckgo_search, get_stock_price, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm


async def _index_pdf_file(pdf_path: str):
    index_tool = next(
        (tool for tool in mcp_tools if tool.name.split("__")[-1] == "index_pdf"),
        None,
    )
    if index_tool is None:
        raise RuntimeError(
            "The DocVerse index_pdf tool is unavailable. Check that the DocVerse "
            "MCP server is running and configured."
        )
    return await index_tool.ainvoke({"pdf_path": pdf_path})


def index_pdf_file(pdf_path: str):
    """Index a local PDF through the DocVerse MCP tool."""
    return run_async(_index_pdf_file(pdf_path))

# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# 4. Nodes
# -------------------
async def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=5000,
        token_counter=lambda items: count_tokens_approximately(
            items, chars_per_token=3.5, tools=tools
        ),
        strategy="last",
        start_on="human",
    )
    messages = [SystemMessage(content=SYSTEM_INSTRUCTIONS), *recent_messages]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None

# -------------------
# 5. Checkpointer
# -------------------


async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 7. Helper
# -------------------
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())
