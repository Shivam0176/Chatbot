"""Tools available to the chatbot, including remote MCP tools."""

from ddgs import DDGS
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
import requests
from dotenv import load_dotenv
import os

load_dotenv()


@tool
def duckduckgo_search(query: str) -> str:
    """Search the internet using DuckDuckGo."""
    try:
        results = DDGS().text(query, region="us-en", max_results=5)
        if not results:
            return "No search results found."

        return "\n\n".join(
            f"Title: {result.get('title')}\n"
            f"URL: {result.get('href')}\n"
            f"Description: {result.get('body')}"
            for result in results
        )
    except Exception as exc:
        return f"Search failed: {exc}"


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock quote for a symbol using Alpha Vantage."""
    url = (
        "https://www.alphavantage.co/query?function=GLOBAL_QUOTE"
        f"&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    )
    response = requests.get(url)
    return response.json()


@tool
def get_weather(location: str):
    """Get current weather for a given location."""
    api_key = os.getenv("WEATHERAPI_KEY")

    if not api_key:
        return {"error":"Weather is unavailable: WEATHERAPI_KEY is not configured."}

    
    try:
        response = requests.get(
            "https://api.weatherapi.com/v1/current.json",
            params={"key": api_key, "q": location},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()

        if "error" in data:
            return {"error": data["error"].get("message", "Weather lookup failed.")}

        return {
            "location": data["location"]["name"],
            "region": data["location"]["region"],
            "country": data["location"]["country"],
            "temperature_c": data["current"]["temp_c"],
            "condition": data["current"]["condition"]["text"],
            "humidity": data["current"]["humidity"],
            "wind_kph": data["current"]["wind_kph"],
        }
    except requests.RequestException as exc:
        return {"error": f"Weather request failed: {exc}"}
    except (KeyError, ValueError) as exc:
        return {"error": f"Could not read the weather response: {exc}"}


client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        },

    }
)


async def load_mcp_tools() -> list[BaseTool]:
    """Discover tools from the configured MCP server."""
    try:
        return await client.get_tools()
    except Exception:
        return []
