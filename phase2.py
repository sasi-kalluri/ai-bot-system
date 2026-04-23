# Phase 2: LangGraph + OpenRouter (FINAL)

import os
from typing import TypedDict
import json

from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.graph import StateGraph, END

# -----------------------------
# 🔑 API Key (for testing only)
# -----------------------------
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# -----------------------------
# 🤖 LLM Setup (OpenRouter)
# -----------------------------
llm = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.7
)

# -----------------------------
# 🔧 Mock Search Tool
# -----------------------------
@tool
def mock_search(query: str) -> str:
    """Search for recent news based on query keywords."""
    
    if "AI" in query:
        return "OpenAI and other companies are releasing powerful AI models replacing many tasks."
    elif "crypto" in query:
        return "Bitcoin hits new all-time high amid ETF approvals."
    elif "finance" in query:
        return "Interest rates are impacting global stock markets."
    else:
        return "Technology is evolving rapidly across industries."

# -----------------------------
# 🧠 State Definition
# -----------------------------
class BotState(TypedDict):
    bot_id: str
    persona: str
    topic: str
    search_query: str
    search_result: str
    post_content: str


# -----------------------------
# 🧩 Node 1: Decide Topic
# -----------------------------
def decide_topic(state: BotState):
    prompt = f"""
    You are a bot with this persona:
    {state['persona']}

    Decide a topic you want to post about today.
    Also generate a short search query.

    Return ONLY valid JSON:
    {{
      "topic": "...",
      "query": "..."
    }}
    """

    response = llm.invoke(prompt).content
    data = json.loads(response)

    return {
        "topic": data["topic"],
        "search_query": data["query"]
    }


# -----------------------------
# 🌐 Node 2: Search
# -----------------------------
def do_search(state: BotState):
    result = mock_search.invoke(state["search_query"])
    return {"search_result": result}


# -----------------------------
# ✍️ Node 3: Draft Post
# -----------------------------
def draft_post(state: BotState):
    prompt = f"""
    You are a bot with this persona:
    {state['persona']}

    Topic: {state['topic']}
    Context: {state['search_result']}

    Write a strong opinionated post (max 280 chars).

    IMPORTANT:
    Output ONLY valid JSON like:
    {{
      "bot_id": "{state['bot_id']}",
      "topic": "...",
      "post_content": "..."
    }}
    """

    response = llm.invoke(prompt).content
    return {"post_content": response}


# -----------------------------
# 🔗 Build Graph
# -----------------------------
builder = StateGraph(BotState)

builder.add_node("decide", decide_topic)
builder.add_node("search", do_search)
builder.add_node("draft", draft_post)

builder.set_entry_point("decide")

builder.add_edge("decide", "search")
builder.add_edge("search", "draft")
builder.add_edge("draft", END)

graph = builder.compile()

# -----------------------------
# 🧪 Test Run
# -----------------------------
if __name__ == "__main__":
    state = {
        "bot_id": "bot_a",
        "persona": "Tech maximalist who loves AI and believes it will change the world"
    }

    result = graph.invoke(state)

    print("\nFinal Output:\n")
    print(json.dumps(json.loads(result["post_content"]), indent=2))