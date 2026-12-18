
import json
import logging
from datetime import datetime
import requests
from rag16 import search

logging.basicConfig(level=logging.INFO)


def get_current_time():
    """
    Returns the current date and time.
    """
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def get_city_weather(city):
    url = f"http://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    return response.text


def get_user_city():
    return "Bangalore"


def search_knowledge_base(query):
    results = search(query, top_k=2)

    logging.info(f"Knowledge base search: {query}")

    for r in results:
        logging.info(
            f"  {r['score']:.2f} - {r['source']} #{r['chunk_id']}"
        )

    blocks = []

    for r in results:
        sourceFileName = r['source']
        chunkId = r['chunk_id']
        chunkText = r['text']

        header = f"[{sourceFileName} #{chunkId}]"
        block = f"{header}\n{chunkText}"
        blocks.append(block)

    return "\n\n".join(blocks)


# TOOLS = [{} , {} , {}]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current date and time.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Returns the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City to get the weather for."
                    }
                },
                "required": ["city"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_user_city",
            "description": "Returns the user's city. Use this when the user asks about their city or location without naming a city.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the Zorex Technologies company knowledge base "
                "for leave, medical, HR, hiring, technology, incident "
                "reports, and travel expense policies. "
                "Use it for questions about company policies or documents. "
                "Return the most relevant passage with its source."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question, rewritten as a short, self-contained search query."
                    }
                },
                "required": ["query"]
            }
        }
    }
]


FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "get_user_city": get_user_city,
    "search_knowledge_base": search_knowledge_base
}


def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}

    try:
        func_args = json.loads(tool_call.function.arguments or "{}")

        logging.info(f"🔧 {func_name}({func_args})")

        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]

        result = fn(**func_args)

        logging.info(f"  ↳ {result}")

        return str(result)

    except Exception as e:
        result = f"Error while running {func_name}: {e}"
        logging.info(f"  ↳ {result}")
        return str(result)
