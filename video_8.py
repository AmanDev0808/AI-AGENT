from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, FUNCTION_NAME_TO_FUNCTION_MAP

import json
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = [
    {
        "role": "system",
        "content": "Act like a humble assistant. Keep responses under 20 words."
    }
]

while True:

    user_input = input("\nUser: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    # First LLM call
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools=TOOLS
    )

    msg = response.choices[0].message

    if msg.tool_calls:

        messages.append(msg)

        for tool_call in msg.tool_calls:

            func_name = tool_call.function.name

            func_args = json.loads(
                tool_call.function.arguments or "{}"
            )

            fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)

            if fn is None:
                result = "Unknown function requested."
            else:
                result = fn(**func_args)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

        # Second LLM call 
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages
        ) 

        msg = response.choices[0].message

    messages.append({
        "role": "assistant",
        "content": msg.content or ""
    })

    print("Assistant:", msg.content)