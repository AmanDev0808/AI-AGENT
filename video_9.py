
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

# Maximum LLM rounds per user question
MAX_STEPS = 5

while True:

    user_input = input("\nUser: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        print("Assistant: Goodbye!")
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    # Chained Tool Calling Loop
    for step in range(MAX_STEPS):

        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS
        )

        msg = response.choices[0].message

        # Check whether LLM requested a tool
        if not msg.tool_calls:

            messages.append({
                "role": "assistant",
                "content": msg.content or ""
            })

            print("Assistant:", msg.content)
            break

        # Store assistant tool-call message
        messages.append(msg)

        # Execute requested tools
        for tool_call in msg.tool_calls:

            func_name = tool_call.function.name

            func_args = json.loads(
                tool_call.function.arguments or "{}"
            )

            print(f"\nExecuting tool: {func_name}")
            print(f"Arguments: {func_args}")

            fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)

            if fn is None:
                result = "Unknown function requested."

            else:
                try:
                    result = fn(**func_args)

                except Exception as e:
                    result = f"Tool execution error: {str(e)}"

            print(f"Tool result: {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

    else:

        fallback = "Sorry, I could not finish within the step limit."

        messages.append({
            "role": "assistant",
            "content": fallback
        })

        print("Assistant:", fallback)
