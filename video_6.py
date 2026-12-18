
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize client using .env variables
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

# Conversation history
messages = []

# System prompt
messages.append({
    "role": "system",
    "content": "Act like a very humble agent and always respond in under 2000 words."
})

while True:

    user_input = input("\nUser: ")

    if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
        break

    # Add user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Generate response
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages
    )

    # Extract assistant response
    assistant_response = response.choices[0].message.content

    # Add assistant response to conversation history
    messages.append({
        "role": "assistant",
        "content": assistant_response
    })

    print("Assistant:", assistant_response)
