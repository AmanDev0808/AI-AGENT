
# standard library imports
import os

# third-party imports
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()

print("Base URL:", os.getenv("BASE_URL"))
print("Model:", os.getenv("MODEL"))

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
    timeout=120.0
)

print("\nSending request to model...\n")

stream = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=[
                {
                    "role":"user",
                    "content":"Explain what an API is in 1000 Words"
                }
                
                ],
            stream=True,
        )

print("Response:\n")

for chunk in stream:
    if not chunk.choices:
       continue
    
    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True)
        full_response+=piece

print("\n\nResponse completed.")
print(full_response)
