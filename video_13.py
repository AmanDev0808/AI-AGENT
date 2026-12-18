from openai import OpenAI

# standard library imports
import os

# third-party imports
from dotenv import load_dotenv

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

response = client.embeddings.create(

    model = os.getenv("EMBEDDING_MODEL"),
    input=["I am a Good boy","python is good programming language",
           "He is good coder"],
)

for i, em in enumerate(response.data):
    print(f"Embedding {i}:length: {len(em.embedding)})")
