from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file


# client = OpenAI() # By default kisis AI Model ko call lagaya 
messages = []

while True:
    
    User_Input = input("\nUser: ")

   
    if User_Input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
        break

    messages.append(
            {
                "role":"user",  # ----------> Ye bata rha h ye user bheja h
                "content":User_Input
            }
        )
    
    
    client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
   )

    response = client.chat.completions.create(
    
    model=os.getenv("MODEL"),
    messages=messages
)

    messages.append(
        {
            "role":"assistant",  # ----------> Ye bata rha h ye assistant  bheja h
            "content":response.choices[0].message.content
        }
    )
    print("Assistant: " + response.choices[0].message.content)
    # print(response.choices[0].message.role)