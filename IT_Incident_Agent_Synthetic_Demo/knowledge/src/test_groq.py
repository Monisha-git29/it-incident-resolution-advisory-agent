
from dotenv import load_dotenv
from groq import Groq
import os

# Load API key from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("ERROR: GROQ_API_KEY not found.")
else:
    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "user",
                    "content": "Hello! Introduce yourself briefly."
                }
            ]
        )

        print("Groq connection successful!")
        print(response.choices[0].message.content)

    except Exception as e:
        print("Groq connection failed:", e)
