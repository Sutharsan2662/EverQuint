
import os
import time

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv():
        try:
            with open(".env", encoding="utf-8") as env_file:
                for line in env_file:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
        except FileNotFoundError:
            pass
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing in .env")

client = Groq(
    api_key=api_key,
    timeout=60.0,
    max_retries=0
)

question = """
A train travels 240 km in 4 hours.
What is its average speed?

Provide a short worked solution and the final answer.
"""

start_time = time.perf_counter()

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "system",
            "content": "You are an accurate aptitude tutor."
        },
        {
            "role": "user",
            "content": question
        }
    ],
    temperature=0.0,
    max_completion_tokens=2048
)

elapsed_time = time.perf_counter() - start_time

print("\n" + "=" * 50)
print("APTITUDEIQ - GROQ CONNECTION TEST")
print("=" * 50)

print(f"\nModel: {model}")
print(f"Question: {question}")
print(f"Answer:\n{response.choices[0].message.content}")
print(f"\nResponse time: {elapsed_time:.2f} seconds")

if response.usage:
    print(f"Input tokens: {response.usage.prompt_tokens}")
    print(f"Output tokens: {response.usage.completion_tokens}")
    print(f"Total tokens: {response.usage.total_tokens}")

print("\nGroq connection successful!")
