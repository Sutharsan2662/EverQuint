"""Project paths and environment settings."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


API_URL = "https://api.groq.com/openai/v1/chat/completions"


MAX_QUESTION = 2000


MAX_HINT = 500


MAX_RETRIES = 1


DEFAULT_QUESTION = (
    "Out of 20 people, 12 like coffee and 15 like tea. "
    "If 5 like neither, how many like both?"
)


EXAMPLES = {
    "Set theory": DEFAULT_QUESTION,
    "Speed & distance": "A train travels 240 km in 4 hours. What is its average speed?",
    "Time & work": "A can complete a task in 10 days and B in 15 days. How long will they take together?",
    "Profit & loss": "An item purchased for ₹800 is sold for ₹1,000. Find the profit percentage.",
}
