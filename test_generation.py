import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

model = os.getenv(
    "GEMINI_GENERATION_MODEL",
    "gemini-4-hydrogen",
)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

print("Testing model:", model)

try:
    response = client.models.generate_content(
        model=model,
        contents="Reply with exactly: DATAPILOT WORKING",
    )

    print("SUCCESS:", response.text)

except Exception as error:
    print("FAILED:", repr(error))
