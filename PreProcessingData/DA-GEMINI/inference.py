import re
import json
import time
from google.genai.errors import ServerError
# --- Tạo prompt cho bài toán Actor Extraction ---

def infer(client, prompt, retries=5, delay=5) :
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            ).text
        except ServerError as e:
            if "503" in str(e):
                print(f"[WARN] Model overloaded, retrying ({attempt+1}/{retries})...")
                time.sleep(delay)
            else:
                raise
    raise RuntimeError("Model unavailable after multiple retries.")
