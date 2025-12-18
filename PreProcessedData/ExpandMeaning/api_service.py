import re
import json
import time
from google.genai.errors import ServerError
# --- Tạo prompt cho bài toán Actor Extraction ---

def fix(client, prompt, retries=5, delay=5) :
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

def clean_json(raw_text):
    # loại bỏ '''json hoặc ```json và ``` ở đầu/cuối
    cleaned = re.sub(r"^(`{3}|'{3})?\s*json\s*", "", raw_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"(`{3}|'{3})\s*$", "", cleaned)
    return json.loads(cleaned.strip())
def clean_json(raw_text):
    """
    Loại bỏ '''json, ```json, chữ 'json' ở đầu/cuối, và parse JSON chuẩn.
    """
    # loại bỏ '''json hoặc ```json và ``` ở đầu/cuối
    cleaned = re.sub(r"^(`{3}|'{3})?\s*json\s*", "", raw_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"(`{3}|'{3})\s*$", "", cleaned)
    return json.loads(cleaned.strip())

def get_answer(response, original_word):
    """
    Extracts the AI's decision from the response text.
    Nếu Need-To-Expand == 'Yes', trả về New-Word.
    Ngược lại, trả về original_word.
    """
    # --- Step 1: Tìm JSON-like content trong response ---
    # Giả sử JSON bắt đầu bằng { và kết thúc bằng }
    match = re.search(r'(\{.*\})', response, re.DOTALL)
    json_like = match.group(1) if match else response

    # --- Step 2: Clean và parse JSON ---
    try:
        data = clean_json(json_like)
    except json.JSONDecodeError:
        print("❌ Failed to parse JSON. Raw content:", json_like)
        return original_word

    # --- Step 3: Quyết định output ---
    need_expand = data.get("Need-To-Expand", "").strip().lower()
    if need_expand == "yes":
        return data.get("New-Word", original_word).strip()
    else:
        return original_word

