from transformers import BertTokenizer
import pandas as pd
import re
import json
from api_service import fix
from api_service import get_answer
import gemini_api_key
from google import genai
from prompt import prompt as build_prompt
from tqdm import tqdm


tokenizer_name = "bert-base-cased"
df_path = "C:\\coding_space\\projects\\semeval2026\\data_preprocessing\\expand_meaning\\train_expanded.jsonl"
output_path = "train_expanded_meaning.jsonl"



API_KEYS = gemini_api_key.getAPIList()
tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
clients = [genai.Client(api_key=k) for k in API_KEYS]
client_idx = 0

def get_next_client():
    global client_idx
    client = clients[client_idx]
    client_idx = (client_idx + 1) % len(clients)
    return client

df = pd.read_json(df_path, lines=True)

texts = df["text"].astype(str).tolist()
ids = df["_id"].tolist()  # lấy _id từ DataFrame

def tokenize_words(text):
    return re.findall(r"\b\w+(?:'\w+)?\b|[.,!?;:]", text)

results = []
start_idx = 0
end_idx = 100

for idx, text in tqdm(enumerate(texts), total=len(texts)):

    if idx < start_idx or idx > end_idx:
        continue

    words = tokenize_words(text)
    new_words = words.copy()

    for i, w in enumerate(words):
        tokens = tokenizer.tokenize(w)

        if len(tokens) != 1 or tokens[0].startswith("##"):

            # dùng tên biến khác để không ảnh hưởng start/end vòng lặp
            context_start = max(0, i - 10)
            context_end = min(len(words), i + 11)
            context = words[context_start:context_end]

            prompt = build_prompt(w, context)
            client = get_next_client()
            response = fix(client, prompt)

            new_word = get_answer(response, w)
            new_words[i] = new_word

    new_text = " ".join(new_words)
    results.append({
        "_id": ids[idx],        # thêm _id
        "original": text,
        "fixed": new_text
    })



with open(output_path, "w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Done. Saved to {output_path}")
