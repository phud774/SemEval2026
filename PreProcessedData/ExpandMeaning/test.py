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



def tokenize_words(text):
    return re.findall(r"\b\w+\b", text)



w = "UAP"
context = "New Jim Semivan interview Episode 94 of UAP Studies Podcast interviews Jim Semivan I have not even listened"
prompt = build_prompt(w, context)
client = get_next_client()
response = fix(client, prompt)

print(get_answer(response, w))