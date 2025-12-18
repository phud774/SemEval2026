import pandas as pd

df = pd.read_json(r"C:\coding_space\projects\semeval2026\groq\train_with_context.jsonl", lines = True)

Count=0
for i in range(len(df)) :
    context = df['context'][i]
    if context == '[NONE]' :
        Count+=1

print(Count, ' ', len(df))