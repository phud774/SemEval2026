import json
import os
import glob

train_path = r"C:\coding_space\projects\semeval2026\train_rehydrated.jsonl"
aug_folder = r"C:\coding_space\projects\semeval2026\ContextEnrichment"   # thư mục chứa các file .jsonl
output_path = "train_with_context.jsonl"

# Load all augmentation files into dict: _id -> context
aug_dict = {}

jsonl_files = glob.glob(os.path.join(aug_folder, "*.jsonl"))

for file_path in jsonl_files:
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if "_id" in obj and "context" in obj:
                aug_dict[obj["_id"]] = obj["context"]

print(f"Loaded {len(aug_dict)} contexts from {len(jsonl_files)} files")

# Process train file and add context
with open(train_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8") as fout:

    for line in fin:
        data = json.loads(line)
        _id = data.get("_id")

        # Add context
        data["context"] = aug_dict.get(_id, "[NONE]")

        # Write to new file
        fout.write(json.dumps(data, ensure_ascii=False) + "\n")

print("Done! Output saved to:", output_path)
