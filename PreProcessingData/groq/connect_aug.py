import json
import os
import glob

aug_folder = r"C:\coding_space\projects\semeval2026\PreProcessedData\BackTranslationv3"
output_path = r"C:\coding_space\projects\semeval2026\PreProcessedData\BackTranslationv3\French.jsonl"

# Chỉ lấy các file bắt đầu bằng ENG
jsonl_files = glob.glob(os.path.join(aug_folder, "*.jsonl"))

with open(output_path, "w", encoding="utf-8") as fout:
    for file_path in jsonl_files:
        with open(file_path, "r", encoding="utf-8") as fin:
            for line in fin:
                data = json.loads(line)
                fout.write(json.dumps(data, ensure_ascii=False) + "\n")

print("Done! Output saved to:", output_path)
