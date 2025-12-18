import inference
from google import genai
from tqdm import tqdm
import gemini_api_key
import JSONL 
import random
import DAprompt
import time

def get_next_client():
    """Luân phiên trả về client tiếp theo."""
    global client_idx
    client = clients[client_idx]
    client_idx = (client_idx + 1) % len(clients)
    return client

API_KEYS = gemini_api_key.getAPIList()
clients = [genai.Client(api_key=k) for k in API_KEYS]
client_idx = 0  # chỉ số của client hiện tại


data_path = r"/home/dy/Documents/coding-space/semeval2026/train_rehydrated.jsonl"
output_path = r"/home/dy/Documents/coding-space/semeval2026/ContextEnrichment/SEP_500_549.jsonl"

# 1. Đọc dữ liệu
data = JSONL.read(data_path)




# random.shuffle(data) 
processing_data = data[500:549]

augmented_posts = []


print("🚀 Bắt đầu Augmentation...")
for post in tqdm(processing_data):
    if (post['conspiracy'] != 'Yes' and post['conspiracy'] != 'No'): continue 

    try:
        # 1. Tạo prompt
        prompt_input = DAprompt.generateContextEnrichmentPrompt(post['text'])

        client = get_next_client()
        context = inference.infer(client, prompt_input)

        if context and isinstance(context, str):
            # Tạo object post mới
            new_post = {
                "_id": post['_id'],
                "text": post['text'],
                "context": context,
                "conspiracy": post['conspiracy'] # Giữ nguyên nhãn
            }
            augmented_posts.append(new_post)

        else:
            # Lỗi nếu augmented_text rỗng, None hoặc không phải string
            print(f"\n[⚠️ CẢNH BÁO] Phản hồi rỗng hoặc không hợp lệ cho post: {post['text'][:30]}...")
            pass

    except Exception as e:
        print(f"\n❌ Error processing post: {e}")
        time.sleep(1) # Nghỉ xíu nếu lỗi mạng

# 3. Ghi kết quả ra file
print(f"💾 Đang lưu {len(augmented_posts)} bài viết mới...")
JSONL.write(output_path, augmented_posts)

print("✅ Hoàn tất quá trình Augmentation.")    