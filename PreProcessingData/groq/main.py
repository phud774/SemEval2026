import time
import random
from tqdm import tqdm
from groq import Groq  # Import thư viện Groq


# --- CÁC MODULE CỦA BẠN ---
import JSONL
import DAprompt        # File chứa hàm tạo prompt (đã sửa trả về list messages)
import inference       # File chứa hàm infer (đã sửa cho Groq)
import groq_api_key    # File chứa list API Key của Groq
import BackTranslationPrompt
import BackTranslationPromptv3

# --- 1. CẤU HÌNH API CLIENTS (Round Robin) ---

def get_next_client():
    """Luân phiên trả về client tiếp theo để tránh Rate Limit cục bộ."""
    global client_idx
    if not clients:
        raise ValueError("Danh sách API Key rỗng!")
    
    client = clients[client_idx]
    client_idx = (client_idx + 1) % len(clients)
    return client

# Lấy list keys
API_KEYS = groq_api_key.getAPIList()
start_idx = 200
end_idx = 400
# Khởi tạo list Clients
clients = [Groq(api_key=k) for k in API_KEYS]
client_idx = 0  

# --- 2. CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU ---

data_path = r"C:\coding_space\projects\semeval2026\PreProcessedData\BackTranslationv3\French.jsonl"
output_path = f"C:/coding_space/projects/semeval2026/PreProcessedData/BackTranslationv3/Eng_{start_idx}_{end_idx-1}.jsonl"
MODEL_NAME = "openai/gpt-oss-120b"  # Model ngon nhất hiện tại của Groq

# --- 3. XỬ LÝ CHÍNH ---

# Đọc dữ liệu
print(f"📂 Đang đọc dữ liệu từ: {data_path}")
data = JSONL.read(data_path)

# Chỉ lấy subset
processing_data = data.copy()
# random.shuffle(processing_data)
processing_data = processing_data[start_idx:end_idx]

augmented_posts = []

print(f"🚀 Bắt đầu xử lý {len(processing_data)} dòng dữ liệu...\n")

try:
    for post in tqdm(processing_data, desc="Enriching Context"):
        if post.get('conspiracy') not in ['Yes', 'No']:
            continue

        try:
            time.sleep(30)
            # A. Tạo Messages
            # if (post.get('conspiracy') == 'Yes') : 
            #     messages_payload = BackTranslationPrompt.create_back_translation_messages(post['context'])
            # else :
            #     messages_payload = BackTranslationPrompt.create_neutral_back_translation_messages(post['context'])
            messages_payload = BackTranslationPromptv3.create_back_translation_messages(post['text'])
            # B. Chọn client
            current_client = get_next_client()

            # C. Gọi model Groq
            context_result = inference.infer(
                client=current_client,
                messages=messages_payload,
                model=MODEL_NAME
            )

            # D. Lưu kết quả
            if context_result and isinstance(context_result, str):
                new_post = {
                    "_id": post['_id'],
                    "text": context_result,
                    "conspiracy": post['conspiracy']
                }
                augmented_posts.append(new_post)
            else:
                print(f"\n[⚠ WARN] Kết quả rỗng cho post ID: {post['_id']}")

            # --- AUTOSAVE mỗi 50 kết quả ---
            if len(augmented_posts) % 50 == 0:
                JSONL.write(output_path, augmented_posts)
                print(f"\n💾 Autosave: {len(augmented_posts)} kết quả đã được lưu tạm.")

        except Exception as e:
            print(f"\n[❌ ERROR] Lỗi khi xử lý post ID {post.get('_id')}: {e}")
            time.sleep(1)

except KeyboardInterrupt:
    print("\n⛔ Nhận tín hiệu dừng từ bàn phím! Đang lưu dữ liệu...")
    JSONL.write(output_path, augmented_posts)
    print(f"💾 Đã lưu dữ liệu tạm an toàn ({len(augmented_posts)} dòng).")
    print("👉 Bạn có thể chạy lại sau mà không mất dữ liệu.")
    exit()

# --- 4. LƯU FILE CUỐI ---
print(f"\n💾 Đang lưu {len(augmented_posts)} kết quả vào: {output_path}")
JSONL.write(output_path, augmented_posts)

print("✅ Hoàn tất toàn bộ quá trình.")
