import time
from groq import Groq, InternalServerError, RateLimitError, APIConnectionError

# --- Hàm inference cho Groq với cơ chế Retry ---

def infer(client, messages, model="openai/gpt-oss-120b", retries=1, delay=5):
    """
    Gửi request tới Groq với cơ chế tự động thử lại (retry) khi gặp lỗi mạng hoặc quá tải.
    """
    for attempt in range(retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=messages, # Nhận vào list messages (system/user)
                model=model,
                temperature=0,     # Nhiệt độ 0 để kết quả ổn định nhất cho việc trích xuất
            )
            # Trả về nội dung text
            return chat_completion.choices[0].message.content
        
        # Bắt các lỗi có thể thử lại được (Retryable Errors)
        except (InternalServerError, RateLimitError, APIConnectionError) as e:
            # 500/503 (Server Error), 429 (Rate Limit), hoặc lỗi kết nối mạng
            print(f"[WARN] Groq connection issue ({type(e).__name__}), retrying ({attempt+1}/{retries})...")
            print(f"       Details: {e}")
            time.sleep(delay)
            
        except Exception as e:
            # Các lỗi khác (như sai API Key, Bad Request 400) thì không retry mà báo lỗi luôn
            raise e

    raise RuntimeError("Groq model unavailable after multiple retries.")
