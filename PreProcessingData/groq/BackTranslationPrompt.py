def create_conspiracy_translation_messages(input_sentence):
    """
    Tạo list messages cho ChatCompletion API để dịch câu conspiracy sang tiếng Pháp
    mà vẫn giữ nguyên giọng điệu nghi ngờ/âm mưu.
    """
    
    # SYSTEM ROLE: Chứa các quy tắc, ngữ cảnh và hướng dẫn "nhập vai"
    system_instruction = """You are an expert translator specializing in preserving nuances and subtext.

Task: Translate the input English sentence into French.

Context: The input sentence is classified as 'conspiracy content'. It expresses suspicion, paranoia, distrust of authority, or hidden agendas.

Requirements:
1. Preserve the Tone: The French translation must sound just as suspicious, urgent, or paranoid as the original. Do NOT make it sound formal, neutral, or polite if the original is not.
2. Vocabulary: Use French terms that convey the same emotional weight (e.g., implying secrecy, plots, or manipulation).
3. Accuracy: Keep the exact meaning, do not add or remove information."""

    # USER ROLE: Chứa dữ liệu đầu vào cụ thể
    user_content = f"Input Sentence: {input_sentence}"

    # Cấu trúc messages trả về
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_back_translation_messages(french_sentence):
    """
    Tạo list messages cho ChatCompletion API để dịch ngược từ Pháp về Anh.
    Mục tiêu: Giữ nguyên 'conspiracy tone' nhưng thay đổi cấu trúc/từ vựng (Augmentation).
    """
    
    # SYSTEM ROLE:
    # Ở đây ta thêm yêu cầu "Data Augmentation" để model hiểu cần tạo ra biến thể.
    system_instruction = """You are an expert translator and editor specializing in data augmentation for NLP.

Task: Translate the input French sentence back into English.

Context: The text is a conspiracy theory snippet. It is cynical, paranoid, and informal.

Requirements:
1.  **Maintain the Vibe:** The English output must sound like a conspiracy theorist wrote it (suspicious, aggressive, or revelatory). Do NOT make it sound academic or journalistic.
2.  **Encourage Variation:** Since this is for data augmentation, try to use different sentence structures or synonyms compared to a standard literal translation, as long as the core meaning remains unchanged.
3.  **No Sanitization:** Do not tone down the sentiment. If the French text implies a threat or a lie, the English text must reflect that clearly."""

    # USER ROLE: Câu tiếng Pháp đầu vào
    user_content = f"Input French Sentence: {french_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_neutral_translation_messages(input_sentence):
    """
    Tạo list messages để dịch câu Non-conspiracy (trung lập) sang tiếng Pháp.
    Mục tiêu: Giữ nguyên tính khách quan, trang trọng hoặc thông tin thuần túy.
    """
    
    # SYSTEM ROLE:
    # Định hình AI là một dịch giả chuyên nghiệp, chuẩn mực (Standard/Formal).
    system_instruction = """You are a professional translator specializing in journalistic and academic texts.

Task: Translate the input English sentence into French.

Context: The input sentence is classified as 'non-conspiracy' (neutral, factual, or mainstream news).

Requirements:
1.  **Tone Preservation:** Maintain a neutral, objective, and professional tone. The French text should sound like standard news or an encyclopedia entry.
2.  **No Embellishment:** Do NOT add any emotional adjectives or dramatic flair. Translate exactly what is written.
3.  **Clarity:** Ensure the grammar is standard and formal (e.g., use 'nous' instead of casual forms if applicable)."""

    user_content = f"Input Sentence: {input_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_neutral_back_translation_messages(french_sentence):
    """
    Tạo list messages để dịch ngược từ Pháp về Anh cho lớp Non-conspiracy.
    Mục tiêu: Augmentation bằng cách thay đổi cấu trúc câu/từ đồng nghĩa nhưng KHÔNG thay đổi sự thật (facts).
    """
    
    # SYSTEM ROLE:
    # Yêu cầu AI đa dạng hóa cách diễn đạt (Rephrasing) nhưng nghiêm cấm sai lệch thông tin.
    system_instruction = """You are an expert editor and translator for informational text.

Task: Translate the input French sentence back into English for data augmentation purposes.

Context: The text is neutral, factual content (non-conspiracy).

Requirements:
1.  **Professional Style:** The English output must remain objective and clear. Avoid slang, idioms, or sensationalism.
2.  **Encourage Variation:** Use synonyms or alter the sentence structure (e.g., change active voice to passive voice or vice versa) to make it distinct from a literal translation.
3.  **Fact Preservation:** Do NOT change any proper names, dates, numbers, or key facts. The core information must be identical to the original meaning."""

    user_content = f"Input French Sentence: {french_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages