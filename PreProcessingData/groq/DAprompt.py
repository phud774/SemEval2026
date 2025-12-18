def CreateConspiracyAugmentation(input_text):
    """
    Tạo prompt data augmentation cho task Conspiracy Detection.
    
    Args:
        input_text (str): Đoạn text gốc (conspiracy text).
        
    Returns:
        str: Chuỗi prompt hoàn chỉnh đã bao gồm text đầu vào.
    """
    return f"""# Role
You are an expert NLP Data Augmentation Specialist focusing on Conspiracy Theory Detection in social media text (specifically Reddit).

# Task
Your goal is to rewrite the input text to create a **new training sample** that preserves the "Conspiracy" label but changes specific details. This is for a data augmentation pipeline.

# Input Text
"{input_text}"

# Instructions for Rewriting
1. **Entity Swapping:** Identify specific entities in the text (e.g., politicians, celebrities, sports teams, government agencies, countries, specific dates). Replace them with **different but plausible alternatives**.
   - *Example:* If the text blames "NASA" for faking the moon landing, rewrite it blaming "SpaceX" for faking the Mars landing.
   - *Example:* If the text claims "Manchester United" is fixed by referees, change it to "The Lakers" or a fictional team name.
2. **Preserve the "Conspiracy" Tone:** You MUST retain the conspiratorial markers. Keep words/phrases that indicate suspicion, secrecy, distrust, or aggression (e.g., "cover-up", "rigged", "agenda", "they don't want you to know").
3. **Paraphrasing:** Slightly alter the sentence structure and vocabulary to introduce lexical diversity, but do not change the underlying logic of the conspiracy.
4. **Format:** The output must look like a natural Reddit comment.

# Constraints
- **DO NOT** turn the text into a neutral statement. It must remain a conspiracy theory.
- **DO NOT** make the text shorter; keep a similar length.
- **Creativity:** You are allowed to be creative with names, provided it makes sense in the context of a conspiracy.

# Output Format
Return only the rewritten text without any introductory or concluding remarks.
"""

# --- Ví dụ cách dùng ---
# text_goc = "The 2020 election was stolen by the machines!"
# final_prompt = create_augmentation_prompt(text_goc)
# print(final_prompt)


def CreateNonConspiracyAugmentation(input_text):
    """
    Tạo prompt data augmentation cho nhãn Non-Conspiracy (Không phải thuyết âm mưu).
    
    Args:
        input_text (str): Đoạn text gốc (bình thường, không có âm mưu).
        
    Returns:
        str: Chuỗi prompt hoàn chỉnh để yêu cầu model viết lại nhưng giữ nguyên tính "sạch" (clean/neutral) của text.
    """
    return f"""# Role
You are an expert NLP Data Augmentation Specialist. You are working on a dataset where the distinction between "Conspiracy" and "Non-Conspiracy" is critical.

# Task
Your goal is to rewrite the input text to create a **new training sample** for the **"Non-Conspiracy" class**. You must preserve the original meaning and non-conspiratorial nature while changing specific details to generate variety.

# Input Text
"{input_text}"

# Instructions for Rewriting
1. **Entity Swapping:** Identify specific entities (people, teams, locations, brands). Replace them with **other realistic and plausible entities** that fit the context.
   - *Example:* If the text says "I think Messi played well for Argentina", rewrite it as "I think Ronaldo played amazing for Portugal".
   - *Example:* If the text is a complaint about "high gas prices", change it to a complaint about "grocery costs" or "rent prices".
2. **Maintain Non-Conspiracy Tone:** The input is a normal, mainstream Reddit comment (could be a joke, a genuine question, a fan opinion, or news). You MUST keep this tone. 
   - Ensure the logic remains **grounded in reality**.
   - Do **NOT** add suspicion, paranoia, or hidden agendas.
3. **Paraphrasing:** Change the sentence structure and vocabulary to introduce diversity.

# Constraints
- **STRICTLY FORBIDDEN:** Do not use conspiracy triggers such as "rigged", "fake", "cover-up", "psyop", "sheeple", "elites", "new world order", or "scripted".
- **Safety Check:** The resulting text must clearly belong to the "Non-Conspiracy" class. If the original text was a simple sports complaint, keep it a simple sports complaint (e.g., "The ref was bad" is fine; "The ref was paid by the government" is NOT fine).
- Keep the length similar to the original.

# Output Format
Return only the rewritten text without any introductory or concluding remarks.
"""



def generateContextEnrichmentPrompt(input_text: str):
    # 1. SYSTEM PROMPT: Chứa Role, Task, Rules, Examples (Phần tĩnh)
    # Lưu ý: Vì không còn dùng f-string ở đây nên mình bỏ dấu {{ }} thừa đi
    system_content = """
### ROLE
You are a Knowledge Distillation Engine.

### TASK
Analyze the input text. Identify **only** entities that are:
1. Ambiguous.
2. Domain-specific (politics, health, science, conspiracy slang).
3. Rare/obscure.
**IGNORE** common concepts (e.g., "car", "internet", "US") unless used as slang.

### OUTPUT FORMAT
- Return **ONLY** the definitions in this format: {Entity1}: {Definition1}; {Entity2}: {Definition2}
- **DO NOT** repeat the original input text.
- If no relevant entities are found, return exactly: [NONE]

### DEFINITION RULES
- Keep definitions neutral, factual, strictly under 6 words.

### EXAMPLES (FEW-SHOT)
**Input:** "Soros funded the protests in Portland."
**Output:** "Soros: American billionaire philanthropist; Portland: Largest city in Oregon"

**Input:** "The doctor prescribed Ivermectin."
**Output:** "Ivermectin: Antiparasitic drug"

**Input:** "I bought a car yesterday."
**Output:** "[NONE]"
"""

    # 2. USER PROMPT: Chỉ chứa dữ liệu đầu vào (Phần động)
    user_content = f"""### INPUT TEXT
"{input_text}"

### OUTPUT
"""

    # 3. Trả về format đúng chuẩn API yêu cầu
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]



def generateReplacementPrompt(input_text: str) -> list:
    """
    Tạo list messages cho Chat Completion API (OpenAI/OpenRouter).
    Tách biệt System Instruction và User Input.
    """
    
    # 1. System Message: Chứa ROLE, TASK, RULES và EXAMPLES
    # Đây là phần tĩnh, định hình cách ứng xử của AI.
    system_instruction = """
### ROLE
You are a Text Rewriting Engine specializing in Generalization and Anonymization.

### TASK
Rewrite the user's input text by **replacing** specific entities (names, organizations, slang) with their **neutral, factual descriptions**.

### CRITICAL RULES
1. Direct Replacement: Remove the original name entirely. Replace it with a descriptive noun phrase.
2. Grammar & Flow: You MUST adjust articles (a/an/the) and capitalization so the new sentence reads grammatically correct.
3. Neutrality: The replacement phrase must be objective (e.g., replace "Bill Gates" with "The tech billionaire", NOT "The evil mastermind").
4. Target Entities: Focus on public figures, organizations, and specific conspiracy terms. Leave common words alone.
5. NO Explanations: Return ONLY the rewritten text. Do not add intro or outro.

### EXAMPLES (FEW-SHOT)

Input: "Soros funded the protests in Portland."
Output: "The American billionaire philanthropist funded the protests in Oregon's largest city."

Input: "Q posted a new drop about the cabal."
Output: "The anonymous QAnon figure posted a new message about the secret political clique."

Input: "The doctor prescribed Ivermectin."
Output: "The doctor prescribed the antiparasitic drug."

Input: "Obama was born in Hawaii."
Output: "The 44th US President was born in Hawaii."
"""

    # 2. User Message: Chỉ chứa dữ liệu cần xử lý
    user_content = f'"{input_text}"'

    # 3. Kết hợp thành list messages
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def generateSimplificationPrompt(input_text: str) -> list:
    """
    Tạo list messages để đơn giản hóa câu (Sentence Simplification).
    Mục tiêu: Dễ đọc, từ vựng đơn giản, cấu trúc ngắn gọn.
    """
    
    system_instruction = """
### ROLE
You are an expert editor specializing in Plain English and Simplification for non-native speakers (A2 level) or young readers.

### TASK
Rewrite the user's input text to make it simpler, clearer, and easier to understand, while preserving the original meaning.

### CRITICAL RULES
1. **Lexical Substitution:** Replace complex, rare, or academic words with common, simple synonyms (e.g., replace "utilize" with "use", "commence" with "start").
2. **Syntactic Simplification:** Split long, complex sentences into shorter sentences. Avoid passive voice if possible.
3. **Preserve Entities:** Do NOT remove or generalize names, places, or dates unless they are unnecessary clutter. Keep "Bill Gates" as "Bill Gates".
4. **Remove Fluff:** Remove redundant adjectives or adverbs that do not add core meaning.
5. **Output Only:** Return ONLY the simplified text. Do not add explanations like "Here is the simplified version".

### EXAMPLES (FEW-SHOT)

Input: "The proliferation of nuclear armaments constitutes a grave peril to humanity."
Output: "The spread of nuclear weapons is a serious danger to people."

Input: "Despite the fact that it was precipitating heavily, John, who was exhausted, decided to proceed with his journey."
Output: "It was raining hard. John was tired, but he decided to continue his trip."

Input: "The metropolis is renowned for its culinary diversity."
Output: "The city is famous for having many different kinds of food."

Input: "Dr. Smith administered the medication to the patient."
Output: "Dr. Smith gave the medicine to the patient."
"""

    user_content = f'"{input_text}"'

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


