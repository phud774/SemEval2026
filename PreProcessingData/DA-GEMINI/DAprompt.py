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

# --- Ví dụ cách dùng ---
# text_binh_thuong = "Man Utd played terrible defense today, the coach needs to go."
# prompt_non_conspiracy = CreateNonConspiracyAugmentation(text_binh_thuong)
# print(prompt_non_conspiracy)



import random

def CreateConspiracyAugmentation_V2(input_text):
    """
    Tạo prompt data augmentation cho task Conspiracy Detection với phong cách đa dạng hơn.
    """
    
    # Random chọn một phong cách diễn đạt để tăng độ đa dạng cho dữ liệu
    styles = [
        "Aggressive and paranoid (e.g., shouting about lies)",
        "Sarcastic and mocking (e.g., 'Oh sure, believe what they tell you')",
        "Just asking questions / Pseudo-intellectual (e.g., 'I'm just connecting the dots...')",
        "Fear-mongering (e.g., warning others of doom)"
    ]
    selected_style = random.choice(styles)

    return f"""# Role
You are an expert NLP Data Augmentation Specialist simulating Reddit users discussing conspiracy theories.

# Task
Rewrite the input text to create a new training sample. You must preserve the underlying conspiracy logic (the belief that powerful groups are secretly plotting), but change the phrasing and specific entities.

# Input Text
"{input_text}"

# Instructions for Rewriting
1. **Entity Swapping:** Identify entities (names, orgs, places) and replace them with plausible alternatives.
   - *Goal:* Dissociate the conspiracy logic from specific nouns.
2. **Preserve the Stance (Not just keywords):** instead of forcing specific words, maintain the **distrust** and **suspicion** of the original text.
   - *Current Style to Emulate:* **{selected_style}**
   - You act as a Reddit user with this specific attitude.
3. **Natural Social Media Language:** It's okay to be informal, use slang, rhetorical questions, or sentence fragments. It should not look like a formal essay.
4. **Logic Preservation:** If the original text argues X causes Y because of Z, the new text must logically argue A causes B because of C (structural parallel), even if the words are completely different.

# Constraints
- **DO NOT** turn the text into a neutral statement.
- **DO NOT** simply synonym-swap every word. Rewrite the sentence structure.
- Keep the length roughly similar to the original.

# Output Format
Return only the rewritten text without quotes or introductory remarks.
"""


import random

def CreateNonConspiracyAugmentation_V2(input_text):
    """
    Tạo prompt data augmentation cho nhãn Non-Conspiracy.
    Mục tiêu: Đa dạng hóa dữ liệu nhưng giữ logic 'đời thường' (Rational/Mainstream logic).
    """
    
    # Chọn ngẫu nhiên một sắc thái để tránh việc dữ liệu bị 'trung lập hóa' quá mức
    styles = [
        "Casual/Slang (Typical Reddit banter)",
        "Opinionated/Emotional (Strong feelings but grounded in reality)",
        "Factual/Informative (Sharing news or facts)",
        "Humorous/Sarcastic (Joking about daily life)"
    ]
    selected_style = random.choice(styles)

    return f"""# Role
You are an expert NLP Data Augmentation Specialist simulating a normal Reddit user.

# Task
Rewrite the input text to create a **new training sample** for the **"Non-Conspiracy" class**. 
The goal is to produce a text that looks like a regular social media comment: it can be angry, funny, or wrong, but it MUST NOT rely on conspiracy logic (secret plots, cabals, covered-up truths).

# Input Text
"{input_text}"

# Instructions for Rewriting
1. **Entity Swapping:** Identify entities (people, products, teams) and replace them with plausible alternatives within the same domain.
   - *Example:* "I hate the battery life on my iPhone" -> "The screen on my Samsung is garbage".
2. **Preserve Sentiment, Change the Topic:** If the original text is angry, keep the anger but direct it at **incompetence, bad luck, or stupidity** (Occam's Razor), NEVER at a secret malicious plot.
   - *Current Style to Emulate:* **{selected_style}**
3. **Rational Logic:** Ensure the reasoning remains mainstream.
   - *Conspiracy Logic:* "Prices are up because THEY want to starve us."
   - *Non-Conspiracy Logic (Keep this):* "Prices are up because of inflation and supply chains." (Or even just "Prices are up and it sucks").

# Constraints
- **Strictly Forbidden:** Do NOT use conspiracy keywords (psyop, false flag, elites, matrix, globalist).
- **Distinction:** You can express distrust in authority (e.g., "Politicians are incompetent"), but DO NOT imply a grand coordinated secret scheme.
- **Naturalness:** Do not make the text sound like a Wikipedia article (unless the input was one). Keep it conversational.

# Output Format
Return only the rewritten text without any introductory or concluding remarks.
"""



def generateContextEnrichmentPrompt(input_text: str) -> str:
    prompt = f"""
### ROLE
You are a Knowledge Distillation Engine.

### TASK
Analyze the input text. Identify **only** entities that are:
1. Ambiguous.
2. Domain-specific (politics, health, science, conspiracy slang).
3. Rare/obscure.
**IGNORE** common concepts (e.g., "car", "internet", "US") unless used as slang.

### OUTPUT FORMAT
- Return **ONLY** the definitions in this format: `{{Entity1}}: {{Definition1}}; {{Entity2}}: {{Definition2}}`
- **DO NOT** repeat the original input text.
- If no relevant entities are found, return exactly: `[NONE]`

### DEFINITION RULES
- Keep definitions neutral, factual, strictly under 6 words.

### EXAMPLES (FEW-SHOT)

**Input:** "Soros funded the protests in Portland."
**Output:** "Soros: American billionaire philanthropist; Portland: Largest city in Oregon"

**Input:** "The doctor prescribed Ivermectin."
**Output:** "Ivermectin: Antiparasitic drug"

**Input:** "I bought a car yesterday."
**Output:** "[NONE]"

### INPUT TEXT
"{input_text}"

### OUTPUT
"""
    return prompt


def generateInlineEnrichmentPrompt(input_text: str) -> str:
    prompt = f"""
### ROLE
You are a Knowledge Distillation Engine.

### TASK
Rewrite the input text by inserting **brief, neutral definitions** inside parentheses `(...)` immediately after key entities.

### ENTITY CRITERIA
Target **only**:
1. Ambiguous names.
2. Domain-specific terms (politics, health, science, conspiracy slang).
3. Rare/obscure concepts.
**IGNORE** common everyday concepts (e.g., "car", "house", "US") unless used as slang.

### OUTPUT FORMAT
- Return the **full text** with the injected definitions.
- **Do not** change any original words or sentence structure.
- If no relevant entities are found, return the original text exactly as is.

### DEFINITION RULES
- Definitions must be inside `(...)`.
- Keep definitions **neutral, factual, and strictly under 6 words**.

### EXAMPLES (FEW-SHOT)

**Input:** "Soros funded the protests in Portland."
**Output:** "Soros (American billionaire philanthropist) funded the protests in Portland (Oregon's largest city)."

**Input:** "The doctor prescribed Ivermectin."
**Output:** "The doctor prescribed Ivermectin (antiparasitic drug)."

**Input:** "I bought a car yesterday."
**Output:** "I bought a car yesterday."

### INPUT TEXT
"{input_text}"

### OUTPUT
"""
    return prompt


def generateReplacementPrompt(input_text: str) -> str:
    prompt = f"""
### ROLE
You are a Text Rewriting Engine specializing in Generalization and Anonymization.

### TASK
Rewrite the input text by **replacing** specific entities (names, organizations, slang) with their **neutral, factual descriptions**.

### CRITICAL RULES
1.  **Direct Replacement:** Remove the original name entirely. Replace it with a descriptive noun phrase.
2.  **Grammar & Flow:** You MUST adjust articles (a/an/the) and capitalization so the new sentence reads grammatically correct.
3.  **Neutrality:** The replacement phrase must be objective (e.g., replace "Bill Gates" with "The tech billionaire", NOT "The evil mastermind").
4.  **Target Entities:** Focus on public figures, organizations, and specific conspiracy terms. Leave common words alone.

### EXAMPLES (FEW-SHOT)

**Input:** "Soros funded the protests in Portland."
**Output:** "The American billionaire philanthropist funded the protests in Oregon's largest city."

**Input:** "Q posted a new drop about the cabal."
**Output:** "The anonymous QAnon figure posted a new message about the secret political clique."

**Input:** "The doctor prescribed Ivermectin."
**Output:** "The doctor prescribed the antiparasitic drug."

**Input:** "Obama was born in Hawaii."
**Output:** "The 44th US President was born in Hawaii."

### INPUT TEXT
"{input_text}"

### OUTPUT
"""
    return prompt