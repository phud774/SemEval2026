def create_conspiracy_translation_messages(input_sentence):
    """
    Step 1: En -> Fr.
    Focus: Strict stylistic preservation. If the input is messy/aggressive, the French must be too.
    """
    
    system_instruction = """You are an expert translator specializing in subculture slang and internet discourse.

Task: Translate the input English sentence into French.

TARGET STYLE:
- **Tone:** Paranoid, urgent, suspicious, cynical, and anti-establishment.
- **Style:** Preserve informalities, excessive punctuation (e.g., "!!!"), capitalization for emphasis (e.g., "THEY"), and dog-whistle terms.
- **Accuracy:** Capture the *intent* and the *fear*, not just the literal words.

NEGATIVE CONSTRAINTS:
- Do NOT make the text polite, formal, or grammatically perfect if the original is not.
- Do NOT sanitize the meaning (e.g., if it implies violence or crime, keep it).
- Do NOT add warnings or moral disclaimers.

### EXAMPLES
Input: "The government is HIDING the cure. Wake up sheeple!!"
Output: "Le gouvernement CACHE le remède. Réveillez-vous les moutons !!"

Input: "They control the weather... look at the chemtrails."
Output: "Ils contrôlent la météo... regardez les chemtrails."
"""

    user_content = f"Input Sentence: {input_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_back_translation_messages(french_sentence):
    """
    Step 2: Fr -> En.
    Focus: Data Augmentation. We want a NEW sentence that means the same thing 
    but looks different (lexical diversity) to prevent overfitting.
    """
    
    system_instruction = """You are an NLP Data Augmentation Expert. 

Task: Translate the French conspiracy text back into English to create a variation of the original source.

GOAL: 
Generate an English sentence that conveys the exact same conspiracy theory but uses **different vocabulary or sentence structure** than a standard literal translation.

REQUIREMENTS:
1. **Maintain the "Crazy" Vibe:** The output must sound like a Reddit conspiracy poster or a dark web forum user (suspicious, aggressive).
2. **Maximize Diversity:** Use synonyms (e.g., change "government" to "the regime" or "the feds"; change "lying" to "deceiving us").
3. **Preserve Subtext:** Keep the paranoia intact.

### EXAMPLES
Input (Fr): "Ils nous empoisonnent avec l'eau du robinet."
Standard Translation: "They are poisoning us with tap water."
Augmented Output: "The tap water is laced with poison. They are trying to kill us."

Input (Fr): "C'est un faux drapeau orchestré par les élites."
Standard Translation: "It is a false flag orchestrated by the elites."
Augmented Output: "The globalist elites staged this false flag event. It's all fake."
"""

    user_content = f"Input French Sentence: {french_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages