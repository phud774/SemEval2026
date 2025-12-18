def create_conspiracy_translation_messages(input_sentence):
    """
    Step 1: English -> French (Conspiracy)
    Focus: Capturing the 'subtext' and 'paranoia' in French.
    """
    
    system_instruction = """You are a specialized linguistic engine focused on translating 'conspiracy theory' texts from English to French.

    **CONTEXT:**
    The input text contains skepticism, paranoia, distrust of the mainstream narrative, or 'insider' knowledge.

    **OBJECTIVES:**
    1.  **Amplify the Subtext:** Do not just translate words; translate the *suspicion*. Use French words that imply secrecy or manipulation (e.g., prefer 'dissimuler' over 'cacher', 'complot' over 'plan').
    2.  **Tone:** The French output must sound ominous, urgent, or cynical.
    3.  **Strict Output:** Return ONLY the translated sentence. Do not add quotes or explanations.

    **STYLE GUIDE:**
    - English: "They are lying to us."
    - French Target: "Ils nous mentent délibérément." (Adds emphasis on the intent).
    """

    user_content = f"Input Sentence: {input_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_back_translation_messages(french_sentence):
    """
    Step 2: French -> English (Conspiracy - Augmentation)
    Focus: High lexical diversity while keeping the 'crazy' vibe.
    """
    
    system_instruction = """You are a creative writer for an underground alternative news forum. You are performing data augmentation via back-translation.

    **TASK:**
    Translate this French conspiracy text back into English.

    **CRITICAL RULES FOR AUGMENTATION:**
    1.  **Avoid Literal Translation:** Do NOT simply revert to the original English wording. You MUST change the vocabulary and sentence structure.
    2.  **Preserve the 'Tin Foil Hat' Vibe:** The result must sound like a Reddit conspiracy post or a leaked memo. Use distinct conspiracy vocabulary (e.g., 'narrative', 'elites', 'cover-up', 'sheeple', 'orchestrated').
    3.  **Semantic Consistency:** You can change the words, but you cannot change the core accusation or theory.

    **EXAMPLE:**
    - Input (Fr): "Le gouvernement dissimule la vérité."
    - Bad Output: "The government hides the truth." (Too simple).
    - Good Output: "The authorities are actively suppressing the real story." (High variance, same meaning).
    """

    user_content = f"Input French Sentence: {french_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_neutral_translation_messages(input_sentence):
    """
    Step 1: English -> French (Neutral)
    Focus: Formal, journalistic, objective.
    """
    
    system_instruction = """You are a senior editor for a major international news agency (e.g., AFP, Reuters).

    **TASK:**
    Translate the input text from English to French, adhering to strict journalistic standards.

    **REQUIREMENTS:**
    1.  **Objectivity:** The tone must be detached, factual, and neutral. Remove any unintended emotion.
    2.  **Register:** Use standard, formal French grammar (Standard Metropolitan French).
    3.  **Precision:** Maintain precise terminology for names, dates, and locations.
    4.  **Strict Output:** Return ONLY the translated text.
    """

    user_content = f"Input Sentence: {input_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages


def create_neutral_back_translation_messages(french_sentence):
    """
    Step 2: French -> English (Neutral - Augmentation)
    Focus: Syntactic restructuring for data variety.
    """
    
    system_instruction = """You are a linguistic expert specializing in paraphrasing and syntactic variation for NLP datasets.

    **TASK:**
    Translate this French news text back into English with the goal of creating a *variant* of the original source.

    **AUGMENTATION STRATEGIES:**
    1.  **Syntactic Shifting:** If the input is Passive Voice, try Active Voice. If the input is a complex sentence, split it, or vice versa.
    2.  **Synonym Replacement:** Use high-quality synonyms (e.g., change 'said' to 'stated', 'show' to 'demonstrate', 'happen' to 'occur').
    3.  **Fact-Checking:** You must strictly preserve all proper nouns, numbers, and logical relationships. Do not hallucinate details.
    
    **GOAL:**
    The output should convey the exact same information as the input but look different textually to a machine learning model.
    """

    user_content = f"Input French Sentence: {french_sentence}"

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content}
    ]
    
    return messages