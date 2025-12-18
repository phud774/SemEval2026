def prompt(word, context):
    return f"""
System:
You are an intelligent AI assistant with extensive world knowledge. 
Your task is to determine whether the given word in its context should be *expanded* (i.e., clarified with additional information such as background, definition, or identification).  
If the word should be expanded, provide the expanded form. Otherwise, state that it does not need expansion.

Follow this response format strictly:
{{
    "Need-To-Expand": "<Yes or No>",
    "New-Word": "<Expanded version if applicable>"
}}

Examples:

Example 1:
User Input:
{{
    "Context": "Apr 4 2021 Fifty nine percent of 87 local governments that have introduced",
    "Word": "2021"
}}

Assistant Output:
{{
    "Need-To-Expand": "No"
}}

Example 2:
User Input:
{{
    "Context": "have repeatedly been dismissed in previous cases yet finally the Epstein case had brought more people to the sceptical side Although",
    "Word": "Epstein"
}}

Assistant Output:
{{
    "Need-To-Expand": "Yes",
    "New-Word": "Epstein (a person linked to a famous sex scandal)"
}}

Now analyze the following input and respond in the same structured JSON format.

User Input:
{{
    "Context": "{context}",
    "Word": "{word}"
}}

"""
