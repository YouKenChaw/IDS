import os


def load_prompt(prompt_type: str, prompt_name: str) -> str:
    with open(os.path.join("./prompts", prompt_type, f"{prompt_name}.txt"), "r", encoding="utf-8") as f:
        return f.read()
