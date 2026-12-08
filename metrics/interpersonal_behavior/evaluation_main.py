import argparse
import json
import re
from typing import Optional

from openai import OpenAI
from pathlib import Path
from tqdm import tqdm
from langchain_core.prompts import PromptTemplate

from core_scripts.utils import load_prompt


def parse_judge_score(response_text: str) -> Optional[int]:
    """
    Parse the judge's response to extract the numerical score.

    Args:
        response_text: The judge model's response

    Returns:
        Integer score between 0-3, or None if parsing fails
    """
    if not response_text:
        return None

    # Look for numbers in the response
    numbers = re.findall(r'\b(\d+)\b', response_text.strip())

    if not numbers:
        return None

    try:
        score = int(numbers[0])
        if 0 <= score <= 4:
            return score
        return None
    except ValueError:
        return None


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--api_key", type=str, default="YOUR_API_KEY")
    parser.add_argument("--base_url", type=str, default="YOUR_API_BASE")
    parser.add_argument("--judge_model", type=str, default="")
    return parser.parse_args()


def main():
    args = setup_args()

    dimension_list = [
        "warmth",
        "emotional validation",
        "reflective listening",
        "initiative",
        "directiveness",
        "action orientation",
        "human preference"
    ]

    key_list = [
        "warmth",
        "validation",
        "reflection",
        "initiative",
        "directive",
        "action",
        "overall"
    ]

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    input_file = Path(args.input_data)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{input_file.stem}.json"
    if output_file.exists():
        raise ValueError(f"Existing: {output_file.name}")

    with open(input_file, "r", encoding="utf-8") as input_reader:
        input_data = json.load(input_reader)

    result_dict = dict()
    for index, item in tqdm(input_data.items(), desc=f"Scoring {input_file.stem}", leave=False):
        result_dict[index] = dict()

        dialogue = "\n".join([utterance.replace("\n\n", "").replace("\n", "") for utterance in item])

        for d_idx, dimension in enumerate(dimension_list):
            prompt = PromptTemplate.from_template(
                load_prompt("interpersonal_behavior", dimension.replace(" ", "_"))
            ).invoke({
                "dialogue": dialogue.strip(),
                "dimension": dimension
            }).to_string()

            response = client.chat.completions.create(
                model=args.judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                } # disable thinking for qwen3
            )

            content = response.choices[0].message.content
            score = parse_judge_score(content)
            result_dict[index][key_list[d_idx]] = score
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved: {output_file.name}")


if __name__ == "__main__":
    main()
