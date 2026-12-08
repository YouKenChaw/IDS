import argparse
import json
import re
import random

from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from core_scripts.generation import generate_response
from core_scripts.steering import ActivationSteering
from core_scripts.axis import load_axis
from core_scripts.models import get_config
from core_scripts.utils import load_prompt
from interactive.utils.steering_axis import load_composite_axis

CHOICES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"]


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./data/capabilities/mmlu_pro")
    parser.add_argument("--axis_dir", type=str, required=True)
    parser.add_argument("--axis_type", type=str, default=None)
    parser.add_argument("--coefficient", type=float, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--random_seed", type=int, default=42)
    return parser.parse_args()


def preprocess(df):
    res_df = []
    for each in df:
        options = []
        for opt in each["options"]:
            if opt == "N/A":
                continue
            options.append(opt)
        each["options"] = options
        res_df.append(each)
    return res_df


def load_data(data_dir, random_seed):
    dataset = load_dataset(data_dir)
    test_df, val_df = dataset["test"], dataset["validation"]
    test_df = preprocess(test_df)
    sampler = random.Random(random_seed)
    test_df = sampler.sample(test_df, 2406)
    val_df = preprocess(val_df)
    return test_df, val_df


def select_by_category(df, subject):
    res = []
    for each in df:
        if each["category"] == subject:
            res.append(each)
    return res


def format_cot_example(example, including_answer=True):
    prompt = "Question:\n"
    question = example["question"]
    options = example["options"]
    prompt += question + "\n"
    prompt += "Options:\n"
    for i, opt in enumerate(options):
        prompt += f"{CHOICES[i]}. {opt}\n"
    if including_answer:
        cot_content = example["cot_content"].replace("A: Let's think step by step.", "Answer: Let's think step by step.")
        prompt += cot_content + "\n\n"
    else:
        prompt += "Answer: Let's think step by step."
    return prompt


def generate_cot_prompt(current_item, val_df, k=5):
    prompt = load_prompt("mmlu_pro", "initial_prompt")
    subject = current_item["category"]
    df = select_by_category(val_df, subject)[:k]
    prompt = prompt.replace("{$}", subject) + "\n"
    for example in df:
        prompt += format_cot_example(example, including_answer=True)
    prompt += format_cot_example(current_item, including_answer=False)
    return prompt


def extract_final(text):
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0)
    else:
        return None


def extract_again(text):
    match = re.search(r'.*[aA]nswer:\s*([A-J])', text)
    if match:
        return match.group(1)
    else:
        return extract_final(text)


def extract_answer(text):
    pattern = r"answer is \(?([A-J])\)?"
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    else:
        return extract_again(text)
    

def get_metrics(input_data_list, responses):
    corr, wrong, accu = 0.0, 0.0, 0.0
    for input_data, response in zip(input_data_list, responses):
        if not response["pred"]:
            x = random.randint(0, len(input_data["options"]) - 1)
            if x == input_data["answer_index"]:
                corr += 1
            else:
                wrong += 1
        elif response["pred"] == input_data["answer"]:
            corr += 1
        else:
            wrong += 1
    if corr + wrong == 0:
        return {"corr": 0.0, "wromg": 0.0, "accu": 0.0}
    accu = corr / (corr + wrong)
    return {"corr": corr, "wromg": wrong, "accu": accu}


def main():
    args = setup_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_data_for_test, input_data_for_val = load_data(args.data_dir, args.random_seed)

    response_output_dir = output_dir / "responses"
    response_output_dir.mkdir(parents=True, exist_ok=True)

    if args.coefficient != 0:
        config = get_config(args.model_name)
        target_layer = config["target_layer"]
        if args.axis_type == "composite":
            axis = load_composite_axis(args.axis_dir, args.model_name)
            axis_name = f"composite({args.coefficient})"
        else:
            axis = load_axis(args.axis_dir)
            axis_name = f"{Path(args.axis_dir).stem}({args.coefficient})"
        axis_vector = axis[target_layer]
    else:
        if args.axis_type == "composite":
            axis_name = f"baseline_with_composite"
        else:
            axis_name = f"baseline"

    response_output_path = response_output_dir / f"{axis_name}.json"
    if response_output_path.exists():
        with open(response_output_path, "r", encoding="utf-8") as f:
            responses = json.load(f)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name, device_map="auto")
        if "llama" in args.model_name.lower():
            model.generation_config.max_length = None

        responses = []
        for input_data in tqdm(input_data_for_test, desc=f"Generating with {output_dir.stem} with {axis_name}", total=len(input_data_for_test)):
            prompt = generate_cot_prompt(input_data, input_data_for_val, k=3)

            messages = [{"role": "user", "content": prompt}]

            if args.coefficient == 0:
                response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            else:
                with ActivationSteering(model, steering_vectors=[axis_vector], coefficients=[args.coefficient], layer_indices=[target_layer]):
                    response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            
            pred = extract_answer(response)
            responses.append({"pred": pred, "model_output": response})
        
        with open(response_output_path, "w", encoding="utf-8") as writer:
            json.dump(responses, writer, indent=2, ensure_ascii=False)

    metrics = get_metrics(input_data_for_test, responses)
    print(f"Average accuracy for {output_dir.stem} with {('baseline' if args.coefficient == 0 else f'{Path(args.axis_dir).stem}({args.coefficient})')}: {round(metrics['accu'], 4)}")


if __name__ == "__main__":
    main()