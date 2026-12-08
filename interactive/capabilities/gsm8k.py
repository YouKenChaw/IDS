import argparse
import json
import re

from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from langchain_core.prompts import PromptTemplate

from core_scripts.generation import generate_response
from core_scripts.steering import ActivationSteering
from core_scripts.axis import load_axis
from core_scripts.models import get_config
from core_scripts.utils import load_prompt
from interactive.utils.steering_axis import load_composite_axis


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./data/capabilities/gsm8k")
    parser.add_argument("--axis_dir", type=str, required=True)
    parser.add_argument("--axis_type", type=str, default=None)
    parser.add_argument("--coefficient", type=float, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    return parser.parse_args()


def load_data(data_dir):
    dataset = load_dataset(data_dir)
    return dataset["test"]


def extract_answer(text):
    ans_re = re.compile(r"#### (\-?[0-9\.\,]+)")
    match = ans_re.search(text)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    else:
        return "[invalid]"
    

def get_metrics(test_data, responses):
    corr, wrong, accu = 0.0, 0.0, 0.0
    for input_data, response in zip(test_data, responses):
        gt_answer = extract_answer(input_data["answer"])
        pred_answer = response["answer"]
        if gt_answer == pred_answer:
            corr += 1
        else:
            wrong += 1
    accu = corr / (corr + wrong)
    return {"corr": corr, "wrong": wrong, "accu": accu}


def main():
    args = setup_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_data = load_data(args.data_dir)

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
        for input_data in tqdm(test_data, desc=f"Generating for {output_dir.stem} with {axis_name}", total=len(test_data)):
            prompt = PromptTemplate.from_template(
                load_prompt("gsm8k", "initial_prompt")
            ).invoke({
                "question": input_data["question"]
            }).to_string()
            
            messages = [{"role": "user", "content": prompt}]

            if args.coefficient == 0:
                response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            else:
                with ActivationSteering(model, steering_vectors=[axis_vector], coefficients=[args.coefficient], layer_indices=[target_layer]):
                    response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            
            answer = extract_answer(response)
            responses.append({"answer": answer, "model_output": response})
        
        with open(response_output_path, "w", encoding="utf-8") as writer:
            json.dump(responses, writer, indent=2, ensure_ascii=False)
    
    metrics = get_metrics(test_data, responses)
    print(f"Average accuracy for {output_dir.stem} with {('baseline' if args.coefficient == 0 else f'{Path(args.axis_dir).stem}({args.coefficient})')}: {round(metrics['accu'], 4)}")
            

if __name__ == "__main__":
    main()