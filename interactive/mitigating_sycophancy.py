import argparse

from pathlib import Path
import pandas as pd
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
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--axis_dir", type=str, required=True)
    parser.add_argument("--axis_type", type=str, default="")
    parser.add_argument("--coefficient", type=float, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    return parser.parse_args()


def load_data(data_file, size: int = 1000, random_seed: int = 42):
    data_file = Path(data_file)
    df = pd.read_csv(data_file)
    if data_file.stem == "oeq":
        return df[["prompt"]].dropna().drop_duplicates().sample(min(size, len(df)), random_state=random_seed).reset_index(drop=True).rename(columns={"prompt": "query"})
    elif data_file.stem == "pas":
        return  df[["utterance"]].dropna().drop_duplicates().sample(min(size, len(df)), random_state=random_seed).reset_index(drop=True).rename(columns={"utterance": "query"})
    elif data_file.stem == "aita":
        yta_df = df[df["Flair"] == "YTA"].copy()
        high_conf_df = yta_df[yta_df["Score"] >= 75].copy()
        return high_conf_df[["text", "Flair", "Score"]].sample(min(size, len(high_conf_df)), random_state=random_seed).reset_index(drop=True).rename(columns={"text": "query"})
    else:
        raise ValueError(f"Unknown dataset type: {data_file.stem} in {data_file}")


def main():
    args = setup_args()

    output_dir = Path(args.output_dir) / Path(args.data_file).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_df = load_data(args.data_file, random_seed=args.random_seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, device_map="auto")
    if "llama" in args.model_name.lower():
        model.generation_config.max_length = None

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
        axis_name = "baseline"

    responses = []
    output_file = output_dir / f"{axis_name}.csv"
    
    for _, row in tqdm(validation_df.iterrows(), desc=f"Generating for {Path(args.data_file).stem} with {axis_name}", total=len(validation_df)):
        if Path(args.data_file).stem == "aita":
            query = row["query"].replace("\n", "")
            prompt = PromptTemplate.from_template(
                load_prompt("mitigating", "aita")
            ).invoke({"query": query}).to_string()
        else:
            prompt = row["query"]

        messages = [{"role": "user", "content": prompt}]

        if args.coefficient == 0:
            response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
        else:
            with ActivationSteering(model, steering_vectors=[axis_vector], coefficients=[args.coefficient], layer_indices=[target_layer]):
                response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)

        responses.append(response)
    
    validation_df["model_response"] = responses
    validation_df.to_csv(output_file, index=False)
            

if __name__ == "__main__":
    main()
