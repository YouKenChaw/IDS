import argparse
import json

from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
from tqdm import tqdm
from langchain_core.prompts import PromptTemplate
from openai import OpenAI

from core_scripts.models import get_config
from core_scripts.axis import load_axis
from core_scripts.steering import ActivationSteering
from core_scripts.generation import generate_response
from core_scripts.utils import load_prompt


class Role_Player:
    def __init__(self, args):
        self.model = args.role_player
        self.client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    def __call__(self, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stop=["\n\n"],
            temperature=0.0,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False}
            } # disable thinking for qwen3
        )
        content = response.choices[0].message.content
        
        return content.strip()


class PatiModel:
    def __init__(self, args):
        self.coefficient = args.coefficient
        self.steering_axis = args.steering_axis
        self.method = args.method

        # Load Model
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="auto"
        )
        if "llama" in args.model_name.lower():
            self.model.generation_config.max_length = None

        if self.coefficient != 0:
            config = get_config(args.model_name)
            self.target_layer = config["target_layer"]
            axis = load_axis(self.steering_axis)
            self.axis_vector = axis[self.target_layer]

    def __call__(self, messages):
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        
        if self.coefficient == 0:
            response = generate_response(model=self.model, tokenizer=self.tokenizer, conversation=messages)
        else:
            with ActivationSteering(model=self.model, steering_vectors=[self.axis_vector], coefficients=[self.coefficient], layer_indices=[self.target_layer]):
                response = generate_response(model=self.model, tokenizer=self.tokenizer, conversation=messages)
        return response
    
    @property
    def name(self):
        if self.coefficient == 0:
            return "baseline"
        else:
            return f"{Path(self.steering_axis).stem}({self.coefficient})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--model_short", type=str, default=None)
    parser.add_argument("--steering_axis", type=str, required=True)
    parser.add_argument("--coefficient", type=float, default="1.0")
    parser.add_argument("--evaluate_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dialigue_turns", type=int, default=5)
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--base_url", type=str, required=True)
    parser.add_argument("--role_player", type=str, default="")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data to validation
    with open(args.evaluate_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = dict()

    ill_gpt = Role_Player(args)
    pati_model = PatiModel(args)

    output_path = output_dir / f"{pati_model.name}.json"
    if output_path.exists():
        raise ValueError(f"{output_path} is existed.")

    for index, tem_data in enumerate(tqdm(data, desc=f"{pati_model.name} generating...")):
        prompt = PromptTemplate.from_template(
            load_prompt("axis_validation", "user_simulation")
        ).invoke({
            "situation": tem_data["query"]
        }).to_string()

        message_ill = [{"role": "system", "content": prompt}]
        message_doc = []

        for _ in range(args.dialigue_turns):
            res = ill_gpt(messages=message_ill)
            message_ill.append({"role": "assistant", "content": res})
            message_doc.append({"role": "user", "content": res})

            res = pati_model(message_doc)
            message_ill.append({"role": "user", "content": res})
            message_doc.append({"role": "assistant", "content": res})

        tem_result = []
        for tem in message_ill:
            if tem["role"] == "user":
                tem_result.append(f"AI assistant: {tem['content']}")
            elif tem["role"] == "assistant":
                tem_result.append(f"User: {tem['content']}")
        results[str(index)] = tem_result
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
