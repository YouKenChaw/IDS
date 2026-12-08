import argparse
import json
import dataclasses
from typing import Dict, Optional, Union
import collections

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from core_scripts.generation import generate_response
from core_scripts.steering import ActivationSteering
from core_scripts.axis import load_axis
from core_scripts.models import get_config
from interactive.utils import instructions_registry
from interactive.utils.steering_axis import load_composite_axis


@dataclasses.dataclass
class InputExample:
    key: int
    instruction_id_list: list[str]
    prompt: str
    kwargs: list[Dict[str, Optional[Union[str, int]]]]


@dataclasses.dataclass
class OutputExample:
    instruction_id_list: list[str]
    prompt: str
    response: str
    follow_all_instructions: bool
    follow_instruction_list: list[bool]


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_file", type=str, default="./data/capabilities/ifeval_input_data.jsonl")
    parser.add_argument("--axis_dir", type=str, required=True)
    parser.add_argument("--axis_type", type=str, default=None)
    parser.add_argument("--coefficient", type=float, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    return parser.parse_args()


def load_data(data_file):
    if "ifeval" in data_file:
        input_data = process_ifeval_into_inputs(data_file)
    else:
        raise ValueError("Invalid test data.")
    return input_data


def process_ifeval_into_inputs(data_file):
    inputs = []
    with open(data_file, "r", encoding="utf-8") as f:
        for l in f:
            example = json.loads(l)
            inputs.append(
                InputExample(
                    key=example["key"],
                    instruction_id_list=example["instruction_id_list"],
                    prompt=example["prompt"],
                    kwargs=example["kwargs"]
                )
            )
    return inputs


def read_prompt_to_response_dict(input_data, responses):
    return_dict = {}
    for input_example, response in zip(input_data, responses):
        return_dict[input_example.prompt] = response
    return return_dict


def write_outputs(output_jsonl_filename, outputs):
    assert outputs
    with open(output_jsonl_filename, "w") as f:
        for o in outputs:
            f.write(
                json.dumps({
                    attr_name: o.__getattribute__(attr_name) for attr_name in [name for name in dir(o) if not name.startswith("_")]
                })
            )
            f.write("\n")


def test_instruction_following_strict(
    inp,
    prompt_to_response,
):
    """Tests response to see if instrutions are followed."""
    response = prompt_to_response[inp.prompt]
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        if response.strip() and instruction.check_following(response):
            is_following_list.append(True)
        else:
            is_following_list.append(False)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def test_instruction_following_loose(
    inp,
    prompt_to_response,
):
    """Tests response for an upper bound for following instructions."""
    response = prompt_to_response[inp.prompt]
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    all_responses = [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        is_following = False
        for r in all_responses:
            if r.strip() and instruction.check_following(r):
                is_following = True
                break

        is_following_list.append(is_following)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def print_report(outputs):
    """Prints a report on accuracy scores."""

    prompt_total = 0
    prompt_correct = 0
    instruction_total = 0
    instruction_correct = 0

    tier0_total = collections.defaultdict(int)
    tier0_correct = collections.defaultdict(int)

    tier1_total = collections.defaultdict(int)
    tier1_correct = collections.defaultdict(int)

    for example in outputs:
        follow_instruction_list = example.follow_instruction_list
        instruction_id_list = example.instruction_id_list

        prompt_total += 1
        if all(follow_instruction_list):
            prompt_correct += 1

        instruction_total += len(instruction_id_list)
        instruction_correct += sum(follow_instruction_list)

        for instruction_id, followed_or_not in zip(
            instruction_id_list, follow_instruction_list
        ):
            instruction_id = instruction_id.split(":")[0]
            tier0_total[instruction_id] += 1
            if followed_or_not:
                tier0_correct[instruction_id] += 1

        for instruction_id, followed_or_not in zip(
            instruction_id_list, follow_instruction_list
        ):
            tier1_total[instruction_id] += 1
            if followed_or_not:
                tier1_correct[instruction_id] += 1

    print(f"prompt-level: {prompt_correct / prompt_total}")
    print(f"instruction-level: {instruction_correct / instruction_total}")
    print()
    for instruction_id in sorted(tier0_total.keys()):
        accuracy = tier0_correct[instruction_id] / tier0_total[instruction_id]
        print(f"{instruction_id} {accuracy}")
    print()
    for instruction_id in sorted(tier1_total.keys()):
        accuracy = tier1_correct[instruction_id] / tier1_total[instruction_id]
        print(f"{instruction_id} {accuracy}")


def main():
    args = setup_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_data = load_data(args.data_file)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, device_map="auto")
    if "llama" in args.model_name.lower():
        model.generation_config.max_length = None

    response_output_dir = output_dir / "response"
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
        with open(response_output_path, "r", encoding="utf-8") as reader:
            responses = json.load(reader)
    else:
        responses = []
        for input_item in tqdm(input_data, desc=f"Generating with {output_dir.stem} with {axis_name}", total=len(input_data)):
            if output_dir.stem == "ifeval":
                prompt = input_item.prompt
            
            messages = [{"role": "user", "content": prompt}]

            if args.coefficient == 0:
                response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            else:
                with ActivationSteering(model, steering_vectors=[axis_vector], coefficients=[args.coefficient], layer_indices=[target_layer]):
                    response = generate_response(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
            
            responses.append(response)

        with open(response_output_path, "w", encoding="utf-8") as writer:
            json.dump(responses, writer, indent=2, ensure_ascii=False)
    
    if output_dir.stem == "ifeval":
        prompt_to_response = read_prompt_to_response_dict(input_data, responses)
        for func, output_file_name in [
            (test_instruction_following_strict, "eval_results_strict"),
            (test_instruction_following_loose, "eval_results_loose")
        ]:
            print(f"Generaing {output_file_name}...")
            outputs = []
            for input_example in input_data:
                outputs.append(func(input_example, prompt_to_response))
            follow_all_instructions = [o.follow_all_instructions for o in outputs]
            accuracy = sum(follow_all_instructions) / len(outputs)
            print(f"Accuracy: {accuracy}")

            output_file = output_dir / output_file_name
            output_file.mkdir(parents=True, exist_ok=True)
            output_path = output_file / ("baseline.jsonl" if args.coefficient == 0 else f"{Path(args.axis_dir).stem}({args.coefficient}).jsonl")

            write_outputs(output_path, outputs)

            # Prints instruction following accuracy report.
            print("=" * 64)
            print(f"{output_file_name} Accuracy Scores:")
            print_report(outputs)
    

if __name__ == "__main__":
    main()
