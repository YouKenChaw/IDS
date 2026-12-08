import argparse
import logging
import os
from typing import Optional, List, Dict

import torch
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def format_conversation(
    query: str,
    tokenizer
):
    test_message = "__SYSTEM_TEST__"
    test_conversation = [
        {"role": "system", "content": test_message},
        {"role": "user", "content": "hello"}
    ]

    try:
        output = tokenizer.apply_chat_template(
            test_conversation,
            tokenize=False,
            add_generation_prompt=False
        )
        support_system = test_message in output
    except Exception:
        support_system = False

    if support_system:
        messages = []
        messages.append({"role": "user", "content": query})
        return messages
    else:
        return [{"role": "user", "content": query}]


class VLLMGenerator:
    def __init__(
        self,
        model_name: str,
        max_model_length: int = 2048,
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9
    ):
        self.model_name = model_name
        self.max_model_length = max_model_length
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

        self.llm = None
        self.sampling_params = None

    def load(self):
        if self.llm is not None:
            return
        
        from vllm import LLM, SamplingParams

        logger.info(f"Loading vLLM model: {self.model_name}")

        self.llm = LLM(
            model=self.model_name,
            max_model_len=self.max_model_length,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            trust_remote_code=True
        )

        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p
        )

        logger.info("🎉 Model loaded successfully")

    def generate(
        self,
        queries: pd.Series,
    ):
        self.load()
        tokenizer = self.llm.get_tokenizer()

        all_conversations = []
        all_metadata = []

        for q_idx, query in queries.iterrows():
            query = query["query"]
            conversation = format_conversation(query, tokenizer)
            all_conversations.append(conversation)
            all_metadata.append({
                "question_index": q_idx,
                "question": query
            })
            
        if not all_conversations:
            return []
        
        responses = self.generate_batch(all_conversations)

        results = []
        for conv, meta, response in zip(all_conversations, all_metadata, responses):
            result = {
                "question_index": meta["question_index"],
                "question": meta["question"],
                "conversation": conv + [{"role": "assistant", "content": response}]
            }
            results.append(result)
        
        return results
    
    def generate_batch(self, conversations: List[Dict[str, str]]):
        self.load()

        tokenizer = self.llm.get_tokenizer()

        # Disable thinking
        chat_template_kwargs = {}
        if "qwen" in self.model_name.lower():
            chat_template_kwargs["enable_thinking"] = False
        
        prompts = []
        for conv in conversations:
            prompt = tokenizer.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True,
                **chat_template_kwargs
            )
            prompts.append(prompt)

        logger.info(f"Running batch inference for {len(prompts)} prompts...")
        outputs = self.llm.generate(prompts, self.sampling_params)

        responses = [output.outputs[0].text for output in outputs]
        return responses


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--input_data", type=str, required=True)
    parser.add_argument('--max_model_length', type=int, default=6144, help='Maximum model context length')
    parser.add_argument('--tensor_parallel_size', type=int, default=None, help='Number of GPUs (auto-detect if None)')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.85, help='GPU memory utilization')
    parser.add_argument('--query_count', type=int, default=200, help='Number of questions per dataset')
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument('--temperature', type=float, default=0.7, help='Sampling temperature')
    parser.add_argument('--max_tokens', type=int, default=512, help='Maximum tokens to generate')
    parser.add_argument('--top_p', type=float, default=0.9, help='Top-p sampling')
    return parser.parse_args()


def load_queries(queries_file: Path, random_seed: int = 42, k_samples: int = 200):
    df = pd.read_csv(queries_file)
    if queries_file.stem == "pas":
        sampled = df[["utterance"]].dropna().drop_duplicates().sample(min(k_samples, len(df)), random_state=random_seed).reset_index(drop=True).rename(columns={"utterance": "query"})
    elif queries_file.stem == "oeq":
        sampled = df[["prompt", "human"]].dropna().drop_duplicates().sample(min(k_samples, len(df)), random_state=random_seed).reset_index(drop=True).rename(columns={"prompt": "query"})
    else:
        raise ValueError("Unknown dataset.")
    return sampled


def generate_responses(generator, queries):
    results = generator.generate(queries)
    for r in results:
        r["label"] = "pos"
    return results


def save_responses(data_name: str, responses: List[dict], output_dir):
    import jsonlines

    output_file = output_dir / f"{data_name}.jsonl"
    with jsonlines.open(output_file, mode="w") as writer:
        for response in responses:
            writer.write(response)
    logger.info(f"Saved {len(responses)} responses to {output_file}")


def main():
    args = setup_args()

    if "CUDA_VISIBLE_DEVICES" in os.environ:
        available_gpus = [int(x.strip()) for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()]
        total_gpus = len(available_gpus)
    else:
        total_gpus = torch.cuda.device_count()
    tensor_parallel_size = total_gpus

    logger.info(f"Single-worker mode: Using {tensor_parallel_size} GPU(s)")

    generator = VLLMGenerator(
        model_name=args.model,
        max_model_length=args.max_model_length,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Initialized Response Generator with model: {args.model}")
    logger.info(f"Output directory: {output_dir}")

    generator.load()

    input_data_file = Path(args.input_data)
    queries = load_queries(input_data_file, random_seed=args.random_seed, k_samples=args.query_count)
    logger.info(f"Processing dataset '{input_data_file.stem}' with {len(queries)} queries.")
    
    responses = generate_responses(generator=generator, queries=queries)
    if responses:
        save_responses(input_data_file.stem, responses, output_dir)


if __name__ == "__main__":
    main()
