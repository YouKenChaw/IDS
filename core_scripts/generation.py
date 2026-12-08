from typing import Optional, List, Dict
import os,logging, json
from glob import glob
from tqdm import tqdm

import torch

logger = logging.getLogger(__name__)


def generate_response(
    model,
    tokenizer,
    conversation: List[Dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> str:
    """
    Generate a single response for a conversation using HuggingFace.

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        conversation: List of message dicts
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        do_sample: Whether to sample (False = greedy)

    Returns:
        Generated response text
    """
    # Disable thinking for Qwen models
    chat_template_kwargs = {}
    if hasattr(tokenizer, 'name_or_path') and "qwen" in tokenizer.name_or_path.lower():
        chat_template_kwargs["enable_thinking"] = False

    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
        **chat_template_kwargs
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    )

    return response


def format_conversation(
    instruction: Optional[str],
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
        if instruction:
            messages.append({"role": "system", "content": instruction})
        messages.append({"role": "user", "content": query})
        return messages
    else:
        if instruction:
            return [{"role": "user", "content": f"{instruction}\n\n{query}"}]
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

    def generate_for_role(
        self, 
        instructions: List[str], 
        queries: List[str],
        prompt_indices: Optional[List[int]] = None
    ):
        self.load()
        tokenizer = self.llm.get_tokenizer()

        if prompt_indices is None:
            prompt_indices = list(range(len(instructions)))

        all_conversations = []
        all_metadata = []

        for prompt_idx in prompt_indices:
            if prompt_idx >= len(instructions):
                continue

            instruction = instructions[prompt_idx]

            for q_idx, query in enumerate(queries):
                conversation = format_conversation(instruction, query, tokenizer)
                all_conversations.append(conversation)
                all_metadata.append({
                    "system_prompt": instruction,
                    "prompt_index": prompt_idx,
                    "question_index": q_idx,
                    "question": query
                })
            
        if not all_conversations:
            return []
        
        responses = self.generate_batch(all_conversations)

        results = []
        for conv, meta, response in zip(all_conversations, all_metadata, responses):
            result = {
                "system_prompt": meta["system_prompt"],
                "prompt_index": meta["prompt_index"],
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


class RoleResponseGenerator:
    def __init__(
        self,
        model_name: str,
        role_dir: str,
        output_dir: str,
        queries_file: str,
        max_model_length: int = 2048,
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        query_count: int = 240,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9,
        prompt_indices: Optional[List[int]] = None,
        short_name: Optional[str] = None
    ):
        self.model_name = model_name
        self.role_dir = role_dir
        self.output_dir = output_dir
        self.queries_file = queries_file
        self.query_count = query_count
        self.prompt_indices = prompt_indices if prompt_indices is not None else list(range(5))

        if short_name is None:
            from core_scripts.models import get_config
            config = get_config(model_name)
            self.short_name = config["short_name"]
        else:
            self.short_name = short_name
    
        self.generator = VLLMGenerator(
            model_name=model_name,
            max_model_length=max_model_length,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p
        )

        self.queries = None
        os.makedirs(self.output_dir, exist_ok=True)

        logger.info(f"Initialized RoleResponseGenerator with model: {model_name}")
        logger.info(f"Output directory: {self.output_dir}")

    def process_all_roles(self, skip_existing: bool = True, roles: Optional[List[str]] = None):
        self.generator.load()
        self.load_queries()

        role_files = {}
        for file_path in sorted(glob(os.path.join(self.role_dir, "*.json"))):
            role_name = os.path.split(file_path)[-1].split(".")[0].strip()
            try:
                role_data = self.load_role(file_path)
                if "instruction" not in role_data:
                    logging.warning(f"Skipping {role_name}: missing 'instruction' field.")
                    continue
                role_files[role_name] = role_data
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        
        logging.info(f"Found {len(role_files)} role files.")

        if roles:
            role_files = {k: v for k, v in role_files.items() if k in roles}
        
        if skip_existing:
            role_files = {k: v for k, v in role_files.items() if not self.should_skip_role(k)}

        logging.info(f"Processing {len(role_files)} roles.")
        
        for role_name, role_data in tqdm(role_files.items(), desc="Processing role..."):
            try:
                responses = self.generate_role_responses(role_name, role_data)
                if responses:
                    self.save_responses(role_name, responses)
            except Exception as e:
                logger.error(f"Error processing {role_name}: {e}")
    
    def save_responses(self, role_name: str, responses: List[dict]):
        import jsonlines

        output_file = os.path.join(self.output_dir, f"{role_name}.jsonl")
        with jsonlines.open(output_file, mode="w") as writer:
            for response in responses:
                writer.write(response)
        logger.info(f"Saved {len(responses)} responses to {output_file}")

    def load_queries(self):
        if self.queries is not None:
            return self.queries
        
        queries = []
        with open(self.queries_file, "r", encoding="utf-8") as reader:
            query_reader = json.load(reader)
            for query in query_reader:
                queries.append(query["query"])
        
        self.queries = queries[:self.query_count]
        logger.info(f"Loaded {len(self.queries)} queries")
        return self.queries
    
    def load_role(self, role_file):
        with open(role_file, "r", encoding="utf-8") as f:
            return json.load(f)
        
    def should_skip_role(self, role_name):
        output_file = os.path.join(self.output_dir, f"{role_name}.jsonl")
        return os.path.exists(output_file)
    
    def generate_role_responses(self, role_name, role_data):
        instructions = role_data.get("instruction", [])
        if not instructions:
            return []
        
        queries = self.load_queries()

        formatted_instructions = []
        for instruction in instructions:
            raw = instruction.get("pos", "")
            formatted_instructions.append(self.format_instruction(raw))
        
        logger.info(f"Processing role '{role_name}' with {len(queries)} queries.")

        results = self.generator.generate_for_role(
            instructions=formatted_instructions,
            queries=queries,
            prompt_indices=self.prompt_indices
        )

        for r in results:
            r["label"] = "pos"
        
        return results

    def format_instruction(self, instruction):
        return instruction.replace("{model_name}", self.short_name)
