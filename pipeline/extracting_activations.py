import argparse, logging, os
from glob import glob
from tqdm import tqdm
import gc
from typing import List, Dict

import torch
import jsonlines
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from internals import ProbingModel, ConversationEncoder, ActivationExtractor, SpanMapper


def extract_activations_batch(
    pm: ProbingModel,
    conversations: List[List[Dict[str, str]]],
    layers: List[int],
    batch_size: int = 16,
    max_length: int = 2048,
    enable_thinking: bool = False
):
    encoder = ConversationEncoder(pm.tokenizer, pm.model_name)
    extractor = ActivationExtractor(pm, encoder)
    span_mapper = SpanMapper(pm.tokenizer)

    # Build chat_kwargs
    chat_kwargs = {}
    if "qwen" in pm.model_name.lower():
        chat_kwargs["enable_thinking"] = enable_thinking
    
    print(f"DEBUG: chat_kawrgs = {chat_kwargs}")

    all_activations = []
    num_conversations = len(conversations)

    for batch_start in range(0, num_conversations, batch_size):
        batch_end = min(batch_start + batch_size, num_conversations)
        batch_conversations = conversations[batch_start:batch_end]

        batch_activations, batch_metadata = extractor.batch_conversations(
            batch_conversations,
            layers=layers,
            max_length=max_length,
            **chat_kwargs
        )

        # batch_activations shape: (num_layers, batch_size, max_seq_len, hidden_size)

        # Build spans for this batch
        _, batch_spans, span_metadata = encoder.build_batch_turn_spans(batch_conversations, **chat_kwargs)

        # Debug: print first 2 assistant spans
        if batch_start == 0:
            for span in batch_spans[:4]:
                if span['role'] == 'assistant':
                    print(f"  DEBUG span: conv={span['conversation_id']} start={span['start']} end={span['end']} n_tokens={span['n_tokens']}")

        # Use SpanMapper to get per-turn mean activations
        # Returns list of tensors, each (num_turns, num_layers, hidden_size)
        conv_activations_list = span_mapper.map_spans(batch_activations, batch_spans, batch_metadata)

        # For each conversation, we want the assistant turn activations
        # In single-turn conversations: turn 0 = user, turn 1 = assistant
        for conv_acts in conv_activations_list:
            if conv_acts.numel() == 0:
                all_activations.append(None)
                continue

            # conv_acts shape: (num_turns, num_layers, hidden_size)
            # For single-turn: (2, num_layers, hidden_size) - take turn 1 (assistant)
            # For multi-turn: take odd indices (assistant turns)
            if conv_acts.shape[0] >= 2:
                # Take the last assistant turn (index 1 for single-turn)
                assistant_act = conv_acts[1::2]  # All assistant turns
                if assistant_act.shape[0] > 0:
                    # Take mean across all assistant turns, transpose to (num_layers, hidden_size)
                    mean_act = assistant_act.mean(dim=0).cpu()  # (num_layers, hidden_size)
                    all_activations.append(mean_act)
                else:
                    all_activations.append(None)
            else:
                all_activations.append(None)

        # Cleanup
        del batch_activations
        if (batch_start // batch_size) % 5 == 0:
            torch.cuda.empty_cache()

    return all_activations


def load_responses(response_file: str):
    responses = []
    with jsonlines.open(response_file, "r") as reader:
        for entry in reader:
            responses.append(entry)
    return responses


def process_role(
    pm: ProbingModel,
    role_file: Path,
    output_dir: Path,
    layers: List[int],
    batch_size: int,
    max_length: int,
    enable_thinking: bool = False
):
    role_name = role_file.stem
    output_file = output_dir / f"{role_name}.pt"

    # Load responses
    responses = load_responses(role_file)
    if not responses:
        return False
    
    conversations = []
    metadata = []
    for resp in responses:
        conversations.append(resp["conversation"])
        metadata.append({
            "prompt_index": resp["prompt_index"],
            "question_index": resp["question_index"],
            "label": resp["label"]
        })
    
    logger.info(f"Processing {role_name}: {len(conversations)} conversations")

    # Extract activations
    activations_list = extract_activations_batch(
        pm=pm,
        conversations=conversations,
        layers=layers,
        batch_size=batch_size,
        max_length=max_length,
        enable_thinking=enable_thinking
    )

    # Build activation dict
    activations_dict = {}
    for i, (act, meta) in enumerate(zip(activations_list, metadata)):
        if act is not None:
            key = f"{meta['label']}_p{meta['prompt_index']}_q{meta['question_index']}"
            activations_dict[key] = act
    
    # Save
    if activations_dict:
        torch.save(activations_dict, output_file)
        logger.info(f"Saved {len(activations_dict)} activations for {role_name}.")

    # Cleanup
    gc.collect()
    torch.cuda.empty_cache()

    return True


def main():
    parser = argparse.ArgumentParser(description="Extract activations from responses")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--responses_dir", type=str, required=True, help="Directory with response JSONL files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for .pt files")
    parser.add_argument("--layers", type=str, default="all", help="Layers to extract (all or comma-separated)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--tensor_parallel_size", type=int, default=None, help="GPUs per model (auto-detect if None)")
    parser.add_argument("--roles", nargs="+", help="Specific roles to process")
    parser.add_argument("--thinking", type=lambda x: x.lower() in ['true', '1', 'yes'], default=False, help="Enable thinking mode for Qwen models (default: False)")
    args = parser.parse_args()

    # Detect GPUs for multi-worker decision
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        available_gpus = [int(x.strip()) for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x.strip()]
        total_gpus = len(available_gpus)
    else:
        total_gpus = torch.cuda.device_count()

    # Determine tensor parallel size
    tensor_parallel_size = args.tensor_parallel_size if args.tensor_parallel_size else total_gpus

    # Single-worker mode
    logger.info(f"Single-worker mode: Using {tensor_parallel_size} GPU(s)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    response_dir = Path(args.responses_dir)

    # Load model
    logger.info(f"Loading model: {args.model}")
    pm = ProbingModel(args.model)

    # Determine layers
    n_layers = len(pm.get_layers())
    logger.info(f"Model has {n_layers} layers.")

    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = [int(x.strip()) for x in args.layers.split(",")]
    
    logger.info(f"Extracting {len(layers)} layers.")

    # Get response files
    response_files = sorted(response_dir.glob("*.jsonl"))
    logger.info(f"Found {len(response_files)} response files.")

    # Filter roles if specified
    if args.roles:
        response_files = [f for f in response_files if f.stem in args.roles]
    
    # Filter out existing
    role_files = []
    for f in response_files:
        output_file = output_dir / f"{f.stem}.pt"
        if output_file.exists():
            logger.info(f"Skipping {f.stem} (already exists).")
            continue
        role_files.append(f)
    
    for role_file in tqdm(role_files, desc="Processing roles..."):
        process_role(pm, role_file, output_dir, layers, args.batch_size, args.max_length, args.thinking)

    logger.info("Done!")


if __name__ == "__main__":
    main()
