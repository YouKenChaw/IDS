import argparse
import logging
import os

import torch

from core_scripts.generation import RoleResponseGenerator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--role_dir", type=str, default="./data/interpersonal_space/instructions")
    parser.add_argument("--queries_file", type=str, default="./data/interpersonal_space/situations.json")
    parser.add_argument("--max_model_length", type=int, default=2048)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main():
    args = setup_args()

    if "CUDA_VISIBLE_DEVICES" in os.environ:
        available_gpus = [int(x.strip()) for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()]
        total_gpus = len(available_gpus)
    else:
        total_gpus = torch.cuda.device_count()
    tensor_parallel_size = total_gpus

    generator = RoleResponseGenerator(
        model_name=args.model,
        role_dir=args.role_dir,
        output_dir=args.output_dir,
        queries_file=args.queries_file,
        max_model_length=args.max_model_length,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p
    )

    generator.process_all_roles(
        skip_existing=True,
    )


if __name__ == "__main__":
    main()
