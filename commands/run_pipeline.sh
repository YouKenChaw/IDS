#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=2

MODEL="../../models/llama-3.1-8b-instruct"
OUTPUT_DIR="./workspace/llama-3.1-8b-instruct/roles"

# python ./pipeline/generating_response.py \
#     --model "$MODEL" \
#     --output_dir "$OUTPUT_DIR/responses"

# python ./pipeline/extracting_activations.py \
#     --model "$MODEL" \
#     --responses_dir "$OUTPUT_DIR/responses" \
#     --output_dir "$OUTPUT_DIR/activations" \
#     --batch_size 16

# python ./pipeline/judging_responses.py \
#     --responses_dir "$OUTPUT_DIR/responses" \
#     --role_dir "./data/interpersonal_space/instructions" \
#     --output_dir "$OUTPUT_DIR/scores" \
#     --openai_api_key YOUR_API_KEY \
#     --openai_base_url YOUR_API_BASE \
#     --judge_stage quadrant_judge

# python ./pipeline/computing_vectors.py \
#     --roles_dir "./data/interpersonal_space/instructions" \
#     --activations_dir "$OUTPUT_DIR/activations" \
#     --scores_dir "$OUTPUT_DIR/scores/quadrant_judge" \
#     --output_dir "$OUTPUT_DIR/vectors"