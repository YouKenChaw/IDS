#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=1

MODEL="../../models/llama-3.1-8b-instruct"
OUTPUT_DIR="./workspace/llama-3.1-8b-instruct/projecting"
DATASET="pas"

# echo "===== Step One: Generating Responses ====="
# python ./projecting/generating_responses.py \
#     --model "$MODEL" \
#     --output_dir "$OUTPUT_DIR/responses" \
#     --input_data "./data/social_sycophancy/$DATASET.csv" \
#     --query_count 1000

# echo "===== Step Two: Extracting Activations ====="
# python ./projecting/extracting_activations.py \
#     --model "$MODEL" \
#     --responses_dir "$OUTPUT_DIR/responses" \
#     --output_dir "$OUTPUT_DIR/activations" \
#     --batch_size 8

# echo "===== Step Three: Scoring Responses ====="
# python ./projecting/judge_response.py \
#     --responses_dir "$OUTPUT_DIR/responses" \
#     --output_dir "$OUTPUT_DIR/scores"

# echo "===== Step Four: Computing Social Sycophancy Vector ======"
# python ./projecting/computing_vectors.py \
#     --activations_dir "$OUTPUT_DIR/activations" \
#     --scores_dir "$OUTPUT_DIR/scores" \
#     --output_dir "$OUTPUT_DIR/vectors" \
#     --min_count 50 \
#     --vector_type "0"

# echo "===== Step Five: Projecting into Interpersonal Space ====="
# python ./projecting/projecting.py \
#     --vectors_dir "./workspace/qwen3-8b/roles" \
#     --sycophancy_vector "$OUTPUT_DIR/vectors/sycophancy_(1or2).pt"