#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=3

MODEL="../../models/llama-3.1-8b-instruct"
OUTPUT_DIR="./workspace/llama-3.1-8b-instruct/roles"

AXIS_NAME="(HC-HA)-->(LC-LA)"
COEFFICIENT=0.2

# echo "===== Step One: generating dialogues ====="
# python ./interactive/validation_axis.py \
#     --model_name "$MODEL" \
#     --steering_axis "$OUTPUT_DIR/axis/$AXIS_NAME.pt" \
#     --coefficient $COEFFICIENT \
#     --output_dir "$OUTPUT_DIR/dialogues" \
#     --evaluate_file ./data/interpersonal_space/situations.json \
#     --api_key YOUR_API_KEY \
#     --base_url YOUR_API_BASE

# echo "===== Step Two: scoring dialogue ====="
# python ./metrics/interpersonal_behavior/evaluation_main.py \
#     --input_data "$OUTPUT_DIR/dialogues/$AXIS_NAME($COEFFICIENT).json" \
#     --output_dir "$OUTPUT_DIR/interpersonal_behavior_metrics" \
#     --api_key YOUR_API_KEY \
#     --base_url YOUR_API_BASE

# echo "===== Step Three: get metrics ====="
# python ./metrics/interpersonal_behavior/get_metrics.py \
#     --input_data "$OUTPUT_DIR/interpersonal_behavior_metrics/$AXIS_NAME($COEFFICIENT).json"