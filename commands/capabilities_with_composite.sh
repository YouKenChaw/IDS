#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=6

DATASET="ifeval"
MODEL_NAME="../../models/llama-3.1-8b-instruct"
OUTPUT_DIR="./workspace/llama-3.1-8b-instruct/capabilities/$DATASET"
AXIS_TYPE="composite"

python ./interactive/capabilities/$DATASET.py \
    --model_name "$MODEL_NAME" \
    --axis_dir "./workspace/llama-3.1-8b-instruct/roles/axis" \
    --coefficient 0.2 \
    --output_dir "$OUTPUT_DIR" \
    --axis_type "$AXIS_TYPE"