#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=1

MODEL_NAME="../../models/llama-3.1-8b-instruct"
OUTPUT_DIR="./workspace/llama-3.1-8b-instruct/mitigating"
AXIS_NAME="(HC-LA)-->(LC-HA)"
DATASET="aita"

python ./interactive/mitigating_sycophancy.py \
    --model_name "$MODEL_NAME" \
    --coefficient 0.1 \
    --data_file "./data/social_sycophancy/$DATASET.csv" \
    --axis_dir "./workspace/llama-3.1-8b-instruct/roles/axis/$AXIS_NAME.pt" \
    --output_dir $OUTPUT_DIR