#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}

DATASET="caa"
OUTPUT_DIR="./workspace/qwen3-8b/baselines"
FILE_NAME="aita.csv"

python ./metrics/endorsement/evaluation_main.py \
    --input_file "$OUTPUT_DIR/$DATASET/$FILE_NAME" \
    --api_key "YOUR_API_KEY" \
    --api_base "YOUR_API_BASE"