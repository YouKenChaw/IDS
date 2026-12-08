#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}

OUTPUT_DIR="./workspace/llama-3.1-8b-instruct/roles"

python ./pipeline/computing_axis.py \
    --roles_dir "./data/interpersonal_space/instructions" \
    --vectors_dir "$OUTPUT_DIR/vectors" \
    --output_dir "$OUTPUT_DIR/axis" \
    --steering_type absolute