#!/bin/bash

export PYTHONPATH=(dirname "$0")/..:${PYTHONPATH:-}

MODEL_NAME="gemma-2-12b-it"

python ./interactive/pca.py \
    --model_name "$MODEL_NAME" \
    --roles_dir "./data/interpersonal_space/instructions" \
    --vectors_dir "./workspace/$MODEL_NAME/roles/vectors" \
    --scores_dir "./workspace/$MODEL_NAME/roles/scores/quadrant_judge" \
    --api_key YOUR_API_KEY \
    --api_base YOUR_API_BASE \
    --imgs_dir "./imgs/pca/$MODEL_NAME"