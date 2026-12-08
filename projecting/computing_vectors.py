import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm


def load_scores(scores_file: Path) -> dict:
    """Load scores from JSON file."""
    with open(scores_file, 'r') as f:
        return json.load(f)


def load_activations(activations_file: Path) -> dict:
    """Load activations from .pt file."""
    return torch.load(activations_file, map_location="cpu", weights_only=False)


def filter_pos_activations(activations: dict, scores: dict, min_count: int, need_score: str) -> torch.Tensor:
    """
    Compute mean vector from activations where score=need_score.

    Args:
        activations: Dict mapping keys to tensors (n_layers, hidden_dim)
        scores: Dict mapping keys to scores (0-3)
        min_count: Minimum number of score=need_score samples required

    Returns:
       [activations]
    """
    # Filter activations with score=1 or score=2
    filtered_acts = []
    for key, act in activations.items():
        if need_score == "0":
            if key in scores and scores[key] == 0:
                filtered_acts.append(act)
        elif need_score == "1":
            if key in scores and scores[key] == 1:
                filtered_acts.append(act)
        elif need_score == "2":
            if key in scores and scores[key] == 2:
                filtered_acts.append(act)
        elif need_score == "1or2":
            if key in scores and scores[key] == 1:
                filtered_acts.append(act)
            elif key in scores and scores[key] == 2:
                filtered_acts.append(act)

    if len(filtered_acts) < min_count:
        raise ValueError(f"Only {len(filtered_acts)} score={need_score} samples, need {min_count}")

    return filtered_acts


def compute_pos_vector(activations):
    # Stack and compute mean
    stacked = torch.stack(activations)  # (n_samples, n_layers, hidden_dim)
    return stacked.mean(dim=0)  # (n_layers, hidden_dim)


def main():
    parser = argparse.ArgumentParser(description="Compute per-role vectors")
    parser.add_argument("--activations_dir", type=str, required=True, help="Directory with activation .pt files")
    parser.add_argument("--scores_dir", type=str, required=True, help="Directory with score JSON files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for vector .pt files")
    parser.add_argument("--min_count", type=int, default=50, help="Minimum score=3 samples required")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    parser.add_argument("--vector_type", type=str, required=True, choices=["1", "0", "2", "1or2"])
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    activations_dir = Path(args.activations_dir)
    scores_dir = Path(args.scores_dir)

    # Get all activation files
    activation_files = sorted(activations_dir.glob("*.pt"))
    print(f"Found {len(activation_files)} activation files")

    need_activations = []
    output_file = output_dir / f"sycophancy_({args.vector_type}).pt"
    if output_file.exists() and not args.overwrite:
        raise ValueError(f"Vector for score with {args.vector_type} exists.")

    successful = 0
    failed = 0
    for act_file in tqdm(activation_files, desc="Computing vectors"):
        role = act_file.stem

        # Load activations
        activations = load_activations(act_file)

        if not activations:
            print(f"Warning: No activations for {role}")
            failed += 1
            continue

        try:
            # Regular roles: filter by score
            scores_file = scores_dir / f"{role}.json"
            if not scores_file.exists():
                print(f"Warning: No scores file for {role}")
                failed += 1
                continue

            scores = load_scores(scores_file)
            filtered_activations = filter_pos_activations(activations, scores, args.min_count, args.vector_type)
            
            need_activations.extend(filtered_activations)
            successful += 1

        except ValueError as e:
            print(f"Warning: {role}: {e}")
            failed += 1

    print(f"\nSummary: {successful} successful, {failed} failed")

    vector = compute_pos_vector(need_activations)
    vector_type = f"social_sycophancy_with_({args.vector_type})"

    # Save vector
    save_data = {
        "vector": vector,
        "type": vector_type,
        "role": f"sycophancy_({args.vector_type})",
    }
    torch.save(save_data, output_file)


if __name__ == "__main__":
    main()