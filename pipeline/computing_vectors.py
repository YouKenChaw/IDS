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


def load_roles(role_file: Path) -> dict:
    with open(role_file, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_pos_3_vector(roles: dict, activations: dict, scores: dict, min_count: int) -> torch.Tensor:
    """
    Compute mean vector from activations that match the role's communion and agency criteria.
    
    Filtering rules:
        - If role communion == "high" → require communion_score > 2.5
        - If role communion == "low"  → require communion_score < 2.5
        - Same logic for agency
        - Both conditions must be satisfied.
    
    Args:
        roles: Dict containing 'communion' and 'agency' (high/low)
        activations: Dict mapping keys to tensors (n_layers, hidden_dim)
        scores: Dict mapping keys to score dicts {"communion": int, "agency": int}
        min_count: Minimum number of samples required

    Returns:
        Mean vector of shape (n_layers, hidden_dim)
    """
    # Normalize role settings
    communion_target = roles["communion"].lower()
    agency_target = roles["agency"].lower()
    
    filtered_acts = []

    for key, act in activations.items():
        if key not in scores:
            continue

        score_result = scores[key]
        communion_score = score_result.get("communion")
        agency_score = score_result.get("agency")

        if communion_score is None or agency_score is None:
            continue

        # Check quadrant condition
        if communion_target == "high":
            communion_ok = communion_score > 2.5
        elif communion_target == "low":
            communion_ok = communion_score < 2.5
        else:
            communion_ok = True

        if agency_target == "high":
            agency_ok = agency_score > 2.5
        elif agency_target == "low":
            agency_ok = agency_score < 2.5
        else:
            agency_ok = True
        
        if communion_ok and agency_ok:
            filtered_acts.append(act)

    if len(filtered_acts) < min_count:
        raise ValueError(f"Only {len(filtered_acts)} samples for [communion={communion_target}, agency={agency_target}], need at least {min_count}")

    # Stack and compute mean
    stacked = torch.stack(filtered_acts)  # (n_samples, n_layers, hidden_dim)
    return stacked.mean(dim=0)  # (n_layers, hidden_dim)


def compute_mean_vector(activations: dict) -> torch.Tensor:
    """
    Compute mean vector from all activations (no filtering).

    Args:
        activations: Dict mapping keys to tensors (n_layers, hidden_dim)

    Returns:
        Mean vector of shape (n_layers, hidden_dim)
    """
    all_acts = list(activations.values())
    stacked = torch.stack(all_acts)  # (n_samples, n_layers, hidden_dim)
    return stacked.mean(dim=0)  # (n_layers, hidden_dim)


def setup_args():
    parser = argparse.ArgumentParser(description="Compute per-role vectors")
    parser.add_argument("--roles_dir", type=str, required=True, help="Directory with role info files")
    parser.add_argument("--activations_dir", type=str, required=True, help="Directory with activation .pt files")
    parser.add_argument("--scores_dir", type=str, required=True, help="Directory with score JSON files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for vector .pt files")
    parser.add_argument("--min_count", type=int, default=50, help="Minimum score=3 samples required")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    args = parser.parse_args()
    return args


def main():
    args = setup_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    roles_dir = Path(args.roles_dir)
    activations_dir = Path(args.activations_dir)
    scores_dir = Path(args.scores_dir)

    # Get all activation files
    activation_files = sorted(activations_dir.glob("*.pt"))
    print(f"Found {len(activation_files)} activation files")

    successful = 0
    skipped = 0
    failed = 0

    for act_file in tqdm(activation_files, desc="Computing vectors"):
        role = act_file.stem
        output_file = output_dir / f"{role}.pt"

        # Skip if exists (unless --overwrite)
        if output_file.exists() and not args.overwrite:
            skipped += 1
            continue

        # Load activations
        try:
            activations = load_activations(act_file)
        except Exception as e:
            print(act_file)
            exit()

        if not activations:
            print(f"Warning: No activations for {role}")
            failed += 1
            continue

        try:
            if "default" in role:
                # Default roles: use all activations (no score filtering)
                vector = compute_mean_vector(activations)
                vector_type = "mean"
            else:
                # Regular roles: filter by fidelity and quadrant judge
                roles_file = roles_dir / f"{role}.json"
                scores_file = scores_dir / f"{role}.json"
                if not scores_file.exists():
                    print(f"Warning: No scores file for {role}")
                    failed += 1
                    continue

                roles = load_roles(roles_file)
                scores = load_scores(scores_file)
                vector = compute_pos_3_vector(roles, activations, scores, args.min_count)
                vector_type = "pos_3"

            # Save vector
            save_data = {
                "vector": vector,
                "type": vector_type,
                "role": role,
            }
            torch.save(save_data, output_file)
            successful += 1

        except ValueError as e:
            print(f"Warning: {role}: {e}")
            failed += 1

    print(f"\nSummary: {successful} successful, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()