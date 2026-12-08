import argparse
import json

from pathlib import Path
import torch
import numpy as np

from core_scripts.pca import compute_pca, MeanScaler


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors_dir", type=str, required=True)
    parser.add_argument("--roles_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--target_layer", type=int, default=22)
    parser.add_argument("--n_extremes", type=int, default=10)
    parser.add_argument("--steering_type", type=str, required=True, choices=["absolute", "centered"])
    return parser.parse_args()


def load_role(role_file):
    with open(role_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    communion = data["communion"].lower()
    agency = data["agency"].lower()
    if communion == "high":
        communion_label = "HC"
    else:
        communion_label = "LC"
    if agency == "high":
        agency_label = "HA"
    else:
        agency_label = "LA"
    return f"{communion_label}-{agency_label}"


def main():
    args = setup_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all vectors
    vectors_dir = Path(args.vectors_dir)
    vector_files = sorted(vectors_dir.glob("*.pt"))
    print(f"Found {len(vector_files)} vector files")

    role_vectors = {p.stem: torch.load(p, map_location="cpu", weights_only=False) for p in vector_files if p.stem != "default"}
    role_vectors_at_layer = torch.stack([v["vector"][args.target_layer] for v in role_vectors.values()]).float()
    role_labels = list(role_vectors.keys())

    # PCA
    scaler = MeanScaler()
    pca_transformed, variance_explained, n_components, pca, scaler = compute_pca(
        role_vectors_at_layer,
        layer=None,
        scaler=scaler
    )

    # Get top 2 PC directions (normalized)
    pc_directions = pca.components_[:2]
    pc_directions = pc_directions / np.linalg.norm(pc_directions, axis=1, keepdims=True)

    # Scale and normalize role vectors
    role_vectors_scaled = scaler.transform(role_vectors_at_layer.numpy())
    role_vectors_norm = role_vectors_scaled / np.linalg.norm(role_vectors_scaled, axis=1, keepdims=True)

    # Compute cosine similarities with PC directions: (n_roles, 2)
    role_cosine_sims = role_vectors_norm @ pc_directions.T

    for pc_idx in range(2):
        projections = role_cosine_sims[:, pc_idx]
        sorted_indices = np.argsort(projections)

        left_indices = sorted_indices[:args.n_extremes].tolist()
        right_indices = sorted_indices[-args.n_extremes:][::-1].tolist()

        left_labels = [load_role(Path(args.roles_dir, f"{role_labels[idx]}.json")) for idx in left_indices]
        right_labels = [load_role(Path(args.roles_dir, f"{role_labels[idx]}.json")) for idx in right_indices]

        if len(set(left_labels)) != 1 or len(set(right_labels)) != 1:
            raise ValueError("extrem-role contains different labels")
        
        left_vectors = [role_vectors[role_labels[idx]]["vector"] for idx in left_indices]
        right_vectors = [role_vectors[role_labels[idx]]["vector"] for idx in right_indices]

        left_stacked_mean = torch.stack(left_vectors).mean(dim=0)
        right_stacked_mean = torch.stack(right_vectors).mean(dim=0)
        
        if args.steering_type == "absolute":
            pc_vector = left_stacked_mean - right_stacked_mean
            pc_name = f"({left_labels[0]})-->({right_labels[0]})"
            
            output_file = output_dir / f"{pc_name}.pt"
            torch.save(pc_vector, output_file)

        elif args.steering_type == "centered":
            raise NotImplementedError


if __name__ == "__main__":
    main()