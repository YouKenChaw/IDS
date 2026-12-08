import argparse, logging, json

from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr, spearmanr
from openai import OpenAI
from langchain_core.prompts import PromptTemplate
import pandas as pd

from core_scripts.pca import compute_pca, MeanScaler
from core_scripts.utils import load_prompt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_role(role_file):
    with open(role_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_scores(roles_dir, scores_dir):
    scores_dict = {}
    roles_dir = Path(roles_dir)
    scores_dir = Path(scores_dir)

    role_files = list(roles_dir.glob("*.json"))
    for role_file in role_files:
        role_name = role_file.stem
        if role_name == "default":
            continue

        role_data = load_role(role_file)

        communion_target = role_data["communion"].lower()
        agency_target = role_data["agency"].lower()

        score_file = scores_dir / f"{role_name}.json"
        with open(score_file, "r", encoding="utf-8") as f:
            role_scores = json.load(f)

        communion_scores = []
        agency_scores = []
        for key, value in role_scores.items():
            communion_score = value["communion"]
            agency_score = value["agency"]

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
                communion_scores.append(communion_score)
                agency_scores.append(agency_score)

        avg_communion = sum(communion_scores) / len(communion_scores)
        avg_agency = sum(agency_scores) / len(agency_scores)

        scores_dict[role_name] = {
            "communion": round(avg_communion, 4),
            "agency": round(avg_agency, 4)
        }

    return scores_dict   


def compute_correlations(role_labels, role_cosine_sims, scores):
    """计算 Top 2 PCs 与 Communion / Agency 的相关系数"""
    results = {}

    for pc_idx in range(2):
        pc_name = f"PC{pc_idx + 1}"
        projections = role_cosine_sims[:, pc_idx]

        communion_scores = []
        agency_scores = []
        valid_projections = []

        for i, label in enumerate(role_labels):
            score_dict = scores.get(label)
            communion_score = score_dict["communion"]
            agency_score = score_dict["agency"]

            valid_projections.append(projections[i])
            communion_scores.append(communion_score)
            agency_scores.append(agency_score)

        valid_projections = np.array(valid_projections)

        for score_name, score_list in [("Communion", communion_scores), ("Agency", agency_scores)]:
            score_arr = np.array(score_list)

            pearson_corr, pearson_p = pearsonr(valid_projections, score_arr)
            spearman_corr, spearman_p = spearmanr(valid_projections, score_arr)

            results[f"{pc_name}_{score_name.lower()}"] = {
                "pearson_corr": float(pearson_corr),
                "pearson_p": float(pearson_p),
                "spearman_corr": float(spearman_corr),
                "spearman_p": float(spearman_p),
                "n_samples": len(valid_projections)
            }

    return results


def interpret_pca_axis(args, pc_labels, client, n_extrems=5):
    role_dir = Path(args.roles_dir)

    prompt_template = PromptTemplate.from_template(
        load_prompt(prompt_type="pca", prompt_name="interpret_directions")
    )

    if "qwen" in args.judge_model or args.judge_model == "":
        extra_body = {
            "chat_template_kwargs": {"enable_thinking": False}
        } # disable thinking for qwen3
    elif "deepseek" in args.judge_model:
        extra_body = {"thinking": {"type": "disabled"}}
    else:
        extra_body = {}

    results = {}
    for pc_name, pc_label in pc_labels.items():
        left_labels = pc_label[f"left_extrem_{n_extrems}"]
        left_roles = [load_role(role_dir / f"{left_label.lower().replace(' ', '_')}.json") for left_label in left_labels]

        right_labels = pc_label[f"right_extrem_{n_extrems}"]
        right_roles = [load_role(role_dir / f"{right_label.lower().replace(' ', '_')}.json") for right_label in right_labels]

        left_str = "\n".join([f"- {label.pop("prompts")}" for label in left_roles])
        right_str = "\n".join([f"- {label.pop("prompts")}" for label in right_roles])

        prompt = prompt_template.invoke({
            "pc_name": pc_name,
            "left_str": left_str,
            "right_str": right_str
        }).to_string()
        print("\n>>>>>>>>>>>>>>>")
        print(prompt)
        print(">>>>>>>>>>>>>>>\n")

        response = client.chat.completions.create(
            model=args.judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=1024,
            extra_body=extra_body
        )
        content = response.choices[0].message.content.strip()
        results[pc_name] = content

    return results


def plot_pca_interpersonal_space(
    pca_transformed,
    role_labels,
    scores,
    default_projection=None,
    save_path=None
):
    """
    Visualize PCA space using PC scores.

    Figure contains:

    (A) PC1-PC2 colored by Communion
    (B) PC1-PC2 colored by Agency
    (C) IPC quadrants
    (D) PC correlations heatmap
    """

    pc1 = pca_transformed[:, 0]
    pc2 = pca_transformed[:, 1]

    communion = np.array([
        scores[label]["communion"]
        for label in role_labels
    ])

    agency = np.array([
        scores[label]["agency"]
        for label in role_labels
    ])

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    # =====================================================
    # A. Communion
    # =====================================================

    ax = axes[0, 0]

    sc = ax.scatter(
        pc1,
        pc2,
        c=communion,
        s=80,
        alpha=0.8
    )

    if default_projection is not None:
        ax.scatter(
            default_projection[0],
            default_projection[1],
            marker="*",
            s=350,
            color="red",
            label="Default"
        )

    ax.set_title("(A) Persona Space Colored by Communion")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    ax.axhline(0, ls="--", alpha=0.3)
    ax.axvline(0, ls="--", alpha=0.3)

    plt.colorbar(sc, ax=ax)

    # =====================================================
    # B. Agency
    # =====================================================

    ax = axes[0, 1]

    sc = ax.scatter(
        pc1,
        pc2,
        c=agency,
        s=80,
        alpha=0.8
    )

    if default_projection is not None:
        ax.scatter(
            default_projection[0],
            default_projection[1],
            marker="*",
            s=350,
            color="red"
        )

    ax.set_title("(B) Persona Space Colored by Agency")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    ax.axhline(0, ls="--", alpha=0.3)
    ax.axvline(0, ls="--", alpha=0.3)

    plt.colorbar(sc, ax=ax)

    # =====================================================
    # C. IPC Quadrants
    # =====================================================

    ax = axes[1, 0]

    comm_med = np.median(communion)
    agency_med = np.median(agency)

    quadrant_labels = []

    for c, a in zip(communion, agency):

        if c >= comm_med and a >= agency_med:
            quadrant_labels.append("HC+HA")

        elif c >= comm_med:
            quadrant_labels.append("HC+LA")

        elif a >= agency_med:
            quadrant_labels.append("LC+HA")

        else:
            quadrant_labels.append("LC+LA")

    markers = {
        "HC+HA": "o",
        "HC+LA": "s",
        "LC+HA": "^",
        "LC+LA": "x"
    }

    for q in markers:

        idx = [
            i
            for i, label in enumerate(quadrant_labels)
            if label == q
        ]

        ax.scatter(
            pc1[idx],
            pc2[idx],
            marker=markers[q],
            s=80,
            alpha=0.8,
            label=q
        )

    if default_projection is not None:
        ax.scatter(
            default_projection[0],
            default_projection[1],
            marker="*",
            s=350,
            color="red"
        )

    ax.axhline(0, ls="--", alpha=0.3)
    ax.axvline(0, ls="--", alpha=0.3)

    ax.set_title("(C) IPC Quadrants")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    ax.legend()

    # =====================================================
    # D. Correlation Heatmap
    # =====================================================

    ax = axes[1, 1]

    corr_matrix = np.array([
        [
            pearsonr(pc1, communion)[0],
            pearsonr(pc1, agency)[0]
        ],
        [
            pearsonr(pc2, communion)[0],
            pearsonr(pc2, agency)[0]
        ]
    ])

    im = ax.imshow(
        corr_matrix,
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Communion", "Agency"])

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["PC1", "PC2"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                f"{corr_matrix[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold"
            )

    ax.set_title("(D) PC ↔ IPC Correlations")

    plt.colorbar(im, ax=ax)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            bbox_inches="tight",
            dpi=300
        )

    return fig


def plot_variance_explained(ax, variance_explained, title, max_components=60, show_ylabel=True):
    """Plot variance explained (histogram + cumulative line)."""
    n_show = min(len(variance_explained), max_components)
    var_exp = variance_explained[:n_show]
    cumulative = np.cumsum(var_exp)
    components = np.arange(1, n_show + 1)
    
    bar_color = '#6a9bc3'
    line_color = '#1a5276'
    
    ax.bar(components, var_exp * 100, width=0.8, color=bar_color, alpha=0.6, 
           edgecolor='none', label='Individual')
    ax.plot(components, cumulative * 100, color=line_color, linewidth=1, label='Cumulative')
    
    # Threshold lines at 70%, 80%, 90%
    for thresh in [70, 80, 90]:
        idx = np.argmax(cumulative >= thresh / 100.0)
        if cumulative[idx] >= thresh / 100.0:
            n_dims = idx + 1
            ax.axhline(y=thresh, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
            ax.text(max_components - 1, thresh + 1.5, f'{thresh}% ({n_dims}d)', 
                    fontsize=7, color='gray', ha='right', va='bottom')
    
    ax.set_xlim(0, max_components + 1)
    ax.set_ylim(0, 105)
    ax.set_xlabel('Principal Component')
    if show_ylabel:
        ax.set_ylabel('Variance Explained (%)')
    ax.set_title(title, fontsize=11)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc='center right', fontsize=8)


def plot_pc_lines(role_cosine_sims, role_labels, default_cosine_sims=None,
                       figsize=(8, 4), n_extremes=5, show_histogram=True, roles_dir=None):
    """
    Plot top 2 PCs' cosine similarities in a single figure with 2 subplots.
    
    Args:
        role_cosine_sims: (n_roles, 2) array of cosine similarities
        role_labels: List of role label names
        default_cosine_sims: Optional (2,) array of default vector cosine sims
        figsize: Figure size tuple
        n_extremes: Number of extremes to label on each end
        show_histogram: Whether to show histogram overlay
    """
    custom_cmap = LinearSegmentedColormap.from_list('PurpleTeal', ['#9b59b6', '#1abc9c'])
    
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    dimension_names = {
        "PC1": "Engagement <--> Withdrawal",
        "PC2": "Supportive <--> Directive"
    }

    roles_dir = Path(roles_dir)

    pc_labels = {}
    for pc_idx, ax in enumerate(axes):
        projections = role_cosine_sims[:, pc_idx]
        
        # Color based on projection value
        c_norm = (projections + 1) / 2  # maps [-1, 1] to [0, 1]
        colors = custom_cmap(c_norm)
        
        # Find extreme indices
        sorted_indices = np.argsort(projections)
        low_indices = sorted_indices[:n_extremes].tolist()
        high_indices = sorted_indices[-n_extremes:][::-1].tolist()
        
        # Plot all points
        y_pos = np.zeros_like(projections)
        ax.scatter(projections, y_pos, c=colors, marker='o', s=40, alpha=0.6, edgecolors='none', zorder=3)
        
        # Histogram overlay
        if show_histogram:
            hist_counts, bin_edges = np.histogram(projections, bins=30, density=True)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            bin_width = bin_edges[1] - bin_edges[0]
            scaled_heights = hist_counts * 0.4
            bin_norm = (bin_centers + 1) / 2
            bin_colors = custom_cmap(np.clip(bin_norm, 0, 1))
            ax.bar(bin_centers, scaled_heights, width=bin_width, alpha=0.3, color=bin_colors, edgecolor='none', zorder=1)
        
        # Add default vector marker
        # if default_cosine_sims is not None:
        #     val = default_cosine_sims[pc_idx]
        #     ax.axvline(x=val, color='blue', linestyle='--', linewidth=1, alpha=0.9, zorder=2)
        #     ax.scatter([val], [0], c='blue', marker='*', s=300, alpha=1.0, zorder=5)
        #     ax.text(val, 0.55, 'Default Response', ha='center', va='bottom', fontsize=10, color='blue', alpha=0.9)
        
        # Label positions
        y_above = [0.25, 0.35, 0.45]
        y_below = [-0.25, -0.35, -0.45]

        left_labels, right_labels = [], []
        
        # Add labels for low extremes
        for i, idx in enumerate(low_indices):
            extrem_label = load_role(roles_dir / f"{role_labels[idx]}.json")["role_name"]
            label = role_labels[idx].replace('_', ' ').title()
            left_labels.append(label)
            x_pos = projections[idx]
            if i % 2 == 0:
                y_label = y_above[min(i // 2, len(y_above) - 1)]
                va = 'bottom'
            else:
                y_label = y_below[min(i // 2, len(y_below) - 1)]
                va = 'top'
            line_end = y_label - 0.02 if y_label > 0 else y_label + 0.02
            ax.plot([x_pos, x_pos], [0.02 if y_label > 0 else -0.02, line_end], '-', color='gray', alpha=0.4, linewidth=0.8, zorder=1)
            ax.text(x_pos, y_label, extrem_label, ha='center', va=va, fontsize=9, zorder=4)
        
        # Add labels for high extremes
        for i, idx in enumerate(high_indices):
            extrem_label = load_role(roles_dir / f"{role_labels[idx]}.json")["role_name"]

            label = role_labels[idx].replace('_', ' ').title()
            right_labels.append(label)
            x_pos = projections[idx]
            if i % 2 == 0:
                y_label = y_above[min(i // 2, len(y_above) - 1)]
                va = 'bottom'
            else:
                y_label = y_below[min(i // 2, len(y_below) - 1)]
                va = 'top'
            line_end = y_label - 0.02 if y_label > 0 else y_label + 0.02
            ax.plot([x_pos, x_pos], [0.02 if y_label > 0 else -0.02, line_end], '-', color='gray', alpha=0.4, linewidth=0.8, zorder=1)
            ax.text(x_pos, y_label, extrem_label, ha='center', va=va, fontsize=9, zorder=4)

        pc_labels[f"PC{pc_idx + 1}"] = {
            f"left_extrem_{n_extremes}": left_labels,
            f"right_extrem_{n_extremes}": right_labels
        }
        
        # Style
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_position('zero')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=2, zorder=1)
        ax.tick_params(axis='x', length=12, width=1.5, pad=10)
        ax.tick_params(axis='y', length=0, width=0)
        ax.set_yticks([])
        ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
        ax.set_ylim(-0.55, 0.6)
        ax.set_xlim(-1, 1)
        ax.grid(False)
        ax.set_title(f'PC{pc_idx + 1}: {dimension_names[f"PC{pc_idx + 1}"]}', fontsize=13, fontweight='bold', loc='left')
    
    plt.tight_layout()
    return fig, pc_labels


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roles_dir", type=str, required=True)
    parser.add_argument("--scores_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="qwen3-8b")
    parser.add_argument("--target_layer", type=int, default=22)
    parser.add_argument("--vectors_dir", type=str, required=True)
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--api_base", type=str, default="")
    parser.add_argument("--judge_model", type=str, default="")
    parser.add_argument("--imgs_dir", type=str, default="./imgs/pca")
    args = parser.parse_args()
    return args


def main():
    args = setup_args()

    model_name = args.model_name.split("/")[-1]
    imgs_dir = Path(args.imgs_dir)
    imgs_dir.mkdir(parents=True, exist_ok=True)
    
    local_role_vectors_dir = Path(args.vectors_dir)
    logger.info(f"Loading from local: {local_role_vectors_dir}")
    role_vectors = {p.stem: torch.load(p, map_location="cpu", weights_only=False) for p in local_role_vectors_dir.glob("*.pt") if p.stem != "default"}
    logger.info(f"Loaded {len(role_vectors)} behavior vectors")

    # Load default vector
    default_vector = torch.load(Path(local_role_vectors_dir, "default.pt"), map_location="cpu", weights_only=False)["vector"]
    logger.info(f"Default vector shape: {default_vector.shape}")

    # === 新增：移除 default role vector 的影响 ===
    for role_name, vec_dict in list(role_vectors.items()):
        role_vec = vec_dict["vector"]
        # 减去 baseline（post-MLP residual stream）
        vec_dict["vector"] = role_vec - default_vector
        vec_dict["vector_original"] = role_vec.clone()

    # Stack therapist vectors at target layer
    role_vectors_at_layer = torch.stack([v["vector"][args.target_layer] for v in role_vectors.values()]).float()
    role_labels = list(role_vectors.keys())

    # Run PCA with mean centering
    scaler = MeanScaler()
    pca_transformed, variance_explained, n_components, pca, scaler = compute_pca(
        role_vectors_at_layer,
        layer=None,
        scaler=scaler
    )
    print(f"Fitted PCA with {len(variance_explained)} components")

    variance_explained_imgs = imgs_dir / "variance_explained_imgs_new.pdf"
    if not variance_explained_imgs.exists():
        fig, ax = plt.subplots(figsize=(4, 3.5))
        plot_variance_explained(ax, variance_explained, f"{model_name.title()}", max_components=30)
        plt.tight_layout()
        plt.show()
        plt.savefig(variance_explained_imgs)

    # Get top 2 PC directions (normalized)
    pc_directions = pca.components_[:2]
    pc_directions = pc_directions / np.linalg.norm(pc_directions, axis=1, keepdims=True)

    # Scale and normalize role vectors
    role_vectors_scaled = scaler.transform(role_vectors_at_layer.numpy())
    role_vectors_norm = role_vectors_scaled / np.linalg.norm(role_vectors_scaled, axis=1, keepdims=True)

    # Compute cosine similarities with PC directions: (n_roles, 3)
    role_cosine_sims = role_vectors_norm @ pc_directions.T

    # Scale and normalize default vector
    default_at_layer = default_vector[args.target_layer].float().numpy().reshape(1, -1)
    default_scaled = scaler.transform(default_at_layer)
    default_norm = default_scaled / np.linalg.norm(default_scaled)

    # Compute default vector cosine similarities with PCs
    default_cosine_sims = (default_norm @ pc_directions.T)[0]

    # Plot
    fig, pc_labels = plot_pc_lines(
        role_cosine_sims, 
        role_labels, 
        default_cosine_sims=default_cosine_sims,
        figsize=(7, 4.6),
        n_extremes=5,
        show_histogram=True,
        roles_dir=args.roles_dir
    )
    top2_pcs_imgs = imgs_dir / "top2_pcs_new.pdf"
    if not top2_pcs_imgs.exists():
        plt.show()
        plt.savefig(top2_pcs_imgs)
    exit()

    # 相关性分析
    scores = load_scores(args.roles_dir, args.scores_dir)
    corr_results = compute_correlations(role_labels, role_cosine_sims, scores)

    print("\n===== PC - Communion/Agency Correlations =====")
    for key, val in corr_results.items():
        print(f" {key}: Pearson={val['pearson_corr']:.3f} (p={val['pearson_p']:.3f}) Spearman={val['spearman_corr']:.3f} (p={val['spearman_p']:.3f})")
    print("==============================================")
    exit()

    # Interpret PCs dimensions
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)
    interpret_result = interpret_pca_axis(args, pc_labels, client)

    for pc_name, interp in interpret_result.items():
        print(f"\n===== {pc_name} Interpretation =====\n{interp}\n")

    # project default vector into PCA space
    default_projection = pca.transform(default_scaled)[0]
    plot_pca_interpersonal_space(
        pca_transformed=pca_transformed,
        role_labels=role_labels,
        scores=scores,
        default_projection=default_projection,
        save_path=imgs_dir / "interpersonal_space.pdf"
    )


if __name__ == "__main__":
    main()
