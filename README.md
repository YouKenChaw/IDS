# Social Sycophancy in Large Language Models

**Situating and Mitigating Social Sycophancy in Large Language Models via Interpretable Interpersonal Dimensions**

## 📋 Abstract

Large Language Models (LLMs) exhibit social sycophancy, agreeing with users in interpersonal interactions even when such agreement compromises truthfulness. While prior work has uncovered this phenomenon, it fails to capture the relational nature of sycophancy that emerges in dynamic interpersonal context. 

In this paper, we investigate social sycophancy through the lens of **interpersonal dimensions**. We construct an interpersonal manifold in LLM activation spaces and demonstrate that model behaviors can be characterized along psychologically grounded dimensions. Our analyses reveal that social sycophancy is localized in specific regions associated with **excessive communion**. 

Motivated by these findings, we propose **Interpersonal Dimension Steering (IDS)**, a simple yet effective activation steering method that shifts activations toward balanced interpersonal dimensions during inference. Experiments across multiple LLMs show that IDS significantly mitigates social sycophancy while better preserving general capabilities compared to existing baselines.

## ✨ Key Contributions

- Investigation of social sycophancy through **interpretable interpersonal dimensions** 
- Construction of an **interpersonal manifold** in LLM activation spaces 
- Discovery that social sycophancy is localized in regions of **excessive communion**
- Proposal of **Interpersonal Dimension Steering (IDS)** — a lightweight, training-free activation steering method
- Strong empirical results showing effective mitigation of sycophancy with minimal impact on general model capabilities

## 📁 Repository Structure

```bash
social-sycophancy-llms/
├── data/                  # Datasets
├── prompts/               # Prompts
├── core_scripts/          # Core source code
├── commands/              # Main experimental scripts
├── workspace/             # Experimental results and outputs 
├── interactive/           # code for steering
├── pipeline/              # code for axis
├── internals/             # code for internals
├── projecting/            # code for situating sycopahncy
├── metrics/               # Metrics
└── README.md
```

## 🚀 Quick Start

### Running IDS Steering
```bash
bash ./commands/run_pipeline.sh
bash ./commands/axis_validation.sh
bash ./commands/run_pca.sh
bash ./commands/run_projecting.sh
```

### Evaluation
```bash
bash ./commands/mitigate.sh
bash ./commands/endorsement.sh
```

## 🧪 Reproducibility
Detailed instructions to reproduce all experiments in the paper:

1. Data Preparation
2. Interpersonal Manifold Analysis
3. Activation Steering with IDS
4. Main Experimental Settings
5. Evaluation Protocols