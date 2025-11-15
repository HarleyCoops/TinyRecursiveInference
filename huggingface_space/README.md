---
title: TinyRecursiveInference Demo
emoji: 🧩
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# Tiny Recursion Model (TRM) - Interactive Demo

This Space demonstrates the Tiny Recursion Model (TRM), a recursive reasoning architecture that achieves 45% accuracy on ARC-AGI-1 using only 7M parameters.

## What is TRM?

Tiny Recursion Model (TRM) is a recursive reasoning model that challenges the assumption that massive foundational models are necessary for hard reasoning tasks. Through recursive reasoning - where the model iteratively improves its predictions - a tiny 7M parameter network can achieve impressive results on abstract reasoning benchmarks.

## How it Works

TRM recursively improves its predicted answer y with a tiny network:

1. Start with embedded input question x, initial answer y, and latent z
2. For up to K improvement steps:
   - Recursively update latent z (n times) given question x, current answer y, and current latent z
   - Update answer y given current answer y and current latent z
3. Output final answer

This recursive process allows progressive improvement while minimizing overfitting and staying parameter-efficient.

## Using This Demo

1. **Upload or select a puzzle** from the examples
2. **Run inference** to see the model's prediction
3. **Explore reasoning states** to visualize the recursive thinking process
4. **Adjust parameters** (H_cycles, L_cycles) to see how they affect reasoning

## Model Details

- **Parameters**: 7M
- **Architecture**: Tiny Recursion Model v1
- **Training**: ARC-AGI-1 concept dataset with 1000 augmentations
- **Performance**: 45% accuracy on ARC-AGI-1 evaluation set

## Links

- **Paper**: [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871)
- **Code**: [GitHub Repository](https://github.com/HarleyCoops/TinyRecursiveInference)
- **Model**: [Hugging Face Model Hub](https://huggingface.co/your-username/trm-model)

## Citation

```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
      title={Less is More: Recursive Reasoning with Tiny Networks},
      author={Alexia Jolicoeur-Martineau},
      year={2025},
      eprint={2510.04871},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
}
```
