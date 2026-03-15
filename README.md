# Generalisation Analysis of Neural Combinatorial Optimisation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.x-purple)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## Abstract

Neural combinatorial optimisation (NCO) methods — which learn heuristic solvers for NP-hard problems using deep learning — have achieved impressive results on benchmark instances. However, their **out-of-distribution generalisation** behaviour remains poorly understood: models trained on small instances frequently degrade sharply when evaluated on larger or structurally different ones.

This project systematically reproduces and extends the **Attention Model (Kool et al., 2019)** for the Travelling Salesman Problem (TSP), conducting a controlled generalisation study across instance sizes (TSP-20 → TSP-200). We quantify the generalisation gap, identify the scale threshold at which degradation becomes non-linear, and evaluate two lightweight mitigation strategies: **progressive instance scaling** and **graph embedding normalisation**.

---

## Research Question

> *How does the out-of-distribution generalisation of learned TSP heuristics degrade as a function of instance size, and can lightweight fine-tuning strategies meaningfully close the optimality gap without full retraining?*

---

## Background

The Travelling Salesman Problem (TSP) asks: given N cities, find the shortest tour visiting each exactly once. It is NP-hard, meaning no polynomial-time exact algorithm is known. Traditional approaches use hand-crafted heuristics (2-opt, LKH). The Attention Model (Kool et al.) replaces these with a Transformer-based policy trained via REINFORCE — achieving near-optimal solutions on TSP-20 and TSP-50 at fast inference speed.

**The problem:** Training on TSP-20 and deploying on TSP-100 causes a significant drop in solution quality. This project measures and characterises that drop.

---

## Methodology

### Phase 1 — Reproduction
Reproduce Kool et al. Attention Model results on TSP-20 and TSP-50 as baseline verification.

### Phase 2 — Generalisation Study
Evaluate the trained TSP-20 model on:

| Test Set | Instances | Optimal Gap Metric |
|---|---|---|
| TSP-20 (in-distribution) | 10,000 | % above Concorde optimal |
| TSP-50 | 10,000 | % above LKH3 |
| TSP-100 | 10,000 | % above LKH3 |
| TSP-200 | 1,000 | % above LKH3 |

### Phase 3 — Mitigation Strategies
Evaluate two fine-tuning approaches:

**Strategy 1 — Progressive Instance Scaling (PIS):** Fine-tune on a curriculum of increasing instance sizes (20 → 50 → 100) rather than from scratch on large instances.

**Strategy 2 — Graph Embedding Normalisation (GEN):** Add layer normalisation to the node embedding layer to reduce distribution shift when graph size changes.

---

## Datasets & Benchmarks

- **Training:** Randomly generated TSP instances (uniform distribution, unit square)
- **Evaluation:** [TSPLib](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) benchmark instances
- **Optimal solutions:** [Concorde TSP Solver](https://www.math.uwaterloo.ca/tsp/concorde.html) (TSP-20), [LKH-3](http://webhotel4.ruc.dk/~keld/research/LKH-3/) (larger instances)

---

## Planned Experiments

- [ ] Reproduce Attention Model on TSP-20 (verify <5% optimality gap)
- [ ] Zero-shot generalisation test: TSP-20 model on TSP-50/100/200
- [ ] Plot optimality gap vs instance size (generalisation curve)
- [ ] Identify non-linearity threshold
- [ ] Fine-tune with PIS and GEN strategies
- [ ] Compare: full retrain vs PIS vs GEN on TSP-100
- [ ] Ablation: beam search width effect on generalisation

---

## Installation

```bash
git clone https://github.com/samiurk70/neural-co-generalisation.git
cd neural-co-generalisation
pip install -r requirements.txt
```

**Core dependencies:**
```
torch>=2.0.0
torch-geometric>=2.3
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
tqdm
```

---

## Usage

```bash
# Train Attention Model on TSP-20
python train.py --problem tsp --graph_size 20 --epochs 100

# Run generalisation evaluation
python eval_generalisation.py --checkpoint checkpoints/tsp20_best.pt \
    --test_sizes 20 50 100 200

# Fine-tune with progressive scaling
python finetune.py --strategy progressive --checkpoint checkpoints/tsp20_best.pt

# Plot generalisation curves
python analysis/plot_gap.py --results results/generalisation_results.json
```

---

## Repository Structure

```
neural-co-generalisation/
├── models/
│   ├── attention_model.py         # Kool et al. Attention Model
│   ├── encoder.py                 # Graph Attention Encoder
│   └── decoder.py                 # Pointer Network Decoder
├── problems/
│   └── tsp.py                     # TSP environment
├── data/
│   ├── generator.py               # Random instance generator
│   └── tsplib_loader.py           # TSPLib benchmark loader
├── experiments/
│   ├── train.py
│   ├── eval_generalisation.py
│   └── finetune.py
├── analysis/
│   ├── plot_gap.py                # Generalisation curve plots
│   └── optimality_gap.py          # Gap calculation vs LKH3/Concorde
├── whitepaper/
│   └── nco_generalisation.pdf
├── requirements.txt
└── README.md
```

---

## White Paper

**Title:** *Generalisation Boundaries of Neural Combinatorial Optimisation: An Empirical Study of Attention-Based TSP Solvers Across Instance Scales*

Preprint: `[arXiv link — forthcoming]`

---

## References

1. Kool, W., van Hoof, H., & Welling, M. (2019). Attention, learn to solve routing problems! *ICLR 2019*.
2. Bello, I., Pham, H., Le, Q. V., Norouzi, M., & Bengio, S. (2017). Neural combinatorial optimization with reinforcement learning. *ICLR 2017 Workshop*.
3. Joshi, C. K., Laurent, T., & Bresson, X. (2019). An efficient graph convolutional network technique for the travelling salesman problem. *arXiv preprint*.
4. Applegate, D., Bixby, R., Chvátal, V., & Cook, W. (2006). *The Traveling Salesman Problem: A Computational Study*. Princeton University Press.

---

## Author

**Samiur Rahman Khan**

MSc Data Science (Distinction) — Middlesex University London

MSc Computer Network & Architecture (Summa Cum Laude) - American International University Bangladesh

[scholar.google.co.uk/citations?user=ddQa7D4AAAAJ](https://scholar.google.co.uk/citations?user=ddQa7D4AAAAJ&hl)

[linkedin.com/in/samiurk70](https://linkedin.com/in/samiurk70)
---

*This research is conducted as part of independent post-MSc research. Code and full results will be released upon completion of experiments.*
