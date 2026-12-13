# zo-layer-choice

**Question.** Zeroth-order (ZO) fine-tuning updates a model using only forward passes. Does updating a single layer beat updating the whole model in a small network too, can a simple heuristic predict which layer, and does a single-layer update forget less of the original task?

**Paper it builds on.** Yu, Wang, Wang, Almalky, Zuo, Niu, Lin, Rakin, Fan, Yang, "Dominant-Layer ZO: A Single Layer Dominates Zeroth-Order Fine-Tuning of LLMs" (arXiv 2606.05516). On LLaMA2-7B and Qwen3-8B, the paper finds that MeZO-style ZO fine-tuning of one early decoder layer matches or beats full-model ZO, with up to 4.52 times faster training, while first-order fine-tuning spreads its gains across layers. The dominant layer is the first layer with activation outliers.

I have no GPU or large model here, so this is a small CPU check of the same comparison, not a test of the LLM claims.

## Setup

A residual network (64 inputs, 64-wide embedding, 6 residual blocks, 10 outputs; about 30,000 parameters) pretrained with backpropagation on scikit-learn's 8 x 8 digits (97 to 99% test accuracy), then fine-tuned to a shifted task: the same digits rotated 90 degrees with added noise (11 to 15% accuracy before fine-tuning). ZO fine-tuning uses MeZO-style two-point estimates (perturbation size 1e-3, batch 64, 4,000 steps). For every choice of parameters (all layers, or one layer), the learning rate is picked from seven values (1e-5 to 1e-2) on a held-out validation split, and the layer used in later comparisons is also picked on validation, never on test. As a contrast, first-order fine-tuning of the same parameter sets runs for 300 steps, with learning rates from 0.003 to 0.3. 5 seeds.

## Results

**1. At this step budget, tuning one early layer beat tuning everything, but only under zeroth-order training.**

| Parameters tuned | ZO accuracy on shifted task (4,000 steps) | First-order accuracy (300 steps) |
|---|---|---|
| All layers (29,770 parameters) | 71.1 ± 3.0% | 93.2 ± 0.9% |
| Embedding layer only (4,160) | 80.5 ± 1.6% | 92.5 ± 2.5% |
| Block 1 / 2 / 3 / 4 only | 78.7 / 77.2 / 77.6 / 77.4% | 89.9 / 89.8 / 89.5 / 87.2% |
| Block 5 / 6 only | 74.4 / 72.7% | 83.1 / 79.6% |
| Output layer only (650) | 64.9 ± 4.2% | 80.1 ± 2.7% |

With first-order training, all layers did best. With ZO, every single early layer beat all layers, and the best single layer was 6 to 15 points better. A single-layer ZO step also took less than half the time on this CPU (0.40 to 0.45 ms against 0.95 ms), because fewer random numbers are drawn and updated. The direction matches the paper.

**2. With 4 times more steps, full-model ZO narrowed the gap but did not close it.** On 3 seeds, with each run's learning rate chosen on validation (1e-5 to 3e-3), test accuracy after 1,000 / 4,000 / 16,000 steps was 38 / 72 / 84% for all layers and 51 / 79 / 88% for the embedding layer alone. So "a single layer wins" here is a statement about budgets up to 16,000 steps; larger learning rates for the full model (3e-4 and up) diverged.

**3. No single sharply dominant layer, and nothing for the paper's outlier rule to find.** The embedding and blocks 1 to 4 were within about 3 points of each other, and the layer chosen on validation differed between seeds (block 1 in 3 seeds, block 2 and the embedding once each). The largest activation in any block was only 5 to 9 times the mean activation, while the paper calls a layer an outlier layer when that ratio exceeds 1,000. This small network simply has no outlier layers.

**4. A simple variance heuristic does not predict which layer wins.** A two-point ZO estimate over d parameters has an expected squared size about (d + 2) times the true gradient's, so "gradient energy per perturbed parameter", |grad|^2 / (d + 2), is one natural guess for which subset learns fastest. Across the 8 single-layer choices, its rank correlation with final ZO accuracy was between -0.38 and 0.08 in each seed: the output layer had by far the highest value and the worst result. Without the output layer, the correlation was between -0.07 and 0.63, with no consistent pattern.

**5. In this network, single-layer ZO forgot more, not less.** Comparing runs at the same point (when the single-layer run first matched the full-model run's final accuracy on the shifted task), the single-layer runs kept 24 to 44% accuracy on the original digits, against 62 to 91% for the full-model runs, in all 5 seeds (right panel). The single-layer runs used 10 to 30 times larger learning rates, so each step moved that layer much further; I have not separated that effect from the choice of layer.

![results](results/zo_layers.png)

## Limits

- A 30,000-parameter network on digits is far from a 7B-parameter language model; in particular it has no activation outliers, which the paper ties to the dominant layer.
- The main comparison uses 4,000 ZO steps; the 16,000-step check covers only 3 seeds and two parameter sets, and full-model ZO was still improving.
- CPU timings only; GPU memory and time, the paper's main efficiency claims, are not measured here.

## Run

```
pip install numpy scikit-learn scipy matplotlib
python3 zo.py     # about 2 hours on 2 cores
python3 plot.py
```
