# Is one layer enough when you train without gradients?

Zeroth-order training updates a model using only forward passes, which saves memory. [Yu et al.](https://arxiv.org/abs/2606.05516) found that for large language models, training one early layer this way matches or beats training all of them. I don't have the hardware for a 7B model, so I checked the idea on a 30,000-parameter network.

I trained it on digits, rotated the images 90 degrees and added noise, then fine-tuned. All choices were made on validation data.

## What I found

One layer won here too, but only without gradients:

| What I trained | No gradients | With gradients |
|---|---|---|
| Everything | 71.1% | 93.2% |
| First (embedding) layer only | 80.5% | 92.5% |
| One of blocks 1 to 4 | 77 to 79% | 87 to 90% |
| Block 5 or 6 | 74.4%, 72.7% | 83.1%, 79.6% |
| Output layer only | 64.9% | 80.1% |

With 4 times more steps the gap got smaller, 84% for everything against 88% for one layer.

No single layer stood out. The paper picks its layer by looking for extreme activations, and my small network has none. I tried a simple formula to predict the best layer, and it didn't work.

One layer also forgot more. By the time it caught up on the new task, it had kept 24 to 44% accuracy on the original digits, against 62 to 91% for training everything. It used much bigger learning rates, which could be the reason.

![results](results/zo_layers.png)

## Limits

A tiny network on digits is very far from a language model. The longer run covers 3 seeds and only two of the setups. I only measured CPU time.

## Run it

```
pip install numpy scikit-learn scipy matplotlib
python3 zo.py     # about 2 hours on 2 cores
python3 plot.py
```
