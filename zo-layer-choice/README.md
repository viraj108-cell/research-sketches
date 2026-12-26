# One-layer training without gradients

Zeroth-order training updates a model with forward passes only, which decreases memory use. [Yu et al.](https://arxiv.org/abs/2606.05516) trained large language models this way. They found that one early layer gives the same result as all the layers, or a better one. I do not have the hardware for a 7B model, so I tested this on a network with 30,000 parameters.

I trained the network on digits. I then turned the images 90 degrees, added noise, and trained the network again on the new images. I used validation data for all the selections.

## Accuracy on the new images

| What I trained | No gradients | With gradients |
|---|---|---|
| Everything | 71.1% | 93.2% |
| First (embedding) layer only | 80.5% | 92.5% |
| One of blocks 1 to 4 | 77 to 79% | 87 to 90% |
| Block 5 or 6 | 74.4%, 72.7% | 83.1%, 79.6% |
| Output layer only | 64.9% | 80.1% |

Without gradients, one layer was better than all the layers, as in the paper. With gradients, all the layers together were best. With 4 times more steps, the difference without gradients was smaller: 84% for all the layers and 88% for one layer.

The paper selects its layer from extreme activations, and my small network has none. In my network, the best layers had similar results. I also tried a simple formula to predict the best layer, and it did not work.

## Accuracy on the original digits

One layer forgot more of the first task. When it had the same accuracy on the new task, it kept 24 to 44% on the original digits. All the layers together kept 62 to 91%. The one-layer runs used much larger learning rates, which is a possible cause.

![results](results/zo_layers.png)

A small network on digits is very different from a language model. The longer run has 3 seeds and only two of the setups. I measured only CPU time.

## Run the code

```
pip install numpy scikit-learn scipy matplotlib
python3 zo.py     # about 2 hours on 2 cores
python3 plot.py
```
