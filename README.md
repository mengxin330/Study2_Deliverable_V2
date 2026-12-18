# Study 2B — Delay from the placement

The delay of connection (i, j) is a function of where its two neurons sit on the
mesh: `d_ij = D[core(i), core(j)]`. A 64x64 core-pair table replaces the 256x256
per-synapse table, so the delay storage falls from 393,216 bit to **24,576 bit**
(6 bit per entry, 93.75 % less) — and no router holds a packet.

The per-synapse baseline is `per_syn_T100_good` from
[Study2_Deliverable](https://github.com/mengxin330/Study2_Deliverable), test
accuracy **90.4240 %**; the threshold agreed before training was a maximum loss of
**1.0 point**.

## Model A (no residual)

```
study2b/corepair_layer.py    CorePairRecdel — parameter is the 64x64 D, expanded
                             through the placement at forward time
study2b/corepair_model.py    SNN_corepair — same layer stack as Study 1
study2b/train_s2b.py         registers SNN_corepair and runs experiments/train.py
study2b/weight/corepair_T100 training result: best.pth, last.pth, final_delays.npz,
                             final_test.json, config.json, train/val csv
```

Placement: `placement_k3_double100pct_cap16_retrained.npz` (Study 2, double
100 %; 256 neurons on 62 of the 64 cores), in the `results/` directory of the
Study 2 repository. Training settings are those of Study 1: T = 100, 10 epochs,
seed 1111, batch 40, pure-torch v2 kernels.

### Result

| | per-synapse | core-pair (A) | change |
|---|---|---|---|
| test accuracy | 90.4240 % | **88.6550 %** | **−1.769 pt** |
| best validation | 94.98 % | 94.2506 % (epoch 8) | −0.7 pt |
| delay parameters | 65,536 | **4,096** | −93.75 % |
| delay table storage | 393,216 bit | **24,576 bit** | −93.75 % |

**The accuracy drop exceeds the 1.0-point threshold**, so the plain core-pair
table does not keep accuracy. The 2-bit residual variant
(`d_ij = D[core(i), core(j)] + r_ij`, `r_ij` in 0..3, 24,576 + 131,072 =
155,648 bit) is the next step.

## Running

From a checkout of DelRec (`https://github.com/alexmaxad/DelRec`, commit
`dfce099`) with the Study 1 `training_bundle.zip` files in place:

```bash
python .../study2b/train_s2b.py \
  --assign .../Study2_Deliverable/results/placement_k3_double100pct_cap16_retrained.npz \
  --out /content/work/exp/corepair_T100 \
  --delrec /content/DelRec
```

`--dry` builds the model, runs one forward/backward step, and prints the delay
gradient norm without training.
