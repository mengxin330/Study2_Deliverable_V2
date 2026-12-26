# Study 2B — Delay from the placement

**[English](README.md) | [中文](README.zh.md)**

The delay of a connection (i, j) is a function of where its two neurons sit on the
mesh: `d_ij = D[core(i), core(j)]`. A 64×64 core-pair table replaces the 256×256
per-synapse table (393,216 bit), and no router holds a packet. **The question is
the accuracy cost of each model.**

## Setup

**Placement (Step 1).** The placement is fixed. "The best placement from Study 2"
is taken from the updated Study 2 (its `sample_single` acceptance variant, loss
≤ 1.0 pt): the **single-layer 90 %** placement,
`placement_k3_mix90pct_cap16_retrained` (6,687 absorbed entries, 54 cores). The
earlier choice, `placement_k3_double100pct_cap16_retrained` (9,414 absorbed
entries, 51 cores), was trained too, because it was the study's earlier "best".
Both sets of results are reported below. The placement files are shipped in this
repository under `placements/`
(`placement_k3_double100pct_cap16_retrained.npz`,
`placement_k3_mix90pct_cap16_retrained.npz`).

**Models (Steps 2 and 4).**

| model | delay | delay parameters |
|---|---|---|
| A | `d_ij = D[core(i), core(j)]` | D: 64×64 = 4,096 |
| B | `d_ij = D[core(i), core(j)] + r_ij`, `r_ij` in 0..3 (2-bit) | D + residual: 4,096 + 65,536 = 69,632 |

A 3-bit residual variant (0..7) is reported as well. Total trainable parameters:
A 177,684; B 243,220. In all models the delay is applied at the target core from
the source address in the packet; the spike window stays; no router holds a
packet.

**Training (Step 3).** Same settings as `per_syn_T100_good`: T = 100, 10 epochs,
seed 1111, batch 40, pure-torch v2 kernels, sigma annealing as in Study 1. The
residual logits start at 0 (so B starts as A) and use clip + straight-through
rounding.

**Limitation.** All results in this study come from a single training seed (seed 1111).

**Threshold (Step 5, set before training).** A model is accepted if its test
accuracy is within **1.0 point** of the per-synapse baseline `per_syn_T100_good`
on CPU, **90.4240 %**: i.e. at least **89.4240 %**.

**Baseline.** The per-synapse model is Study 1's T=100 delay checkpoint
(`checkpoints/delay_T100/best.pth` in `Study1_Deliverable_v2`; byte-identical to
Study 2's `per_syn_T100_good`), CPU, same protocol: **90.4240 %**, delay table
**393,216 bit**. Its healthy hidden-spike export is Study 1's
`checkpoints/spikes/spikes_delay_T100.npz`.

## Storage (Step 6)

| model | delay storage (bit) | vs per-synapse |
|---|---|---|
| per-synapse | 393,216 | — |
| A | **24,576** (64×64×6) | −93.75 % |
| B 2-bit | **155,648** (24,576 + 65,536×2) | −60.4 % |
| B 3-bit | **221,184** (24,576 + 65,536×3) | −43.8 % |

**Memory share.** The delay-related storage is the delay table plus the
per-target-core window copies (the window is where the delay is applied). Weights
are 32-bit per parameter (Study 1 §5.3): the non-delay parameters are 173,588 in
all four models → 5,554,816 bit.

**double 100 % placement (51 cores)**

| model | weights (bit) | delay table (bit) | window copies (bit) | total memory (bit) | delay share | window share |
|---|---|---|---|---|---|---|
| per-synapse | 5,554,816 | 393,216 | 822,528 | 6,770,560 | 5.81 % | 12.15 % |
| A | 5,554,816 | 24,576 | 796,416 | 6,375,808 | 0.39 % | 12.49 % |
| B 2-bit | 5,554,816 | 155,648 | 809,472 | 6,519,936 | 2.39 % | 12.42 % |
| B 3-bit | 5,554,816 | 221,184 | 822,528 | 6,598,528 | 3.35 % | 12.47 % |

**single-layer 90 % placement (54 cores)**

| model | weights (bit) | delay table (bit) | window copies (bit) | total memory (bit) | delay share | window share |
|---|---|---|---|---|---|---|
| per-synapse | 5,554,816 | 393,216 | 870,912 | 6,818,944 | 5.77 % | 12.77 % |
| A | 5,554,816 | 24,576 | 801,792 | 6,381,184 | 0.39 % | 12.56 % |
| B 2-bit | 5,554,816 | 155,648 | 815,616 | 6,526,080 | 2.39 % | 12.50 % |
| B 3-bit | 5,554,816 | 221,184 | 857,088 | 6,633,088 | 3.33 % | 12.92 % |

**Spike-window storage.** The window reads below assume each target core holds
its own copy of the spike window: `n_cores × 256 × (L−1)` bits, where
L = win_slots. A single copy is `256 × (L−1)` bits.

| model | L (double 100 % / single 90 %) | single copy (bit) | copies, double 100 % (51 cores) | copies, single 90 % (54 cores) |
|---|---|---|---|---|
| per-synapse | 64 / 64 | 16,128 | 822,528 | 870,912 |
| A | 62 / 59 | 15,616 / 14,848 | 796,416 | 801,792 |
| B 2-bit | 63 / 60 | 15,872 / 15,104 | 809,472 | 815,616 |
| B 3-bit | 64 / 63 | 16,128 / 15,872 | 822,528 | 857,088 |

**Why a copy in every target core.** A window query is a local SRAM read: at
step t, target core c reads `spike_i[t − d_ij]` from the window row of source
neuron i. If the window existed only once, every other target core would have to
fetch that row over the NoC: 256 × 54 = 13,824 requests per step, ~1.38 M per
inference, ~5.5 hops on average — about 26 µJ of link energy for the requests
alone (a 64-bit reply doubles that). With a copy in every target core the query
is a local access: 1.024 µJ per inference for the window read. The price is the
copies (`n_cores × 256 × (L−1)` bits, 12–13 % of the model memory) and their
leakage (~0.3 µJ per inference). So the replication is the storage-for-locality
trade.

## Accuracy (Step 6)

CPU, same test set (2,264 samples), same sigma protocol as the baseline.
Δ is against the per-synapse baseline 90.4240 %.

**double 100 % placement** (`placement_k3_double100pct_cap16_retrained`)

| model | test accuracy | Δ (pt) | within 1.0 pt |
|---|---|---|---|
| per-synapse | 90.4240 % | — | — |
| A | 88.5526 % | −1.8714 | ✗ |
| B 2-bit | 89.2105 % | −1.2135 | ✗ |
| B 3-bit | 90.3509 % | −0.0731 | ✅ |

**single-layer 90 % placement** (`placement_k3_mix90pct_cap16_retrained`)

| model | test accuracy | Δ (pt) | within 1.0 pt |
|---|---|---|---|
| per-synapse | 90.4240 % | — | — |
| A | 89.0205 % | −1.4035 | ✗ |
| B 2-bit | 89.5322 % | −0.8918 | ✅ |
| B 3-bit | 89.0497 % | −1.3743 | ✗ |

The 2-bit/3-bit ranking flips between the two placements (double 100 %: 3-bit
passes; single-layer 90 %: 2-bit passes). Both runs use one seed; the 0.45 pt
difference between them is 11 test samples.

## Delay energy (Step 6)

Per inference, µJ. Same unit prices as Study 1: E_ACC = 10 pJ per SRAM access,
P_LEAK = 11.9 nW/bit, F = 2 GHz, T = 100.

**Why the window is read every step.** The window holds, for each source
neuron, its last `L−1` spike bits (one bit per time step). At step t the input
of target neuron j is the weighted sum over i of `spike_i[t − d_ij]`. The delay
`d_ij` is a fixed offset, but `t − d_ij` moves one step forward every step, and
the window shifts in one new spike bit every step — so the bit at that offset
is a different bit at every step: the value read at step t is `spike_i[t − d_ij]`;
the value read at step t−1 is not. The window is the only copy of these history
bits (the delayed spike is not stored anywhere else), so each connection's bit
has to be read from the window every step — that is where the per-step read
comes from.

**Target-core grouping (per step).** The reads are grouped by target core: one
group is one target core, holding all data of its k hidden2 neurons over the
256 source neurons. Words are packed across the source neurons of that group
(e.g. one 64-bit word holds 10 6-bit delay values or 32 2-bit residuals of the
target core's slice). Every time step each target core reads, from its own
local memory, all data for its k hidden2 neurons over all 256 source neurons:
no event filtering and no repeated read within the step. Values are packed in
64-bit words: 10 6-bit delay values; 32 2-bit residuals; 21 3-bit residuals;
10 6-bit D values; 64 window query bits. With k = the number of hidden2 neurons
in the target core (k = 1–16; mean 4.74 on single 90 %, 5.02 on double 100 %),
words per core per step:

- per-synapse delay: ceil(256k/10); spike window: ceil(256k/64) (one bit per
  connection).
- A: D ceil(54/10); spike window ceil(256/64) (one bit per source neuron: the
  same D serves all k target neurons of the core).
- B 2-bit: residual ceil(256k/32) + D ceil(54/10); spike window ceil(256k/64).
- B 3-bit: residual ceil(256k/21) + D ceil(54/10); spike window ceil(256k/64).

The numbers below come from the actual placement (54 cores on single 90 %, 51
on double 100 %), rounded up per core. Per-step words (single 90 %): delay
6,579 / 324 / 2,372 / 3,472 and window 1,024 / 216 / 1,024 / 1,024 for
per-synapse / A / B 2-bit / B 3-bit. The window is replicated per target core
(see Storage); its leakage is included in the full-energy tables.

| | per-synapse | A | B 2-bit | B 3-bit |
|---|---|---|---|---|
| window_read µJ (double 100 %) | 1.024 | 0.204 | 1.024 | 1.024 |
| table_read µJ (double 100 %) | 6.576 | 0.306 | 2.354 | 3.456 |
| delay-table leak µJ | 0.1412 | 0.0089 | 0.0553 | 0.0787 |
| window_read µJ (single 90 %) | 1.024 | 0.216 | 1.024 | 1.024 |
| table_read µJ (single 90 %) | 6.579 | 0.324 | 2.372 | 3.472 |
| delay-table leak µJ | 0.1412 | 0.0089 | 0.0559 | 0.0789 |

The **delay-table leak** is the delay table only (`delay_bits × P_LEAK × t_inf`).
The `leak` column of the full-energy tables below is the whole SRAM leakage
(state + per-core window copies + delay table).

**Full energy.** Total = synaptic + neuron + state + window_read + table_read +
leak_sram + comm, with weights resident and the delay table plus the per-target-
core window copies in SRAM. Weight leakage is reported separately
(not in the total); if the weights were also in SRAM, add `weight_read = SOP ×
10 pJ`.

**double 100 % placement (µJ per inference)**

| model | synaptic | neuron | state | window | table | leak (state+window copies+delay) | comm (merged) | **total (merged)** | Δ vs per-syn | comm (unmerged) | **total (unmerged)** | Δ vs per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 1.024 | 6.576 | 0.443 | 2.430 | **15.163** | — | 4.534 | **17.267** | — |
| A | 3.467 | 0.236 | 1.024 | 0.204 | 0.306 | 0.304 | 2.449 | **7.989** | **−7.174 (−47.3 %)** | 4.559 | **10.099** | **−7.168 (−41.5 %)** |
| B 2-bit | 3.392 | 0.236 | 1.024 | 1.024 | 2.354 | 0.349 | 2.469 | **10.848** | −4.315 (−28.5 %) | 4.394 | **12.773** | −4.494 (−26.0 %) |
| B 3-bit | 3.397 | 0.236 | 1.024 | 1.024 | 3.456 | 0.377 | 2.443 | **11.956** | −3.207 (−21.1 %) | 4.416 | **13.929** | −3.338 (−19.3 %) |

**single-layer 90 % placement (µJ per inference)**

| model | synaptic | neuron | state | window | table | leak (state+window copies+delay) | comm (merged) | **total (merged)** | Δ vs per-syn | comm (unmerged) | **total (unmerged)** | Δ vs per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 1.024 | 6.579 | 0.460 | 2.662 | **15.415** | — | 4.784 | **17.537** | — |
| A | 3.455 | 0.236 | 1.024 | 0.216 | 0.324 | 0.305 | 2.727 | **8.287** | **−7.128 (−46.2 %)** | 4.716 | **10.276** | **−7.261 (−41.4 %)** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 1.024 | 2.372 | 0.355 | 2.767 | **11.210** | −4.205 (−27.3 %) | 4.775 | **13.218** | −4.319 (−24.6 %) |
| B 3-bit | 3.406 | 0.236 | 1.024 | 1.024 | 3.472 | 0.390 | 2.683 | **12.235** | −3.180 (−20.6 %) | 4.637 | **14.189** | −3.348 (−19.1 %) |

In both tables only the comm term changes between the merged and the unmerged
column; Δ vs per-syn is the model's total minus the per-synapse total under the
same comm convention. Weight leakage is reported separately (not in the total):
1.995 / 2.016 / 1.973 / 1.976 µJ (double 100 %) and 1.995 / 2.009 / 1.996 / 1.981
µJ (single 90 %) for per-synapse / A / B 2-bit / B 3-bit. If the weights are also
in SRAM, add `weight_read = SOP × 10 pJ` to the total: 53.285 / 46.510 / 48.541 /
49.700 µJ (double 100 %) and 53.538 / 46.678 / 49.342 / 50.085 µJ (single 90 %),
merged column.

**Energy table requested by the advisor (Item 2) — single-layer 90 % placement,
merged packets, µJ per inference:**

| model | synaptic | neuron | state | window read | table read | leak (state+window copies+delay) | comm | **total** | vs per-synapse |
|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 1.024 | 6.579 | 0.460 | 2.662 | **15.415** | — |
| A | 3.455 | 0.236 | 1.024 | 0.216 | 0.324 | 0.305 | 2.727 | **8.287** | **−7.128 (−46.2 %)** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 1.024 | 2.372 | 0.355 | 2.767 | **11.210** | −4.205 (−27.3 %) |

Weights resident; weight leakage is reported separately, as above.

Other per-inference numbers (double 100 % / single 90 %): rec_ops 1,202,608 (both);
t_inf 30.18 µs (per-synapse); A 30.49 / 30.39; B 2-bit 29.85 / 30.19; B 3-bit
29.89 / 29.97 µs; window slots L = 64 / 64 (per-synapse), 62 / 59 (A), 63 / 60
(B 2-bit), 64 / 63 (B 3-bit).

**Source–(neuron, target core) grouping (per step).** The same per-step reads,
counted by (source neuron, target core) group: one group per source neuron and
target core, and words are packed only inside a group (nothing across source
neurons or across target cores). Window: the group's k 1-bit queries = 1 word
per group (256 × n_cores words per step); per-synapse delay ceil(6k/64) words
per group; B residual 1 word per group; D one word per (source core, target
core) per step. The window is in the per-target-core copies (same storage and
leak as above).

| | per-synapse | A | B 2-bit | B 3-bit |
|---|---|---|---|---|
| window_read µJ (double 100 %) | 13.056 | 13.056 | 13.056 | 13.056 |
| table_read µJ (double 100 %) | 14.592 | 2.601 | 15.657 | 15.657 |
| delay-table leak µJ | 0.1412 | 0.0089 | 0.0553 | 0.0787 |
| window_read µJ (single 90 %) | 13.824 | 13.824 | 13.824 | 13.824 |
| table_read µJ (single 90 %) | 15.360 | 2.916 | 16.740 | 16.740 |
| delay-table leak µJ | 0.1412 | 0.0089 | 0.0559 | 0.0789 |

**Full energy.** Total = synaptic + neuron + state + window_read + table_read +
leak_sram + comm, with weights resident and the delay table plus the per-target-
core window copies in SRAM.

**double 100 % placement (µJ per inference)**

| model | synaptic | neuron | state | window | table | leak (state+window copies+delay) | comm (merged) | **total (merged)** | Δ vs per-syn | comm (unmerged) | **total (unmerged)** | Δ vs per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 13.056 | 14.592 | 0.443 | 2.430 | **35.211** | — | 4.534 | **37.316** | — |
| A | 3.467 | 0.236 | 1.024 | 13.056 | 2.601 | 0.304 | 2.449 | **23.136** | **−12.075 (−34.3 %)** | 4.559 | **25.246** | **−12.070 (−32.3 %)** |
| B 2-bit | 3.392 | 0.236 | 1.024 | 13.056 | 15.657 | 0.349 | 2.469 | **36.183** | +0.972 (+2.8 %) | 4.394 | **38.108** | +0.792 (+2.1 %) |
| B 3-bit | 3.397 | 0.236 | 1.024 | 13.056 | 15.657 | 0.377 | 2.443 | **36.189** | +0.978 (+2.8 %) | 4.416 | **38.162** | +0.846 (+2.3 %) |

**single-layer 90 % placement (µJ per inference)**

| model | synaptic | neuron | state | window | table | leak (state+window copies+delay) | comm (merged) | **total (merged)** | Δ vs per-syn | comm (unmerged) | **total (unmerged)** | Δ vs per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 13.824 | 15.360 | 0.460 | 2.662 | **36.996** | — | 4.784 | **39.118** | — |
| A | 3.455 | 0.236 | 1.024 | 13.824 | 2.916 | 0.305 | 2.727 | **24.487** | **−12.509 (−33.8 %)** | 4.716 | **26.475** | **−12.643 (−32.3 %)** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 13.824 | 16.740 | 0.355 | 2.767 | **38.378** | +1.382 (+3.7 %) | 4.775 | **40.385** | +1.267 (+3.2 %) |
| B 3-bit | 3.406 | 0.236 | 1.024 | 13.824 | 16.740 | 0.390 | 2.683 | **38.303** | +1.307 (+3.5 %) | 4.637 | **40.258** | +1.139 (+2.9 %) |

Weight leakage is reported separately (not in the total): 1.995 / 2.016 / 1.973 /
1.976 µJ (double 100 %) and 1.995 / 2.009 / 1.996 / 1.981 µJ (single 90 %). If the
weights are also in SRAM, add `weight_read = SOP × 10 pJ`: 73.333 / 61.657 /
73.876 / 73.933 µJ (double 100 %) and 75.119 / 62.878 / 76.510 / 76.153 µJ
(single 90 %), merged column.

**Advisor Item 2 table (same format, source grouping) — single-layer 90 %,
merged packets, µJ per inference:**

| model | synaptic | neuron | state | window read | table read | leak (state+window copies+delay) | comm | **total** | vs per-synapse |
|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 13.824 | 15.360 | 0.460 | 2.662 | **36.996** | — |
| A | 3.455 | 0.236 | 1.024 | 13.824 | 2.916 | 0.305 | 2.727 | **24.487** | **−12.509 (−33.8 %)** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 13.824 | 16.740 | 0.355 | 2.767 | **38.378** | +1.382 (+3.7 %) |

**Why the two groupings rank model B differently.** In the target-core grouping
the whole target-core slice may be packed across source neurons: a 64-bit word
holds 10 6-bit delays but 32 2-bit residuals, so the residual read is 3.2×
cheaper than the per-synapse delay read (2,048 + 324 vs 6,579 words per step).
In the (source neuron, target core) grouping words are packed only inside a
group: the delay needs ceil(6k/64) = 1–2 words per group and the residual
ceil(2k/64) = 1 word per group, so per source neuron that is 60 vs 54 words —
almost the same — and model B still reads D (2,916 words per step). Hence model
B is cheaper in the first grouping but slightly more expensive in the second.

## Communication energy (merged packet — 2B only)

**The 2B merged packet is different from Study 1 and Study 2.** Those use one
packet per (spike, target core). 2B merges all spikes of one source core in one
time step into a single bitmap packet: one packet per (step, source core, target
core). The numbers below use that 2B rule; the unmerged column (one packet per
spike per target core) is given for reference.

**Using the merged packet does not change the conclusions of Study 1 or Study 2.**
Those two studies keep their own accounting and their numbers are not changed.
The merged rule only lowers the communication term (a ~10 % share of the total
energy in Study 1), so the time-state share in criterion (a) can only rise and
criterion (a) stays satisfied in all six placements; and Study 2's negative
result — router holds save no storage, and the net energy is −0.282 µJ, below the
uncertainty of the energy model — does not rest on the packet count. So the
merged-packet convention is reported here for Study 2B only.

comm = hops × 3.5 pJ (Davies et al. 2018 per-tile-hop). µJ per inference:

| | double 100 % merged | double 100 % unmerged | single 90 % merged | single 90 % unmerged |
|---|---|---|---|---|
| per-synapse | 2.430 | 4.534 | 2.662 | 4.784 |
| A | 2.449 | 4.559 | 2.727 | 4.716 |
| B 2-bit | 2.469 | 4.394 | 2.767 | 4.775 |
| B 3-bit | 2.443 | 4.416 | 2.683 | 4.637 |

(double 100 %: 50 target cores; single 90 %: 53 target cores. I.e. the merged
packet reduces packets by 45.8 % / 43.7 % and hops by 46.4 % / 44.4 % for
per-synapse.)

## Other checks

**Buffer peak (cycle-level).** `net_iq/iq_sim` (5 ports × 16 VC × 8 flit = 640
flit per router, iSLIP, credit), busiest 5 (sample, step) instances of the whole
test set, for R1 (one packet per spike per target core) and R2 (the merged
packet). Maximum per-router occupancy in flits:

| | double 100 % | single 90 % |
|---|---|---|
| per-synapse | 62 (9.7 %) | 60 (9.4 %) |
| A | 71 (11.1 %) | 66 (10.3 %) |
| B 2-bit | 67 (10.5 %) | 66 (10.3 %) |
| B 3-bit | 75 (11.7 %) | 64 (10.0 %) |

**Jitter.** 2B has no hold packets, so the step-level hold-slot simulation has
peak occupancy 0 and zero waiting: no delay jitter. Only the transit time matters
(cycle-level, far below one time step).

## Conclusions

- **Storage** matches the estimate: A 24,576 bit (−93.75 %), B 2-bit 155,648 bit
  (−60.4 %), B 3-bit 221,184 bit (−43.8 %).
- **Accuracy cost**, with the 1.0-point threshold set before training
  (≥ 89.4240 %): on double 100 %, only **B 3-bit** passes (−0.0731 pt); on
  single-layer 90 %, only **B 2-bit** passes (−0.8918 pt). A never passes.
- The plain core-pair table (A) costs 1.87 / 1.40 points. The residual brings the
  cost down to about −0.07 / −0.89 points, but with a single seed the 2-bit and
  3-bit variants trade places between placements.
- **Energy** (weights resident, delay table and per-core window copies in SRAM,
  per-step dense reads, per inference): A is 47 % / 46 % cheaper than per-synapse
  (7.99 vs 15.16 on double 100 %, 8.29 vs 15.42 on single 90 %); B 2-bit is
  28 % / 27 % cheaper (10.85 / 11.21 vs 15.16 / 15.42 µJ); B 3-bit is 21 % / 21 %
  cheaper (11.96 / 12.24 µJ).
- **Communication** uses the 2B merged packet (lower than Study 1 / Study 2's per
  spike per target core accounting).

## Files

```
study2b/corepair_layer.py      CorePairRecdel / CorePairResidualRecdel
study2b/corepair_model.py      make_model_class (SNN_corepair / _res / _res3bit)
study2b/placements.py          paths: placements, weights, Study 1 baseline
study2b/train_s2b.py           training entry (registers the class, runs experiments/train.py)
study2b/eval_cpu.py            CPU accuracy (--placement double100|mix90)
study2b/measure_energy.py      delay energy (--placement)
study2b/measure_comm.py        merged-packet communication (--placement)
study2b/total_energy.py        full energy components and totals
study2b/target_group_energy.py per-step accounting, target-core grouping
study2b/source_group_energy.py per-step accounting, (source neuron, target core) grouping
study2b/buffer_peak.py         cycle-level buffer peak (--placement)
study2b/sim_jitter.py          step-level jitter check
study2b/net/, study2b/net_iq/, study2b/sim_hold_steps_v3.py
                               self-contained copies of the two simulators
                               (topology, IQ router, step-level hold sim)

placements/placement_k3_double100pct_cap16_retrained.npz
placements/placement_k3_mix90pct_cap16_retrained.npz

results/eval_cpu_double100.json
results/eval_cpu_mix90.json
results/study2b_energy_double100.json
results/study2b_energy_mix90.json
results/study2b_comm_double100.json
results/study2b_comm_mix90.json
results/study2b_total_energy.json
results/study2b_target_group_energy.json
results/study2b_source_group_energy.json
results/study2b_memory_share.json
results/study2b_buffer_peak_double100.json
results/study2b_buffer_peak_mix90.json
results/sim_corepair_jitter.json

study2b/weight/   (double 100 %: corepair_T100, corepair_res_T100_ste,
                   corepair_res3bit_T100; single 90 %: mix90_results_modelA,
                   mix90_results_2bits, mix90_results_3bits)
spikes/           spikes_{A_corepair,B_2bit,B_3bit}_T100.npz        (double 100 %)
                  spikes_{A_corepair,B_2bit,B_3bit}_mix90_T100.npz  (single 90 %)
```

## Reproducing (Study 1 + this repository only)

Everything needed is in this repository (`placements/`, `study2b/weight/`,
`spikes/`) or in the Study 1 deliverable (`training_bundle.zip`,
`checkpoints/delay_T100/best.pth`, `checkpoints/spikes/spikes_delay_T100.npz`).
**No Study 2 checkout is needed.** Paths below assume the Colab layout:
`/content/DelRec`, `/content/Study1_Deliverable_v2`,
`/content/Study2_Deliverable_V2`.

### 1. Environment (same as Study 1)

Colab, Python 3.12 runtime:

```bash
git clone https://github.com/alexmaxad/DelRec.git /content/DelRec
cd /content/DelRec && pip install -r requirements.txt   # numpy 1.26.4, torch 2.5.1, spikingjelly d4fee3a
# runtime -> Restart session (numpy ABI)
mkdir -p Datasets/SHD && cd Datasets/SHD
wget -q https://zenkelab.org/datasets/shd_train.h5.zip
wget -q https://zenkelab.org/datasets/shd_test.h5.zip
unzip -oq shd_train.h5.zip && unzip -oq shd_test.h5.zip
```

Study 1's `training_bundle.zip` (the final DelRec files, no patching):

```bash
git clone https://github.com/mengxin330/Study1_Deliverable_V2.git /content/Study1_Deliverable_v2
unzip -q /content/Study1_Deliverable_v2/training_bundle.zip -d /content/bundle
cp /content/bundle/delrec/config_T100.py  /content/DelRec/configs/perf_SHD.py
cp /content/bundle/delrec/loaders_T100.py /content/DelRec/src/delrec/datasets/loaders.py
cp /content/bundle/delrec/utils.py        /content/DelRec/src/delrec/utils.py
cp /content/bundle/delrec/networks_shd.py /content/DelRec/src/delrec/networks_shd.py
```

This repository:

```bash
git clone https://github.com/mengxin330/Study2_Deliverable_V2.git /content/Study2_Deliverable_V2
```

### 2. Train (Steps 1–4; three models × two placements)

Run from `/content/DelRec`. `--seeds 1111 --epochs 10` are the defaults and match
`per_syn_T100_good`.

```bash
cd /content/DelRec
V2=/content/Study2_Deliverable_V2
A=$V2/placements/placement_k3_mix90pct_cap16_retrained.npz
python -u $V2/study2b/train_s2b.py --assign $A --out /content/work/exp/corepair_mix90_T100
python -u $V2/study2b/train_s2b.py --assign $A --residual --residual-bits 2 --out /content/work/exp/corepair_res_mix90_T100
python -u $V2/study2b/train_s2b.py --assign $A --residual --residual-bits 3 --out /content/work/exp/corepair_res3bit_mix90_T100
```

For the double 100 % placement use
`--assign $V2/placements/placement_k3_double100pct_cap16_retrained.npz` and the
run names `corepair_T100`, `corepair_res_T100_ste`, `corepair_res3bit_T100`.

The evaluation scripts read the checkpoints listed in `study2b/placements.py`
(`study2b/weight/...`); copy each run's `best.pth` to the matching path (the
committed weights are those runs).

### 3. Evaluate and measure

```bash
cd /content/Study2_Deliverable_V2
for P in double100 mix90; do
  python study2b/eval_cpu.py      --delrec /content/DelRec --placement $P
  python study2b/measure_energy.py --delrec /content/DelRec --placement $P
  python study2b/measure_comm.py   --delrec /content/DelRec --placement $P
  python study2b/buffer_peak.py    --delrec /content/DelRec --placement $P
done
python study2b/total_energy.py
python study2b/target_group_energy.py
python study2b/source_group_energy.py
```

The outputs are the `results/*_<placement>.json` and
`results/study2b_total_energy.json` files listed above. The per-synapse baseline
is Study 1's `checkpoints/delay_T100/best.pth`; its spike export is Study 1's
`checkpoints/spikes/spikes_delay_T100.npz` (use `--study1` if the Study 1
directory is not the sibling of this repository). The optional step-level jitter
check has no hold packets by construction:

```bash
python study2b/sim_jitter.py 20 double100    # -> results/sim_corepair_jitter.json
```

`train_s2b.py --dry` builds the model, runs one forward/backward step, and
prints the delay gradient norm without training.
