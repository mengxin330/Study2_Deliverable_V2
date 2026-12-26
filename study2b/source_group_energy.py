"""Per-step dense energy, SOURCE-(neuron, target core) grouping.

One group per (source neuron, target core) pair: the k connections of that
pair (k = hidden2 neurons in the target core).  Words are packed only inside
a group -- nothing is packed across source neurons or across target cores:

    spike window      k 1-bit queries -> 1 word per group
    per_syn delay     ceil(6k / 64) words per group
    B 2-bit residual  ceil(2k / 64) = 1 word per group
    B 3-bit residual  ceil(3k / 64) = 1 word per group
    D                 one 6-bit value per (source core, target core) per step
                      (read once per core pair; shared by the source neurons of
                      the source core)

Per step: 256 source neurons x n_cores target cores groups.
The spike window is replicated in every target core (same storage as the
target-core grouping).

Reads results/study2b_energy_<placement>.json (sop, t_inf_us, delay_bits,
win_bits, state_bits) and study2b_comm_<placement>.json and writes
results/study2b_source_group_energy.json.

Usage: python study2b/source_group_energy.py
"""
import json
import math
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parent / "results"
P = HERE.parent / "placements"
E_ACC = 10.0        # pJ per 64-bit word access
P_LEAK = 11.9e-9    # W/bit
E_AC, E_MAC = 0.9, 4.6
W_BITS = 173588 * 32
T = 100
PLACEMENTS = {"double100": "placement_k3_double100pct_cap16_retrained.npz",
              "mix90": "placement_k3_mix90pct_cap16_retrained.npz"}
MODELS = ["per_syn", "A_corepair", "B_2bit", "B_3bit"]


def words(k, model, ncores):
    """word reads per step, summed over the 256 source neurons."""
    k = np.asarray(k)
    w6 = int(np.ceil(k * 6 / 64).sum())
    w2 = int(np.ceil(k * 2 / 64).sum())
    w3 = int(np.ceil(k * 3 / 64).sum())
    win = 256 * ncores                      # 1 word per (source neuron, core)
    if model == "per_syn":
        delay = 256 * w6
    elif model == "A_corepair":
        delay = ncores * ncores             # D per (source core, target core)
    elif model == "B_2bit":
        delay = 256 * w2 + ncores * ncores
    else:
        delay = 256 * w3 + ncores * ncores
    return delay, win


def main():
    out = {}
    for pl, fname in PLACEMENTS.items():
        assign = np.load(P / fname)["assign"].astype(int)
        used = np.unique(assign)
        k = np.bincount(assign, minlength=64)[used]
        ncores = int(used.size)
        ev = json.loads((R / f"study2b_energy_{pl}.json").read_text(encoding="utf-8"))
        cm = json.loads((R / f"study2b_comm_{pl}.json").read_text(encoding="utf-8"))
        out[pl] = {"n_cores": ncores, "k": k.tolist(), "models": {}}
        for m in MODELS:
            e, c = ev[m], cm[m]
            delay_words, win_words = words(k, m, ncores)
            delay_uJ = delay_words * T * E_ACC / 1e6
            win_uJ = win_words * T * E_ACC / 1e6
            t_inf_us = float(e["t_inf_us"])
            win_bits = int(e["win_bits"])
            win_copy_bits = ncores * win_bits
            leak_uJ = (int(e["state_bits"]) + win_copy_bits
                       + int(e["delay_bits"])) * P_LEAK * t_inf_us * 1e-6 * 1e6
            syn = float(e["sop"]) * E_AC / 1e6
            neu = 512 * T * 1 * E_MAC / 1e6
            state = 512 * T * 1 * 2 * E_ACC / 1e6
            comm = float(c["comm_merged_uJ"]) / 2264.0
            comm_unm = float(c["comm_unmerged_uJ"]) / 2264.0
            total = syn + neu + state + delay_uJ + win_uJ + leak_uJ + comm
            total_unm = syn + neu + state + delay_uJ + win_uJ + leak_uJ + comm_unm
            weight_leak = W_BITS * P_LEAK * t_inf_us * 1e-6 * 1e6
            weight_read = float(e["sop"]) * E_ACC / 1e6
            out[pl]["models"][m] = {
                "delay_word_reads_per_inference": delay_words * T,
                "window_word_reads_per_inference": win_words * T,
                "delay_table_uJ": delay_uJ, "window_read_uJ": win_uJ,
                "window_copy_bits": win_copy_bits,
                "leak_sram_uJ": leak_uJ,
                "synaptic_uJ": syn, "neuron_uJ": neu, "state_uJ": state,
                "comm_uJ": comm, "comm_unmerged_uJ": comm_unm,
                "total_uJ": total, "total_unmerged_uJ": total_unm,
                "weight_leak_uJ": weight_leak, "weight_read_uJ": weight_read,
                "total_w_sram_uJ": total + weight_read,
                "t_inf_us": t_inf_us, "win_slots": int(e["win_slots"]),
            }
        base = out[pl]["models"]["per_syn"]
        for m in MODELS:
            v = out[pl]["models"][m]
            v["delta_vs_per_syn_uJ"] = v["total_uJ"] - base["total_uJ"]
            v["delta_vs_per_syn_pct"] = 100 * v["delta_vs_per_syn_uJ"] / base["total_uJ"]
            v["delta_vs_per_syn_unmerged_uJ"] = v["total_unmerged_uJ"] - base["total_unmerged_uJ"]
            v["delta_vs_per_syn_unmerged_pct"] = (100 * v["delta_vs_per_syn_unmerged_uJ"]
                                                  / base["total_unmerged_uJ"])
        print(pl, "cores", ncores, "sum k", int(k.sum()))
        for m in MODELS:
            v = out[pl]["models"][m]
            print("  %-11s delay %6d  win %6d  uJ delay %.3f win %.3f total %.3f (%.1f%%)"
                  % (m, v["delay_word_reads_per_inference"],
                     v["window_word_reads_per_inference"], v["delay_table_uJ"],
                     v["window_read_uJ"], v["total_uJ"], v["delta_vs_per_syn_pct"]))
    dst = R / "study2b_source_group_energy.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("written ->", dst)


if __name__ == "__main__":
    main()
