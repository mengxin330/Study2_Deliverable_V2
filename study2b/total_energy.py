"""Full energy components and total energy for Study 2B.

Same accounting as Study 1 (scripts/study1_measure.py):

    syn        = sop * E_AC                 E_AC  = 0.9 pJ
    neu        = N*T*d_state * E_MAC        E_MAC = 4.6 pJ
    state      = N*T*d_state * 2 * E_ACC    E_ACC = 10 pJ
    window_read= packed-word window reads * E_ACC   (64-bit word: one source-
                 neuron window row, L-1 bits <= 63, = 1 word per (spike, target
                 core) group; see measure_energy.py)
    table_read = packed-word delay-table reads * E_ACC
                 per_syn: ceil(6k/64) words per (spike, target core)
                 A: 1 word per merged packet (D)
                 B: 1 word per merged packet (D) + ceil(2k/64) words per
                    (spike, target core) (residual)
    leak_sram  = (state_bits + win_bits + delay_bits) * P_LEAK * t_inf
    comm       = merged-packet comm per inference  (study2b_comm_<placement>.json)
    weight_leak= 173,588 * 32 bit * P_LEAK * t_inf   (reported separately)
    weight_read= sop * E_ACC                          (only the w_sram case)

    total (w_res, delay table in SRAM) = syn+neu+state+window_read+table_read
                                         + leak_sram+comm
    total (w_sram)                     = total + weight_read

Reads results/study2b_energy_<placement>.json and study2b_comm_<placement>.json
and writes results/study2b_total_energy.json (both placements, merged and
unmerged comm, with the delta against per_syn).

Usage:  python study2b/total_energy.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / "results"

E_AC = 0.9        # pJ
E_MAC = 4.6       # pJ
E_ACC = 10.0      # pJ
P_LEAK = 11.9e-9  # W/bit
N = 512
T = 100
D_STATE = 1
N_SAMPLES = 2264
W_BITS = 173588 * 32

PLACEMENTS = ("double100", "mix90")
MODELS = ("per_syn", "A_corepair", "B_2bit", "B_3bit")


def main():
    out = {}
    for pl in PLACEMENTS:
        e = json.loads((R / f"study2b_energy_{pl}.json").read_text(encoding="utf-8"))
        c = json.loads((R / f"study2b_comm_{pl}.json").read_text(encoding="utf-8"))
        out[pl] = {}
        for m in MODELS:
            ev = e[m]
            sop = float(ev["sop"])
            rec_ops = float(ev["rec_ops"])
            t_inf_s = float(ev["t_inf_us"]) * 1e-6
            packets = float(c[m]["packets_merged"]) / N_SAMPLES
            comm = float(c[m]["comm_merged_uJ"]) / N_SAMPLES
            comm_unm = float(c[m]["comm_unmerged_uJ"]) / N_SAMPLES
            syn = sop * E_AC / 1e6
            neu = N * T * D_STATE * E_MAC / 1e6
            state = N * T * D_STATE * 2 * E_ACC / 1e6
            window_read = float(ev["window_read_uJ"])
            table_read = float(ev["table_read_uJ"])
            window_words = float(ev.get("window_word_reads_per_inference", 0.0))
            table_words = float(ev.get("table_word_reads_per_inference", 0.0))
            leak_sram = float(ev["total_leak_sram_uJ"])
            weight_leak = W_BITS * P_LEAK * t_inf_s * 1e6
            weight_read = sop * E_ACC / 1e6
            total = syn + neu + state + window_read + table_read + leak_sram + comm
            total_unm = total - comm + comm_unm
            out[pl][m] = {
                "synaptic_uJ": syn, "neuron_uJ": neu, "state_uJ": state,
                "window_read_uJ": window_read, "table_read_uJ": table_read,
                "window_word_reads_per_inference": window_words,
                "table_word_reads_per_inference": table_words,
                "packets_merged_per_inference": packets,
                "leak_sram_uJ": leak_sram, "comm_uJ": comm,
                "comm_unmerged_uJ": comm_unm,
                "total_w_res_d_sram_uJ": total,
                "total_w_res_d_sram_unmerged_uJ": total_unm,
                "weight_leak_uJ": weight_leak,
                "weight_read_uJ": weight_read,
                "total_w_sram_d_sram_uJ": total + weight_read,
                "delay_bits": ev["delay_bits"], "t_inf_us": ev["t_inf_us"],
            }
        b = out[pl]["per_syn"]
        for m in MODELS:
            v = out[pl][m]
            v["delta_vs_per_syn_merged_uJ"] = v["total_w_res_d_sram_uJ"] - b["total_w_res_d_sram_uJ"]
            v["delta_vs_per_syn_unmerged_uJ"] = (v["total_w_res_d_sram_unmerged_uJ"]
                                                - b["total_w_res_d_sram_unmerged_uJ"])
            v["delta_vs_per_syn_merged_pct"] = 100.0 * v["delta_vs_per_syn_merged_uJ"] / b["total_w_res_d_sram_uJ"]
            v["delta_vs_per_syn_unmerged_pct"] = 100.0 * v["delta_vs_per_syn_unmerged_uJ"] / b["total_w_res_d_sram_unmerged_uJ"]

    dst = R / "study2b_total_energy.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("written ->", dst)


if __name__ == "__main__":
    main()
