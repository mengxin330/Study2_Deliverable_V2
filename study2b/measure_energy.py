"""Measure the delay-table and window energy of the four Study 2B checkpoints.

Same unit prices as Study 1 (``scripts/study1_measure.py`` in Study1_Deliverable_v2):

    E_ACC  = 10 pJ per SRAM access, P_LEAK = 11.9 nW/bit, F = 2 GHz
    t_inf  = (SOP + N*T*d_state) / (ncores * F)          N = 512, d_state = 1
    SOP    = input events*256 + hidden1 spikes*256 + hidden2 spikes*276
    rec_ops= hidden2 spikes * 256 (only these consult the delay table)

Packed-word accounting (advisor email 5, Item 2): one access per 64-bit memory
word read, grouped by (spike, target core) --
    k = hidden2 neurons in the target core (counted from the placement)
    per_syn delay table  ceil(6k/64) words per (spike, target core)
    B residual           ceil(2k/64) words per (spike, target core)
    spike window         one source-neuron window row (L-1 bits, <= 63) = 1 word
                         per (spike, target core)
    D (A, B)             one 6-bit value per merged packet -> 1 word per packet
    window read          E_ACC per word
    delay leak           delay_bits * P_LEAK * t_inf

Usage:
    python study2b/measure_energy.py --delrec D:/DelRec --placement mix90
    python study2b/measure_energy.py --delrec D:/DelRec --placement double100

The per-synapse baseline comes from Study 1 (checkpoints/delay_T100/best.pth);
the placement and the trained weights are in this repository.
"""
import argparse
import importlib
import json
import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT.parent)]

E_ACC = 10.0          # pJ
P_LEAK = 11.9e-9      # W/bit
F = 2e9               # Hz
N_STATE = 512
D_STATE = 1
T = 100
NCORES = 64
FANOUT = dict(input=256, hidden1=256, hidden2=276)


def _inprocess_dataloader():
    import torch.utils.data as tud
    orig = tud.DataLoader

    class DL(orig):
        def __init__(self, *a, **kw):
            kw["num_workers"] = 0
            kw.pop("persistent_workers", None)
            kw.pop("prefetch_factor", None)
            super().__init__(*a, **kw)

    tud.DataLoader = DL


def measure(model, test_loader, device, assign_np):
    """Per-sample input/h1/h2 spikes and merged-packet groups."""
    from delrec.utils import reset_states
    mods = dict(model.named_modules())
    s_in = s_h1 = s_h2 = 0
    n = 0
    groups = 0
    used = np.unique(assign_np)
    model.eval()
    with torch.no_grad():
        for inputs, targets, _ in test_loader:
            x = inputs.permute(1, 0, 2).float().to(device)   # (T, B, Nin)
            b = x.shape[1]
            n += b
            s_in += float(x.sum().item())
            reset_states(model=model)
            model(x)
            for key in ("layers.3", "layers.8"):
                sp = mods[key].spikes
                sp = sp.detach().cpu().numpy()
                if sp.ndim == 3 and sp.shape[1] == 1:
                    sp = sp[:, 0, :]
                cnt = int((sp > 0.5).sum())
                if key == "layers.3":
                    s_h1 += cnt
                else:
                    s_h2 += cnt
                    spb = (sp > 0.5)                      # (T, B, N)
                    act = np.zeros((spb.shape[0], spb.shape[1], NCORES),
                                   dtype=bool)
                    for c in used:
                        act[:, :, c] = spb[:, :, assign_np == c].any(axis=2)
                    groups += int(act.sum())
    return dict(n=n, input=s_in / n, h1=s_h1 / n, h2=s_h2 / n,
                groups=groups / n, n_used=int(used.size))


def energy(meas, delay_bits, max_d, win_slots, w6, w2, w1, kind):
    """kind: 'per_syn' | 'A' | 'B'."""
    sop = (meas["input"] * FANOUT["input"] + meas["h1"] * FANOUT["hidden1"]
           + meas["h2"] * FANOUT["hidden2"])
    rec_ops = meas["h2"] * 256
    total_mac = sop + N_STATE * T * D_STATE
    t_inf = total_mac / (NCORES * F)
    pj_per_bit = P_LEAK * t_inf * 1e12
    win_bits = 256 * max(win_slots - 1, 0)
    state_bits = N_STATE * D_STATE * 32
    packets = meas["groups"] * (meas["n_used"] - 1)

    window_words = meas["h2"] * w1
    if kind == "per_syn":
        table_words = meas["h2"] * w6
    elif kind == "A":
        table_words = packets
    else:                                            # B: D + residual
        table_words = packets + meas["h2"] * w2

    out = dict(sop=sop, rec_ops=rec_ops, t_inf_us=t_inf * 1e6,
               delay_bits=delay_bits, win_bits=win_bits, state_bits=state_bits,
               window_word_reads_per_inference=window_words,
               table_word_reads_per_inference=table_words,
               packets_merged_per_inference=packets,
               window_read_uJ=window_words * E_ACC / 1e6,
               table_read_uJ=table_words * E_ACC / 1e6,
               delay_leak_uJ=delay_bits * pj_per_bit / 1e6,
               state_window_leak_uJ=(state_bits + win_bits) * pj_per_bit / 1e6,
               total_leak_sram_uJ=(state_bits + win_bits + delay_bits) * pj_per_bit / 1e6,
               max_d=max_d, win_slots=win_slots)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delrec", default=r"D:\DelRec")
    ap.add_argument("--placement", choices=["double100", "mix90"], default="mix90")
    ap.add_argument("--study1", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = str(ROOT / "results" / f"study2b_energy_{args.placement}.json")

    root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(root), str(root / "src")]
    os.chdir(root)
    _inprocess_dataloader()

    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything
    import delrec.networks_shd as zoo
    from study2b.corepair_model import make_model_class
    from study2b import placements as P

    config = importlib.import_module("configs.perf_SHD").Config()
    config.seed = 1111
    config.num_workers = 0
    device = torch.device("cpu")
    seed_everything(seed=config.seed, is_cuda=False)
    _, _, test_loader = load_dataset(config)

    assign_np = np.load(P.PLACEMENTS[args.placement])["assign"]
    assign = torch.tensor(assign_np, dtype=torch.long)
    W = P.WEIGHTS[args.placement]
    cnt = np.bincount(assign_np, minlength=NCORES)
    k = cnt[np.unique(assign_np)]
    w6 = int(np.ceil(k * 6 / 64).sum())
    w2 = int(np.ceil(k * 2 / 64).sum())
    # one source-neuron window row is L-1 bits (<= 63) -> one 64-bit word per
    # (spike, target core) group, i.e. one word for each used core
    w1 = int(k.size)
    print(f"words per spike: delay6 {w6}  residual2 {w2}  window1 {w1}  "
          f"(cores {k.size}, k {k.min()}..{k.max()})")

    B2 = make_model_class(assign, residual=True, residual_bits=2)
    B3 = make_model_class(assign, residual=True, residual_bits=3)

    specs = [
        ("per_syn", zoo.SNN_synaptic_recurrent_delays,
         P.baseline_ckpt(args.study1), 393216, "per_syn"),
        ("A_corepair", make_model_class(assign, residual=False),
         W["A_corepair"], 24576, "A"),
        ("B_2bit", B2, W["B_2bit"], 24576 + 65536 * 2, "B"),
        ("B_3bit", B3, W["B_3bit"], 24576 + 65536 * 3, "B"),
    ]

    results = {}
    for name, cls, ckpt, dbits, kind in specs:
        model = cls(config).to(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        for e in range(config.epochs):
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    m.update_sigma(e)
        if hasattr(model, "round_residuals"):
            model.round_residuals(True)
        meas = measure(model, test_loader, device, assign_np)
        layer = next(m for m in model.modules() if isinstance(m, axonal_recdel))
        if hasattr(layer, "effective_delays"):
            max_d = float(layer.effective_delays().detach().max())
        else:
            max_d = float(layer.recurrent_delays.detach().max())
        win_slots = int(np.ceil(1 + max_d + (1 + 10.0))) + 1
        e = energy(meas, dbits, max_d, win_slots, w6, w2, w1, kind)
        results[name] = dict(measure=meas, **e)
        print(f"\n{name}: spikes in {meas['input']:.0f} h1 {meas['h1']:.1f} "
              f"h2 {meas['h2']:.1f} rec_ops {e['rec_ops']:,.0f}")
        print(f"   window {e['window_read_uJ']:.3f} uJ  table {e['table_read_uJ']:.3f} uJ  "
              f"leak {e['delay_leak_uJ']:.4f} uJ  slots {win_slots}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
