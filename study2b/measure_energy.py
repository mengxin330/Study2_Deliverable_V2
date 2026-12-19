"""Measure the delay-table energy of the four Study 2B checkpoints.

Same accounting as Study 1 (``scripts/study1_measure.py`` in Study1_Deliverable_v2):

    E_ACC  = 10 pJ per SRAM access, P_LEAK = 11.9 nW/bit, F = 2 GHz
    t_inf  = (SOP + N*T*d_state) / (ncores * F)          N = 512, d_state = 1
    SOP    = input events*256 + hidden1 spikes*256 + hidden2 spikes*276
    rec_ops= hidden2 spikes * 256 (only these consult the delay table)

Delay-related terms:
    window read  = rec_ops * E_ACC           (baseline window, every model)
    table read   = rec_ops * E_ACC * nreads  (nreads: 1 per-synapse / core-pair,
                                              2 for core-pair + residual)
    delay leak   = delay_bits * P_LEAK * t_inf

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


def measure(model, test_loader, device):
    """Count input events and hidden1/hidden2 spikes per sample (mean)."""
    from delrec.utils import reset_states
    mods = dict(model.named_modules())
    s_in = s_h1 = s_h2 = 0
    n = 0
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
    return dict(n=n, input=s_in / n, h1=s_h1 / n, h2=s_h2 / n)


def energy(meas, delay_bits, nreads, max_d, win_slots):
    sop = (meas["input"] * FANOUT["input"] + meas["h1"] * FANOUT["hidden1"]
           + meas["h2"] * FANOUT["hidden2"])
    rec_ops = meas["h2"] * 256
    total_mac = sop + N_STATE * T * D_STATE
    t_inf = total_mac / (NCORES * F)
    pj_per_bit = P_LEAK * t_inf * 1e12
    win_bits = 256 * max(win_slots - 1, 0)
    state_bits = N_STATE * D_STATE * 32

    out = dict(sop=sop, rec_ops=rec_ops, t_inf_us=t_inf * 1e6,
               delay_bits=delay_bits, win_bits=win_bits, state_bits=state_bits,
               window_read_uJ=rec_ops * E_ACC / 1e6,
               table_reads=nreads,
               table_read_uJ=rec_ops * E_ACC * nreads / 1e6,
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

    config = importlib.import_module("configs.perf_SHD").Config()
    config.seed = 1111
    config.num_workers = 0
    device = torch.device("cpu")
    seed_everything(seed=config.seed, is_cuda=False)
    _, _, test_loader = load_dataset(config)

    from study2b import placements as P
    assign = torch.tensor(np.load(P.PLACEMENTS[args.placement])["assign"],
                          dtype=torch.long)
    W = P.WEIGHTS[args.placement]

    B2 = make_model_class(assign, residual=True, residual_bits=2)
    B3 = make_model_class(assign, residual=True, residual_bits=3)

    specs = [
        ("per_syn", zoo.SNN_synaptic_recurrent_delays,
         P.baseline_ckpt(args.study1),
         393216, 1),
        ("A_corepair", make_model_class(assign, residual=False),
         W["A_corepair"],
         24576, 1),
        ("B_2bit", B2,
         W["B_2bit"],
         24576 + 65536 * 2, 2),
        ("B_3bit", B3,
         W["B_3bit"],
         24576 + 65536 * 3, 2),
    ]

    results = {}
    for name, cls, ckpt, dbits, nreads in specs:
        model = cls(config).to(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        for e in range(config.epochs):
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    m.update_sigma(e)
        if hasattr(model, "round_residuals"):
            model.round_residuals(True)
        meas = measure(model, test_loader, device)
        # effective delay max for window depth L:
        # L = ceil(1 + max_d + (1 + sigma)) + 1
        layer = next(m for m in model.modules() if isinstance(m, axonal_recdel))
        if hasattr(layer, "effective_delays"):
            max_d = float(layer.effective_delays().detach().max())
        else:
            max_d = float(layer.recurrent_delays.detach().max())
        # Study 1's window convention: sigma = 10 (training-time spread)
        win_slots = int(np.ceil(1 + max_d + (1 + 10.0))) + 1
        e = energy(meas, dbits, nreads, max_d, win_slots)
        results[name] = dict(measure=meas, **e)
        print(f"\n{name}: spikes in {meas['input']:.0f} h1 {meas['h1']:.1f} h2 {meas['h2']:.1f} "
              f"rec_ops {e['rec_ops']:,.0f}")
        print(f"   t_inf {e['t_inf_us']:.1f} us  window {e['window_read_uJ']:.3f} uJ  "
              f"table {e['table_read_uJ']:.3f} uJ  leak {e['delay_leak_uJ']:.4f} uJ  "
              f"slots {win_slots}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
