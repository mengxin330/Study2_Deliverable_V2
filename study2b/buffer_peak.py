"""Cycle-level buffer peak for per_syn, A, B 2-bit and B 3-bit.

Same procedure for either placement (double100 / mix90):

- input spikes: per_syn takes Study 1's healthy spike export; A / B2 / B3 are
  forwarded from their checkpoint (sigma replay, residual rounded) and saved to
  spikes/spikes_<name>[_mix90]_T100.npz
- for each model, rank all (sample, step) pairs by message count under the two
  packet rules:
    R1  one packet per (spike, target core)
    R2  one packet per (step, source core, target core)   (the 2B merged packet)
- simulate the 5 busiest instances with net_iq (5 ports x 16 VC x 8 flit = 640
  flit per router, iSLIP, credit) and report the max per-router occupancy

Usage:
    python study2b/buffer_peak.py --delrec D:/DelRec --placement mix90
    python study2b/buffer_peak.py --delrec D:/DelRec --placement double100
"""
import argparse
import importlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT.parent), str(HERE)]
from study2b import placements as P                 # noqa: E402

T = 100
SIDE = 8
NCORES = 64
N_SAMPLES = 2264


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


def collect_spikes(model, test_loader):
    from delrec.utils import reset_states
    mods = dict(model.named_modules())
    ss, tt, nn = [], [], []
    base = 0
    with torch.no_grad():
        for inputs, _tgt, _idx in test_loader:
            x = inputs.permute(1, 0, 2).float()
            reset_states(model=model)
            model(x)
            sp = mods["layers.8"].spikes.detach().cpu().numpy()
            if sp.ndim == 3 and sp.shape[1] == 1:
                sp = sp[:, 0, :]
            Tn, Bn, Nn = sp.shape
            for bi in range(Bn):
                ti, ni = np.nonzero(sp[:, bi, :] > 0.5)
                if ti.size:
                    ss.append(ti.astype(np.int32))
                    nn.append(ni.astype(np.int32))
                    tt.append(np.full(ti.size, base + bi, dtype=np.int32))
            base += Bn
    return np.concatenate(tt), np.concatenate(ss), np.concatenate(nn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delrec", default=r"D:\DelRec")
    ap.add_argument("--placement", choices=["double100", "mix90"], default="mix90")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--study1", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(root), str(root / "src")]
    os.chdir(root)
    _inprocess_dataloader()
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything
    from study2b.corepair_model import make_model_class
    from net_iq.iq_sim import simulate_network_iq
    from net.topology import Mesh

    config = importlib.import_module("configs.perf_SHD").Config()
    config.seed = 1111
    config.num_workers = 0
    seed_everything(seed=config.seed, is_cuda=False)
    _, _, test_loader = load_dataset(config)

    assign = np.load(P.PLACEMENTS[args.placement])["assign"]
    used = np.unique(assign)
    assign_t = torch.tensor(assign, dtype=torch.long)
    topo = Mesh(SIDE)
    W = P.WEIGHTS[args.placement]

    B2 = make_model_class(assign_t, residual=True, residual_bits=2)
    B3 = make_model_class(assign_t, residual=True, residual_bits=3)
    specs = [
        ("A_corepair", make_model_class(assign_t, residual=False), W["A_corepair"]),
        ("B_2bit", B2, W["B_2bit"]),
        ("B_3bit", B3, W["B_3bit"]),
    ]

    out = {"placement": P.PLACEMENTS[args.placement].stem, "topk": args.topk,
           "router": {"n_ports": 5, "n_vc": 16, "vc_depth": 8,
                      "cap_per_router_flits": 640, "cap_chip_flits": 64 * 640},
           "models": {}}

    def do_model(name, s, t, n):
        core = assign[n]
        base_k = s * T + t
        nstep = N_SAMPLES * T
        cnt_spk = np.bincount(base_k, minlength=nstep)
        u = np.unique(base_k * NCORES + core)
        cnt_core = np.bincount(u // NCORES, minlength=nstep)
        print(f"\n=== {name}: h2 spikes {s.size:,} ({s.size / N_SAMPLES:.1f}/sample)  "
              f"max spikes/step {cnt_spk.max()}  max active cores {cnt_core.max()}",
              flush=True)
        runs = []
        for rule, cnt in (("R1", cnt_spk), ("R2", cnt_core)):
            order = np.argsort(cnt)[::-1][:args.topk]
            for kk in order:
                si, ti = int(kk // T), int(kk % T)
                sel = base_k == si * T + ti
                srcs = ([int(assign[nid]) for nid in n[sel].tolist()] if rule == "R1"
                        else np.unique(core[sel]).tolist())
                msgs = []
                for src in srcs:
                    for dst in used.tolist():
                        if dst == src:
                            continue
                        msgs.append({"header": [int(dst)],
                                     "path": topo.path_rd(int(src), int(dst)),
                                     "t": 0, "src": int(src), "dst": int(dst)})
                t1 = time.time()
                res = simulate_network_iq(msgs, n_nodes=NCORES, topo=topo,
                                          n_ports=5, n_vc=16, vc_depth=8,
                                          n_end=0, n_payload=1,
                                          header_in_payload=True,
                                          record_occupancy=True)
                dt = time.time() - t1
                tr = np.array([m["delay"] for m in res["per_message"]
                               if m.get("delay") is not None], dtype=float)
                rec = {"rule": rule, "sample": si, "step": ti,
                       "n_messages": len(msgs), "cycles": int(res["cycles"]),
                       "peak_occupancy_flits": int(res.get("peak_occ", 0)),
                       "peak_over_cap": res.get("peak_occ", 0) / 640.0,
                       "mean_cycles": float(tr.mean()) if tr.size else None,
                       "p99": float(np.percentile(tr, 99)) if tr.size else None,
                       "max_cycles": float(tr.max()) if tr.size else None,
                       "sim_seconds": dt}
                runs.append(rec)
                print(f"  {rule} ({si},{ti}) msgs {len(msgs):,} peak "
                      f"{rec['peak_occupancy_flits']} flit "
                      f"({rec['peak_over_cap']*100:.1f} %) max {rec['max_cycles']}  {dt:.1f}s",
                      flush=True)
        best = max(runs, key=lambda r: r["peak_occupancy_flits"])
        out["models"][name] = {"h2_spikes": int(s.size),
                               "h2_per_sample": float(s.size / N_SAMPLES),
                               "peak_occupancy_flits": best["peak_occupancy_flits"],
                               "peak_rule": best["rule"],
                               "peak_sample": best["sample"],
                               "peak_step": best["step"],
                               "runs": runs}

    # per_syn: Study 1's healthy spike export
    sp = np.load(P.baseline_spikes(args.study1))
    keep = sp["layer"] == 1
    do_model("per_syn", sp["sample"][keep].astype(np.int64),
             sp["time_step"][keep].astype(np.int64),
             sp["neuron"][keep].astype(np.int64))

    # A / B2 / B3: forward the checkpoint, save spikes, then simulate
    spikes_dir = ROOT / "spikes"
    spikes_dir.mkdir(exist_ok=True)
    tag = "" if args.placement == "double100" else "_mix90"
    for name, cls, ckpt in specs:
        t0 = time.time()
        model = cls(config)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        for e in range(config.epochs):
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    m.update_sigma(e)
        if hasattr(model, "round_residuals"):
            model.round_residuals(True)
        model.eval()
        s, t, n = collect_spikes(model, test_loader)
        t_fwd = time.time() - t0
        sp_path = spikes_dir / f"spikes_{name}{tag}_T100.npz"
        np.savez_compressed(sp_path, sample=s.astype(np.int16),
                            time_step=t.astype(np.int16),
                            layer=np.ones(s.size, dtype=np.int8),
                            neuron=n.astype(np.int16))
        print(f"  saved spikes -> {sp_path} ({sp_path.stat().st_size/1e6:.1f} MB)",
              flush=True)
        do_model(name, s.astype(np.int64), t.astype(np.int64), n.astype(np.int64))
        out["models"][name]["spikes_file"] = str(sp_path)
        out["models"][name]["forward_seconds"] = t_fwd

    dst = pathlib.Path(args.out) if args.out else (
        ROOT / "results" / f"study2b_buffer_peak_{args.placement}.json")
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwritten ->", dst)


if __name__ == "__main__":
    main()
