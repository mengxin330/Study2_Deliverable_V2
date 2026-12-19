"""Study 2B communication with the per-core merged packet.

Rule (the 2B packet model): for each (sample, step) and each source core that
has at least one hidden2 spike, send ONE packet to each of the other 63 cores.

    groups   = #(sample, step, source core with >=1 hidden2 spike)
    packets  = groups * 63
    hops     = sum over groups of  sum_{dst != src} manhattan(src, dst)
    comm     = hops * E_HOP

The unmerged figure (one packet per spike) is reported too, for reference.
Study 2's baseline / hold numbers come from its own total_hop_account.json and
are not recomputed here.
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

E_HOP = 3.5   # pJ
SIDE = 8
NCORES = SIDE * SIDE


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


def manh_sum(used):
    """sum_{dst in used, dst != src} manhattan(src, dst) for every core."""
    out = np.zeros(NCORES, dtype=np.int64)
    for a in used:
        ra, ca = a // SIDE, a % SIDE
        for b in used:
            if a == b:
                continue
            out[a] += abs(ra - b // SIDE) + abs(ca - b % SIDE)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delrec", default=r"D:\DelRec")
    ap.add_argument("--placement", choices=["double100", "mix90"], default="mix90")
    ap.add_argument("--study1", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = str(ROOT / "results" / f"study2b_comm_{args.placement}.json")

    root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(root), str(root / "src")]
    os.chdir(root)
    _inprocess_dataloader()

    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything, reset_states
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
    assign_np = assign.numpy()
    used = np.unique(assign_np)
    msum = manh_sum(used)
    W = P.WEIGHTS[args.placement]

    B2 = make_model_class(assign, residual=True, residual_bits=2)
    B3 = make_model_class(assign, residual=True, residual_bits=3)

    specs = [
        ("per_syn", zoo.SNN_synaptic_recurrent_delays,
         P.baseline_ckpt(args.study1)),
        ("A_corepair", make_model_class(assign, residual=False),
         W["A_corepair"]),
        ("B_2bit", B2,
         W["B_2bit"]),
        ("B_3bit", B3,
         W["B_3bit"]),
    ]

    results = {}
    for name, cls, ckpt in specs:
        model = cls(config).to(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        for e in range(config.epochs):
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    m.update_sigma(e)
        if hasattr(model, "round_residuals"):
            model.round_residuals(True)
        mods = dict(model.named_modules())
        model.eval()

        groups = 0
        hops_merged = 0
        n_spk = 0
        hops_spike = 0
        with torch.no_grad():
            for inputs, targets, _ in test_loader:
                x = inputs.permute(1, 0, 2).float().to(device)
                reset_states(model=model)
                model(x)
                sp = mods["layers.8"].spikes.detach().cpu().numpy()
                if sp.ndim == 3 and sp.shape[1] == 1:
                    sp = sp[:, 0, :]
                # sp: (T, B, 256)
                Tn, Bn, Nn = sp.shape
                for bi in range(Bn):
                    sub = sp[:, bi, :] > 0.5
                    # spikes:
                    for ti in range(Tn):
                        idx = np.nonzero(sub[ti])[0]
                        if idx.size == 0:
                            continue
                        cores = assign_np[idx]
                        uniq = np.unique(cores)
                        groups += uniq.size
                        hops_merged += int(msum[uniq].sum())
                        n_spk += int(idx.size)
                        hops_spike += int(msum[cores].sum())

        packets = groups * (len(used) - 1)
        results[name] = dict(
            n_spikes=n_spk,
            groups=groups,
            packets_merged=packets,
            hops_merged=hops_merged,
            comm_merged_uJ=hops_merged * E_HOP / 1e6,
            packets_unmerged=n_spk * (len(used) - 1),
            hops_unmerged=hops_spike,
            comm_unmerged_uJ=hops_spike * E_HOP / 1e6,
        )
        print(f"\n{name}: spikes {n_spk:,}  groups {groups:,}  "
              f"packets {packets:,}  hops {hops_merged:,}")
        print(f"   comm merged {hops_merged * E_HOP / 1e6:.3f} uJ   "
              f"unmerged {hops_spike * E_HOP / 1e6:.3f} uJ")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
