"""Evaluate per_syn_T100_good, model A and model B on the local CPU.

All models on the same device, same config (configs/perf_SHD), same test set and
the same sigma protocol as experiments/train.py: SHD has sigma_zero_at_test =
False, so sigma stays at the value after the last update_sigma call,
sigma_init * sigma_decay ** (100/epochs * (epochs-1)) ~ 0.1006.

The per-synapse baseline is Study 1's checkpoints/delay_T100/best.pth (byte-
identical to Study 2's per_syn_T100_good); the placement and the trained weights
are in this repository (placements/, study2b/weight/).

Usage (from anywhere):
    python study2b/eval_cpu.py --delrec D:/DelRec --placement mix90
    python study2b/eval_cpu.py --delrec D:/DelRec --placement double100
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
sys.path[:0] = [str(ROOT), str(ROOT.parent), str(HERE)]
from study2b import placements as P          # noqa: E402


def _inprocess_dataloader():
    """num_workers=0 so the loader works under the Windows sandbox."""
    import torch.utils.data as tud
    orig = tud.DataLoader

    class DL(orig):
        def __init__(self, *a, **kw):
            kw["num_workers"] = 0
            kw.pop("persistent_workers", None)
            kw.pop("prefetch_factor", None)
            super().__init__(*a, **kw)

    tud.DataLoader = DL


def _sigma_replay(model, n_epochs):
    """Replay the training-time sigma annealing and end where train.py ends."""
    from delrec.delay_layers import axonal_recdel
    for e in range(n_epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delrec", default=r"D:\DelRec")
    ap.add_argument("--placement", choices=["double100", "mix90"], default="mix90")
    ap.add_argument("--study1", default=None,
                    help="Study1_Deliverable_v2 directory (default: sibling directory)")
    ap.add_argument("--out", default=None,
                    help="output json (default: results/eval_cpu_<placement>.json)")
    args = ap.parse_args()

    root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(root), str(root / "src")]
    os.chdir(root)                      # datasets_path is relative to DelRec

    _inprocess_dataloader()
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything
    import delrec.networks_shd as zoo
    from study2b.corepair_model import make_model_class

    config = importlib.import_module("configs.perf_SHD").Config()
    config.seed = 1111
    config.num_workers = 0
    trainer = importlib.import_module("delrec.training.shd")
    device = torch.device("cpu")
    seed_everything(seed=config.seed, is_cuda=False)
    _, _, test_loader = load_dataset(config)

    assign = torch.tensor(np.load(P.PLACEMENTS[args.placement])["assign"],
                          dtype=torch.long)
    W = P.WEIGHTS[args.placement]

    specs = [
        ("per_syn", zoo.SNN_synaptic_recurrent_delays,
         P.baseline_ckpt(args.study1), None),
        ("A", make_model_class(assign, residual=False), W["A_corepair"], None),
        ("B_2bit", make_model_class(assign, residual=True, residual_bits=2),
         W["B_2bit"], True),
        ("B_3bit", make_model_class(assign, residual=True, residual_bits=3),
         W["B_3bit"], True),
    ]

    results = {}
    for name, cls, ckpt_path, rounded in specs:
        model = cls(config).to(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        _sigma_replay(model, config.epochs)
        sig = None
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                sig = float(m.sigma)
        if rounded:
            model.round_residuals(True)
        model.eval()
        acc, loss = trainer.test(test_loader, model, int(ck.get("epoch", 0)),
                                 device, config)
        results[name] = {"acc": float(acc), "loss": float(loss), "sigma": sig,
                         "epoch": int(ck.get("epoch", 0)), "ckpt": str(ckpt_path)}
        print(f"\n{name:<10} acc {float(acc):.4f}  loss {float(loss):.6f}  "
              f"sigma {sig:.6f}  epoch {ck.get('epoch')}")

    base = results["per_syn"]["acc"]
    for k, v in results.items():
        v["delta_pt"] = v["acc"] - base

    out = pathlib.Path(args.out) if args.out else (
        ROOT / "results" / f"eval_cpu_{args.placement}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
