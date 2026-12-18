"""Evaluate a model B checkpoint with the 2-bit residuals integer.

The residual is a plain parameter clipped to [0, 3] and rounded in the forward
pass (STE during training), so the model already computes with the integer
values the hardware stores.  The final test follows experiments/train.py for SHD:
the sigma of the last annealing step is kept (sigma_zero_at_test = False).

Usage:
    python .../study2b/eval_rounded.py --assign <npz> \
        --ckpt .../corepair_res_T100/best.pth --delrec /content/DelRec
"""
import argparse
import importlib
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", required=True)
    ap.add_argument("--ckpt", required=True, help="best.pth of the residual run")
    ap.add_argument("--delrec", default="/content/DelRec")
    ap.add_argument("--split", default="test", choices=("test", "valid"))
    ap.add_argument("--residual-bits", type=int, default=2)
    args = ap.parse_args()

    root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(root), str(root / "src")]

    z = np.load(args.assign)
    assign = torch.tensor(z["assign"], dtype=torch.long)

    from study2b.corepair_model import make_model_class
    from delrec.delay_layers import axonal_recdel
    from delrec.datasets import load_dataset
    from delrec.utils import seed_everything

    config = importlib.import_module("configs.perf_SHD").Config()
    trainer = importlib.import_module("delrec.training.shd")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed=config.seed, is_cuda=torch.cuda.is_available())

    cls = make_model_class(assign, residual=True, residual_bits=args.residual_bits)
    model = cls(config).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    # SHD keeps the training-time sigma: replay the anneal and stop at epoch-1
    for e in range(config.epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)
    model.round_residuals(True)

    train_loader, valid_loader, test_loader = load_dataset(config)
    loader = test_loader if args.split == "test" else valid_loader
    acc, loss = trainer.test(loader, model, int(ck.get("epoch", 0)), device, config)

    # diagnostics: the stored 2-bit residual and the effective delay field
    layer = next(m for m in model.modules()
                 if hasattr(m, "residual_logits"))
    r = layer.residual().detach().cpu().round()
    counts = {int(v): int((r == v).sum()) for v in range(int(layer._res_max) + 1)}
    D = layer.recurrent_delays.detach().cpu()
    eff = D[assign[:, None], assign[None, :]] + r
    print(f"\nrounded residual histogram: {counts}")
    print(f"effective delay: min {float(eff.min()):.2f} max {float(eff.max()):.2f} "
          f"mean {float(eff.mean()):.3f}")

    out = pathlib.Path(args.ckpt).parent / "final_test_rounded.json"
    out.write_text(
        f'{{\n  "acc": {acc},\n  "loss": {loss},\n'
        f'  "best_val": {ck.get("acc")},\n  "best_epoch": {int(ck.get("epoch", 0))},\n'
        f'  "rounded": true,\n  "residual_counts": {counts}\n}}\n')
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
