"""Evaluate a model B checkpoint with the 2-bit residuals rounded to integers.

Training keeps the residual continuous (r = 3*sigmoid(theta)), the way DelRec keeps
its delays continuous while sigma anneals.  The hardware stores 2-bit integers, so
the accuracy that gets reported is measured with r rounded to {0,1,2,3}, sigma = 0
— the same conditions as the final test of experiments/train.py.

Usage (from /content/DelRec):
    python .../study2b/eval_rounded.py --assign <npz> \
        --ckpt .../corepair_res_T100/best.pth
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

    cls = make_model_class(assign, residual=True)
    model = cls(config).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    # final-test conditions of experiments/train.py: sigma 0, P_spread off
    for m in model.modules():
        if isinstance(m, axonal_recdel):
            m.sigma = 0.0
            m.use_sig_p = False
    model.round_residuals(True)

    train_loader, valid_loader, test_loader = load_dataset(config)
    loader = test_loader if args.split == "test" else valid_loader
    acc, loss = trainer.test(loader, model, int(ck.get("epoch", 0)), device, config)

    # diagnostics: the stored 2-bit residual and the effective delay field
    layer = next(m for m in model.modules()
                 if hasattr(m, "residual_logits"))
    r = (3.0 * torch.sigmoid(layer.residual_logits.detach())).round().cpu()
    counts = {int(v): int((r == v).sum()) for v in range(4)}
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
