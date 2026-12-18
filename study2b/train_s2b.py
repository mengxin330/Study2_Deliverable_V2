"""Train a Study 2B core-pair model.

The placement is fixed (the best one from Study 2) and the delay of a connection
becomes D[core(i), core(j)] for a 64x64 table.  With ``--residual`` a 2-bit
residual r_ij in 0..3 is added per connection (d_ij = D[core(i), core(j)] + r_ij).
Everything else — the layer stack, the optimiser, the sigma annealing, the
checkpoint selection — is DelRec's own, so this script registers one extra model
class and then runs experiments/train.py.

Usage (from /content/DelRec):
    python .../study2b/train_s2b.py --assign <npz> --seeds 1111 --epochs 10
    python .../study2b/train_s2b.py --assign <npz> --residual --out .../corepair_res_T100
"""
import argparse
import pathlib
import runpy
import sys

import numpy as np
import torch

# study2b/ must be importable as a package for the relative import in corepair_model
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]


def load_assign(npz_path):
    z = np.load(npz_path)
    if "assign" not in z.files:
        raise KeyError(f"{npz_path} has no 'assign'; keys: {z.files}")
    return torch.tensor(z["assign"], dtype=torch.long)


def _patch_optimizer_for_residual():
    """Add the 2-bit residual logits to DelRec's delay parameter group.

    ``delrec.training.shd.init_optim_sche`` collects only ``m.recurrent_delays`` for
    the delay group (lr_positions).  The residual of model B is a second delay
    parameter of the same layer, so it has to join the same group; the scheduler
    already points at that group and is unaffected by the extra entries.
    """
    from delrec.training import shd as shd_trainer

    orig = shd_trainer.init_optim_sche

    def patched(model, config):
        optimizers, schedulers = orig(model, config)
        extra = [m.residual_logits for m in model.modules()
                 if hasattr(m, "residual_logits")]
        if extra:
            optimizers[1].param_groups[0]["params"].extend(extra)
        return optimizers, schedulers

    shd_trainer.init_optim_sche = patched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", required=True,
                    help="placement npz holding the 256 neuron-to-core numbers")
    ap.add_argument("--residual", action="store_true",
                    help="model B: add a per-connection residual")
    ap.add_argument("--residual-bits", type=int, default=2,
                    help="width of the residual (default 2 -> values 0..3)")
    ap.add_argument("--seeds", default="1111")
    ap.add_argument("--epochs", default="10")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dataset", default="shd")
    ap.add_argument("--kernel", default="v2")
    ap.add_argument("--synaptic-kernel", default="v2")
    ap.add_argument("--delrec", default="/content/DelRec")
    ap.add_argument("--dry", action="store_true",
                    help="register and build the model, do not start training")
    args = ap.parse_args()

    delrec_root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(delrec_root), str(delrec_root / "src")]

    assign = load_assign(args.assign)
    print(f"assign: {assign.numel()} neurons, {assign.max().item() + 1} cores")

    from delrec import networks_shd
    from study2b.corepair_model import make_model_class

    cls = make_model_class(assign, residual=args.residual,
                           residual_bits=args.residual_bits)
    model_name = cls.__name__
    setattr(networks_shd, model_name, cls)
    print(f"model class: {model_name}")

    if args.dry:
        import importlib
        cfg = importlib.import_module("configs.perf_SHD").Config()
        m = cls(cfg).cuda()
        from study2b.corepair_layer import CorePairRecdel
        layer = next(x for x in m.modules() if isinstance(x, CorePairRecdel))
        print(f"registered; {layer.recurrent_delays.numel()} delay table parameters "
              f"(was 65536)")
        if args.residual:
            r = layer.residual_logits
            print(f"residual logits {tuple(r.shape)}, r in [0,{int(layer._res_max)}], "
                  f"initial max r {float(layer.residual().max()):.4g}")
        x = torch.randn(cfg.time_step, 2, cfg.input_size).cuda()
        y = m(x)
        print("forward ok", tuple(y.shape))
        y.sum().backward()
        g = layer.recurrent_delays.grad
        print("D grad norm", float(g.norm()) if g is not None else None)
        if args.residual:
            gr = layer.residual_logits.grad
            print("residual grad norm", float(gr.norm()) if gr is not None else None)
        return

    if args.residual:
        _patch_optimizer_for_residual()

    if args.out is None:
        if args.residual:
            tag = ("corepair_res_T100" if args.residual_bits == 2
                   else f"corepair_res{args.residual_bits}bit_T100")
            args.out = f"/content/work/exp/{tag}"
        else:
            args.out = "/content/work/exp/corepair_T100"

    sys.argv = [
        "train.py", "--dataset", args.dataset, "--model", model_name,
        "--seeds", args.seeds, "--epochs", args.epochs,
        "--kernel", args.kernel, "--synaptic-kernel", args.synaptic_kernel,
        "--out", args.out,
    ]
    train_py = delrec_root / "experiments" / "train.py"
    runpy.run_path(str(train_py), run_name="__main__")


if __name__ == "__main__":
    main()
