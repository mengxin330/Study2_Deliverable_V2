"""Locations of the Study 2B inputs.

Everything needed to reproduce Study 2B is in this repository (``placements/``,
``study2b/weight/``) or in the Study 1 deliverable (the per-synapse checkpoint
``checkpoints/delay_T100/best.pth`` and its spike export
``checkpoints/spikes/spikes_delay_T100.npz``).  No Study 2 checkout is needed.

The per-synapse checkpoint is byte-identical to Study 2's ``per_syn_T100_good``
(sha256 77a8b78b...).
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                       # Study2_Deliverable_V2
STUDY1_DEFAULT = ROOT.parent / "Study1_Deliverable_v2"

PLACEMENTS = {
    "double100": ROOT / "placements" / "placement_k3_double100pct_cap16_retrained.npz",
    "mix90": ROOT / "placements" / "placement_k3_mix90pct_cap16_retrained.npz",
}

WEIGHTS = {
    "double100": {
        "A_corepair": (ROOT / "study2b" / "weight" / "corepair_T100"
                       / "exp" / "corepair_T100" / "best.pth"),
        "B_2bit": (ROOT / "study2b" / "weight" / "corepair_res_T100_ste"
                   / "corepair_res_T100_ste" / "best.pth"),
        "B_3bit": (ROOT / "study2b" / "weight" / "corepair_res3bit_T100"
                   / "corepair_res3bit_T100" / "best.pth"),
    },
    "mix90": {
        "A_corepair": (ROOT / "study2b" / "weight" / "mix90_results_modelA"
                       / "corepair_mix90_T100" / "best.pth"),
        "B_2bit": (ROOT / "study2b" / "weight" / "mix90_results_2bits"
                   / "corepair_res_mix90_T100" / "best.pth"),
        "B_3bit": (ROOT / "study2b" / "weight" / "mix90_results_3bits"
                   / "corepair_res3bit_mix90_T100" / "best.pth"),
    },
}

# weights written by train_s2b.py (for the reproduction section):
#   placement double100 -> corepair_T100, corepair_res_T100_ste, corepair_res3bit_T100
#   placement mix90     -> corepair_mix90_T100, corepair_res_mix90_T100,
#                          corepair_res3bit_mix90_T100


def baseline_ckpt(study1=None):
    """Study 1's T=100 delay checkpoint (= Study 2's per_syn_T100_good)."""
    s1 = pathlib.Path(study1) if study1 else STUDY1_DEFAULT
    return s1 / "checkpoints" / "delay_T100" / "best.pth"


def baseline_spikes(study1=None):
    """Study 1's healthy T=100 hidden-spike export."""
    s1 = pathlib.Path(study1) if study1 else STUDY1_DEFAULT
    return s1 / "checkpoints" / "spikes" / "spikes_delay_T100.npz"
