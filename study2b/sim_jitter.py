"""Study 2B timing: run the Study 2 step-level simulator with no hold packet.

Study 2B has no router hold: the delay comes from the 64x64 core-pair table
D[core(i), core(j)], so every packet is an *immediate* packet (hold = 0) and the
only structure is one packet per (spike, target core) -- or, with the 16-bit
source map, one packet per (spike step, source core, target core).

Both streams are handed to the unmodified Study 2 step-level simulator
(``sim_hold_steps_v3.simulate``): its occupancy array never rises above zero
because no packet holds a slot, so the question the run answers is whether the
step-level queueing model of Study 2 has anything left to say for 2B.

Usage:
    python study2b/sim_jitter.py [n_samples] [placement]

The solver (the unmodified step-level simulator of Study 2) and the spike export
are shipped in this repository / Study 1, so no Study 2 checkout is needed.
"""
import collections
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT.parent), str(HERE)]
from study2b import placements as P

from net.topology import Mesh
import sim_hold_steps_v3 as sim

SIDE = 8


def build_groups(assign, topo, merge_map=False):
    """One entry per (source neuron, target core) -- or per (source core, target core)."""
    used = sorted(set(int(c) for c in assign))
    groups = []
    if merge_map:
        for sc in used:
            for dc in used:
                path = topo.path_rd(sc, dc)
                if path is None or len(path) < 2:
                    continue
                groups.append((sc, tuple(path), len(path) - 1, 0, 0))
    else:
        for i in range(len(assign)):
            sc = int(assign[i])
            for dc in used:
                path = topo.path_rd(sc, dc)
                if path is None or len(path) < 2:
                    continue
                groups.append((i, tuple(path), len(path) - 1, 0, 0))
    return groups


def main():
    n_lim = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    placement = sys.argv[2] if len(sys.argv) > 2 else "double100"
    assign = np.load(P.PLACEMENTS[placement])["assign"]
    topo = Mesh(SIDE)

    sp = np.load(P.baseline_spikes())
    keep = sp["layer"] == 1
    neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
    n_samp = int(samp.max()) + 1
    idx = range(min(n_lim, n_samp))

    report = {}
    for merge in (False, True):
        groups = build_groups(assign, topo, merge_map=merge)
        delta_all = []
        tot_inst = waits = never = 0
        peak = np.zeros(SIDE * SIDE, dtype=np.int32)
        n_pkt = 0
        for si in idx:
            m = samp == si
            by_key = collections.defaultdict(list)
            if merge:
                src = assign[neu[m]]
                for c, t in zip(src.tolist(), tt[m].tolist()):
                    by_key[c].append(t)
                # same core, same step: one packet carries the 16-bit map
                by_key = {c: sorted(set(v)) for c, v in by_key.items()}
            else:
                for n, t in zip(neu[m].tolist(), tt[m].tolist()):
                    by_key[n].append(t)
            res = sim.simulate(by_key, groups, slack=1)
            if res is None:
                continue
            arr, des = res["arrival"], res["designed"]
            ok = arr >= 0
            delta_all.append((arr - des)[ok])
            never += int(res["never_delivered"])
            waits += int(res["imm_waits"])
            tot_inst += int(res["n_instances"])
            peak = np.maximum(peak, res["peak_occ"])
            n_pkt += int((~res["is_hold"]).sum()) if hasattr(res, "is_hold") else res["n_imm_instances"]

        delta = np.concatenate(delta_all) if delta_all else np.zeros(0)
        report["map_merged" if merge else "one_pkt_per_spike"] = {
            "n_groups": len(groups),
            "n_instances": tot_inst,
            "imm_waits": waits,
            "never_delivered": never,
            "per_router_peak_max": int(peak.max()),
            "delta_zero_fraction": float((delta == 0).mean()) if delta.size else None,
            "delta_max": float(delta.max()) if delta.size else None,
            "delta_p99": float(np.percentile(delta, 99)) if delta.size else None,
        }
        print(f"\n{'map merged' if merge else 'one packet per spike'}: "
              f"groups {len(groups):,}  inst {tot_inst:,}  waits {waits}  "
              f"delta==0 {float((delta == 0).mean()):.4f}")

    out = ROOT / "results" / "sim_corepair_jitter.json"
    out.write_text(json.dumps(report, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
