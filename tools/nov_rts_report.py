#!/usr/bin/env python3
"""M1: the RTS/CV smoothing baseline against soft, softfb and softglobal lam=16.

`tools/nov_assoc_report.py` with one extra reference run in the baseline set;
same pairing (by ids+offset), same 10^4 percentile bootstrap at seed 0, same
medians / sign counts / paired angle. Re-aggregation only, nothing is re-run.

    python3 tools/nov_rts_report.py runs/b4_val_nov_softrts.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nov_assoc_report as R                                   # noqa: E402

R.BASE = dict(R.BASE)
R.BASE["softglobal16"] = "runs/b4_val_nov_softglobal_lam16.json"

if __name__ == "__main__":
    R.main(sys.argv[1:] or ["runs/b4_val_nov_softrts.json"])
