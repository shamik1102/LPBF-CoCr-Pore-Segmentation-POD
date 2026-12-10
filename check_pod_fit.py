"""Read-only check (#175): does the 2-parameter logistic POD fit (cocr_pod.fit_pod, #55) agree with the binned hit rates?

The Mac session flagged (2026-12-01) that for the stronger baseline the fitted a90 lies far above the size where the
binned hit rate already exceeds 0.9. This script compares, for the sweep's own rows (realistic model, 2x/3x/4x;
U-Net ens_avg, ens and the threshold baseline):
  * the fitted a90 / a90/95 (all pores, as in the sweep's POD reports);
  * binned hit rates by sqrt(area);
  * an empirical a90: the smallest bin edge from which every larger bin has a hit rate >= 0.90;
  * the same logistic fitted only on pores >= 5 voxels (the recall definition, #10).
Nothing existing is changed. Output: outputs_v4/pod_fit_check/{bins.csv, summary.csv, report.txt}.
"""
import os
import numpy as np
import pandas as pd
from poreseg.cocr_pod import fit_pod

OUT = "outputs_v4/pod_fit_check"
EDGES = [0, 5, 10, 15, 20, 30, 40, 50, 75, 100, 1e9]


def load(f, method):
    if method == "baseline":
        return pd.read_csv(f"outputs_v4/sweep/real/ens/folds/pores_baseline_f{f}.csv.gz")
    import glob
    d = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f"outputs_v4/sweep/real/ens/folds/pores_f{f}_k*.csv.gz"))])
    return d[d.method == method]


def empirical_a90(b):
    ok = b["rate"].values >= 0.9
    for i in range(len(ok)):
        if ok[i:].all() and b["n"].values[i] > 0:
            return b["lo"].values[i]
    return np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    bins, summ = [], []
    for f in [2, 3, 4]:
        for m in ["ens_avg", "ens", "baseline"]:
            d = load(f, m)
            d = d[d.sqrt_area_um > 0]
            cut = pd.cut(d.sqrt_area_um, EDGES, right=False)
            b = d.groupby(cut, observed=False).hit.agg(["size", "mean"]).reset_index()
            b.columns = ["bin", "n", "rate"]
            b["lo"] = [iv.left for iv in b.bin]
            b["factor"], b["method"] = f, m
            bins.append(b)
            fa = fit_pod(d.sqrt_area_um, d.hit)
            g5 = d[d.voxels >= 5]
            f5 = fit_pod(g5.sqrt_area_um, g5.hit)
            # fitted POD at a few sizes, to compare with the bins
            def pod_at(fit, a):
                return 1 / (1 + np.exp(-(fit["b0"] + fit["b1"] * np.log(a))))
            summ.append(dict(factor=f, method=m, n_pores=len(d),
                             a90_fit_all=fa["a90"], a90_95_fit_all=fa["a90_95"], b1_all=fa["b1"],
                             fitPOD_at_30=pod_at(fa, 30), fitPOD_at_50=pod_at(fa, 50),
                             a90_empirical_bin=empirical_a90(b),
                             a90_fit_ge5=f5["a90"], a90_95_fit_ge5=f5["a90_95"],
                             hit_rate_lt5um=float(d[d.sqrt_area_um < 5].hit.mean())))
    B = pd.concat(bins)
    S = pd.DataFrame(summ)
    B.to_csv(f"{OUT}/bins.csv", index=False)
    S.to_csv(f"{OUT}/summary.csv", index=False)
    with open(f"{OUT}/report.txt", "w", encoding="utf-8") as fh:
        fh.write(__doc__ + "\n")
        fh.write(S.round(3).to_string(index=False) + "\n\nBinned hit rates (rate, n):\n")
        P = B.assign(cell=B.apply(lambda r: f"{r.rate:.2f} ({int(r.n)})", axis=1))
        fh.write(P.pivot_table(index=["factor", "method"], columns="lo", values="cell", aggfunc="first").to_string() + "\n")
    print(open(f"{OUT}/report.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
