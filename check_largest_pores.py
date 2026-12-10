"""Read-only check (#172): did each method touch the LARGEST enclosed pores of each test part at 2x, 3x, 4x?

Source: the sweep's per-pore hit tables (the same ones POD uses), outputs_v4/<run>/<model>/ens/folds/pores_f<f>_k<k>.csv.gz
and pores_baseline_f<f>.csv.gz. "hit" = the method's prediction touches the true pore (any overlap); it does NOT say the
size was measured right (Aim 2 checks size). Enclosed pores in the scored core only (truncated pores are not in the tables).

Output: outputs_v4/largest_pores/{per_part.csv, summary.csv, report.txt}. Nothing existing is changed.
"""
import glob, os
import numpy as np
import pandas as pd

OUT = "outputs_v4/largest_pores"
RUNS = [("sweep", "real", "realistic, 5 seeds (sweep)"), ("sweep", "box", "box, 5 seeds (sweep)"),
        ("sweep_nn", "real_nnorm", "realistic, option A, 3 seeds")]
FACTORS = [2, 3, 4]
TOPS = [1, 5, 10]
SIZE_BINS = [50, 75, 100]


def load(run, model, f):
    fs = sorted(glob.glob(f"outputs_v4/{run}/{model}/ens/folds/pores_f{f}_k*.csv.gz"))
    if not fs:
        return None
    return pd.concat([pd.read_csv(x) for x in fs], ignore_index=True)


def rows_for(d, label, f):
    out = []
    for (s, m), g in d.groupby(["test_sample", "method"]):
        g = g.sort_values("sqrt_area_um", ascending=False)
        r = {"run": label, "factor": f, "test_sample": int(s), "method": m,
             "largest_um": round(float(g.sqrt_area_um.iloc[0]), 1), "largest_hit": int(g.hit.iloc[0])}
        for t in TOPS:
            r[f"top{t}_hit"] = int(g.hit.iloc[:t].sum())
        for b in SIZE_BINS:
            gg = g[g.sqrt_area_um >= b]
            r[f"n_ge{b}"] = len(gg)
            r[f"hit_ge{b}"] = int(gg.hit.sum())
        missed = g[(g.hit == 0)].head(1)
        r["largest_missed_um"] = round(float(missed.sqrt_area_um.iloc[0]), 1) if len(missed) else np.nan
        out.append(r)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for run, model, label in RUNS:
        for f in FACTORS:
            d = load(run, model, f)
            if d is not None:
                d = d[d.method.isin(["ens_avg", "ens"] + [f"single{i}" for i in range(5)])]
                rows += rows_for(d, label, f)
            if run == "sweep":
                pb = f"outputs_v4/{run}/{model}/ens/folds/pores_baseline_f{f}.csv.gz"
                if os.path.exists(pb):
                    b = pd.read_csv(pb)
                    b["method"] = "baseline"
                    rows += rows_for(b, label.replace("5 seeds (sweep)", "threshold baseline"), f)
    P = pd.DataFrame(rows)
    P.to_csv(f"{OUT}/per_part.csv", index=False)

    S = []
    for (run, f, m), g in P.groupby(["run", "factor", "method"]):
        r = {"run": run, "factor": f, "method": m, "parts": len(g),
             "largest_found": f"{g.largest_hit.sum()}/{len(g)}"}
        for t in TOPS:
            r[f"top{t}_found"] = f"{g[f'top{t}_hit'].sum()}/{t * len(g)}"
        for b in SIZE_BINS:
            r[f"ge{b}um_found"] = f"{g[f'hit_ge{b}'].sum()}/{g[f'n_ge{b}'].sum()}"
        r["largest_missed_um_max"] = g.largest_missed_um.max()
        S.append(r)
    S = pd.DataFrame(S)
    S.to_csv(f"{OUT}/summary.csv", index=False)

    keep = ["ens_avg", "ens", "baseline"]
    with open(f"{OUT}/report.txt", "w", encoding="utf-8") as fh:
        fh.write(__doc__ + "\n")
        fh.write("Summary over the 5 test parts (ens_avg, ens = pre-registered variant, baseline):\n")
        fh.write(S[S.method.isin(keep)].to_string(index=False) + "\n\n")
        fh.write("Single seeds (worst case: is the largest pore ever missed by one seed?):\n")
        fh.write(S[S.method.str.startswith("single")].to_string(index=False) + "\n\n")
        fh.write("Per part (ens_avg, ens, baseline):\n")
        fh.write(P[P.method.isin(keep)].to_string(index=False) + "\n")
    print(open(f"{OUT}/report.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
