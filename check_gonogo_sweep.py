"""Read-only check (#179): apply the Aim 1 go/no-go rule (#10) to the v4 sweep at every factor (2, 3, 4, 6, 8x).

Rule #10: GO if U-Net recall (enclosed >= 5 voxels, pooled) >= baseline + 0.10, precision and Dice no more than 0.05
below the baseline, and per-part recall no worse than the baseline's on >= 4 of 5 test parts.
U-Net: sweep rows (ens_avg and the pre-registered ens), outputs_v4/sweep/<model>/ens/folds/rows_f<f>_k<k>.csv.
Baseline: the sweep's per-fold choice of tuned vs Otsu (higher objective on the 4 non-test parts, #16),
cocr_work/results/sweep/<model>/baseline/results_f<f>.csv. Dice = mean over the 5 test parts for both.
Output: outputs_v4/gonogo_sweep/{gonogo.csv, report.txt}. Nothing existing is changed.
"""
import glob, os
import pandas as pd

RES = "../cocr_work/results/sweep"
OUT = "outputs_v4/gonogo_sweep"


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for model in ["real", "box"]:
        for f in [2, 3, 4, 6, 8]:
            b = pd.read_csv(f"{RES}/{model}/baseline/results_f{f}.csv")
            b = b[b.method.isin(["tuned", "otsu"])]
            b = b.loc[b.groupby("test_sample").obj_nontest.idxmax()].set_index("test_sample")
            B = dict(recall=b.enclosed_ge5_detected.sum() / b.enclosed_ge5_n.sum(),
                     precision=b.pred_matched.sum() / b.pred_pores.sum(), dice=b.dice.mean())
            d = pd.concat([pd.read_csv(x) for x in glob.glob(f"outputs_v4/sweep/{model}/ens/folds/rows_f{f}_k*.csv")])
            for m in ["ens_avg", "ens"]:
                g = d[d.method == m].set_index("test_sample")
                U = dict(recall=g.enclosed_ge5_detected.sum() / g.enclosed_ge5_n.sum(),
                         precision=g.pred_matched.sum() / g.pred_pores.sum(), dice=g.dice.mean())
                parts = int((g.enclosed_ge5_recall >= b.enclosed_ge5_recall.reindex(g.index)).sum())
                c = dict(recall=U["recall"] - B["recall"] >= 0.10, precision=U["precision"] >= B["precision"] - 0.05,
                         dice=U["dice"] >= B["dice"] - 0.05, parts=parts >= 4)
                fails = [k for k, v in c.items() if not v]
                rows.append(dict(model=model, factor=f, variant=m,
                                 unet=f"{U['recall']:.2f} / {U['precision']:.2f} / {U['dice']:.2f}",
                                 baseline=f"{B['recall']:.2f} / {B['precision']:.2f} / {B['dice']:.2f}",
                                 parts_recall_ok=f"{parts}/5", verdict="GO" if not fails else "NO-GO",
                                 fails_on=", ".join(fails)))
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/gonogo.csv", index=False)
    txt = __doc__ + "\nrecall / precision / Dice\n" + R.to_string(index=False) + "\n"
    open(f"{OUT}/report.txt", "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
