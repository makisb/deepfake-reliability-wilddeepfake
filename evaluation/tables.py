"""Generate the manuscript's 15 tables from computed evaluation CSV files."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

MODELS = {
    "efficientnet_b0_full": "EfficientNet-B0 (FT)",
    "vit_b16_full": "ViT-B/16 (FT)",
    "vit_b16_ln": "ViT-B/16 (LN)",
    "clip_b16_ln": "CLIP ViT-B/16 (LN)",
    "dinov3_b16_ln": "DINOv3 ViT-B/16 (LN)",
    "simple_fusion": "Simple Fusion",
    "weighted_fusion": "Weighted Fusion",
}
PAIR_NAMES = dict(zip(["efficientnet_b0_full","vit_b16_ln","clip_b16_ln","vit_b16_full",
                       "dinov3_b16_ln","simple_fusion","weighted_fusion"],
                      ["EffNet","ViT (LN)","CLIP","ViT (FT)","DINOv3","SF","WF"]))

# The layouts contain only captions, headings and LaTeX formatting.
LAYOUTS = {'dataset_partition': ['\\begin{table}[!ht]\n'
                       '\\caption{Distribution of Facial Sequences, Archives, and Sampled Frames '
                       'Across the Experimental Partitions}\n'
                       '\\label{tab:dataset_partition}\n'
                       '\\centering\n'
                       '\\small\n'
                       '\\begin{tabular}{lrrrrrr}\n'
                       '\\toprule\n'
                       '\\textbf{Partition} & \\multicolumn{3}{c}{\\textbf{Sequences}} & '
                       '\\multicolumn{2}{c}{\\textbf{Archives}} & \\textbf{Frames} \\\\\n'
                       '\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n'
                       '& \\textbf{Auth.} & \\textbf{Manip.} & \\textbf{Total} & \\textbf{Auth.} & '
                       '\\textbf{Manip.} & \\\\\n'
                       '\\midrule',
                       '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'model_configurations': ['\\begin{table}[!ht]\n'
                          '\\caption{Parameter Counts and Learning Rates of the Investigated '
                          'Detector Configurations}\n'
                          '\\label{tab:model_configurations}\n'
                          '\\centering\n'
                          '\\small\n'
                          '\\setlength{\\tabcolsep}{4pt}\n'
                          '\\begin{tabular}{lrrrr}\n'
                          '\\toprule\n'
                          '\\textbf{Configuration} & \\textbf{Total Params.} & \\textbf{Trainable '
                          'Params.} & \\textbf{Trainable (\\%)} & \\textbf{Learning Rate} \\\\\n'
                          '\\midrule',
                          '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'classification_performance': ['\\begin{table}[!ht]\n'
                                '\\caption{Comparative Classification Performance of the '
                                'Investigated Detector Configurations}\n'
                                '\\label{tab:classification_performance}\n'
                                '\\centering\n'
                                '\\small\n'
                                '\\setlength{\\tabcolsep}{4pt}\n'
                                '\\begin{tabular}{lcccc}\n'
                                '\\toprule\n'
                                '\\textbf{Configuration} & \\textbf{AUROC} & \\textbf{AP} & '
                                '\\textbf{BA} & \\textbf{Macro-F1} \\\\\n'
                                '\\midrule',
                                '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'class_specific_performance': ['\\begin{table}[!ht]\n'
                                '\\caption{Threshold-Dependent and Class-Specific Classification '
                                'Performance}\n'
                                '\\label{tab:class_specific_performance}\n'
                                '\\centering\n'
                                '\\small\n'
                                '\\setlength{\\tabcolsep}{4pt}\n'
                                '\\begin{tabular}{lcccc}\n'
                                '\\toprule\n'
                                '\\textbf{Configuration} & \\textbf{Accuracy} & \\textbf{MCC} & '
                                '\\textbf{Sensitivity} & \\textbf{Specificity} \\\\\n'
                                '\\midrule',
                                '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'bootstrap_intervals': ['\\begin{table}[!ht]\n'
                         '\\caption{AUROC Confidence Intervals Under Sequence-Level and '
                         'Archive-Level Resampling}\n'
                         '\\label{tab:bootstrap_intervals}\n'
                         '\\centering\n'
                         '\\small\n'
                         '\\begin{tabular}{lccc}\n'
                         '\\toprule\n'
                         '\\textbf{Configuration} & \\textbf{Sequence-Level CI} & '
                         '\\textbf{Archive-Level CI} & \\textbf{Width Ratio} \\\\\n'
                         '\\midrule',
                         '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'pairwise_comparison': ['\\begin{table}[!ht]\n'
                         '\\caption{Pairwise AUROC Differences With Bonferroni-Adjusted Bootstrap '
                         'Confidence Intervals}\n'
                         '\\label{tab:pairwise_comparison}\n'
                         '\\centering\n'
                         '\\small\n'
                         '\\begin{tabular}{lccc}\n'
                         '\\toprule\n'
                         '\\textbf{Comparison} & $\\boldsymbol{\\Delta}$ \\textbf{AUROC} & '
                         '\\textbf{Sequence-Level CI} & \\textbf{Archive-Level CI} \\\\\n'
                         '\\midrule',
                         '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'archive_weighted_performance': ['\\begin{table}[!ht]\n'
                                  '\\caption{Comparison of Sequence-Weighted and Archive-Weighted '
                                  'AUROC}\n'
                                  '\\label{tab:archive_weighted_performance}\n'
                                  '\\centering\n'
                                  '\\small\n'
                                  '\\begin{tabular}{lccc}\n'
                                  '\\toprule\n'
                                  '\\textbf{Configuration} & \\textbf{Sequence-Weighted} & '
                                  '\\textbf{Archive-Weighted} & $\\boldsymbol{\\Delta}$ '
                                  '\\textbf{AUROC} \\\\\n'
                                  '\\midrule',
                                  '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'probability_calibration': ['\\begin{table}[!ht]\n'
                             '\\caption{Probability Quality Before and After Temperature Scaling}\n'
                             '\\label{tab:probability_calibration}\n'
                             '\\centering\n'
                             '\\small\n'
                             '\\setlength{\\tabcolsep}{4pt}\n'
                             '\\begin{tabular}{lcccc}\n'
                             '\\toprule\n'
                             '& \\multicolumn{2}{c}{\\textbf{NLL}} & '
                             '\\multicolumn{2}{c}{\\textbf{BS}} \\\\\n'
                             '\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n'
                             '\\textbf{Configuration} & \\textbf{Raw} & \\textbf{Calibrated} & '
                             '\\textbf{Raw} & \\textbf{Calibrated} \\\\\n'
                             '\\midrule',
                             '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'ece_comparison': ['\\begin{table}[!ht]\n'
                    '\\caption{Expected Calibration Error and Estimated Temperature Parameters}\n'
                    '\\label{tab:ece_comparison}\n'
                    '\\centering\n'
                    '\\small\n'
                    '\\begin{tabular}{lcccc}\n'
                    '\\toprule\n'
                    '\\textbf{Configuration} & \\textbf{Raw ECE} & \\textbf{Calibrated ECE} & '
                    '\\textbf{Reduction} & $\\boldsymbol{T}$ \\\\\n'
                    '\\midrule',
                    '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'alternative_calibration': ['\\begin{table}[!ht]\n'
                             '\\caption{Comparison of Alternative Probability Calibration '
                             'Methods}\n'
                             '\\label{tab:alternative_calibration}\n'
                             '\\centering\n'
                             '\\small\n'
                             '\\setlength{\\tabcolsep}{3pt}\n'
                             '\\begin{tabular}{lcccc}\n'
                             '\\toprule\n'
                             '\\textbf{Configuration} & \\textbf{Method} & \\textbf{NLL} & '
                             '\\textbf{BS} & \\textbf{ECE} \\\\\n'
                             '\\midrule',
                             '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'selective_classification': ['\\begin{table}[!ht]\n'
                              '\\caption{Selective Risk at Different Acceptance Levels and Area '
                              'Under the Risk--Coverage Curve}\n'
                              '\\label{tab:selective_classification}\n'
                              '\\centering\n'
                              '\\small\n'
                              '\\setlength{\\tabcolsep}{4pt}\n'
                              '\\begin{tabular}{lcccc}\n'
                              '\\toprule\n'
                              '& \\multicolumn{3}{c}{\\textbf{Selective Risk}} & \\\\\n'
                              '\\cmidrule(lr){2-4}\n'
                              '\\textbf{Configuration} & \\textbf{25\\%} & \\textbf{50\\%} & '
                              '\\textbf{75\\%} & \\textbf{AURC} \\\\\n'
                              '\\midrule',
                              '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'validation_selective': ['\\begin{table}[!ht]\n'
                          '\\caption{Test Coverage and Selective Risk Using Validation-Derived '
                          'Thresholds}\n'
                          '\\label{tab:validation_selective}\n'
                          '\\centering\n'
                          '\\small\n'
                          '\\setlength{\\tabcolsep}{4pt}\n'
                          '\\begin{tabular}{lcccc}\n'
                          '\\toprule\n'
                          '& \\multicolumn{2}{c}{\\textbf{50\\% Target}} & '
                          '\\multicolumn{2}{c}{\\textbf{75\\% Target}} \\\\\n'
                          '\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n'
                          '\\textbf{Configuration} & \\textbf{Coverage} & \\textbf{Risk} & '
                          '\\textbf{Coverage} & \\textbf{Risk} \\\\\n'
                          '\\midrule',
                          '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'conformal_coverage': ['\\begin{table}[!ht]\n'
                        '\\caption{Empirical Sequence-Level and Archive-Level Coverage at 90\\% '
                        'Nominal Coverage}\n'
                        '\\label{tab:conformal_coverage}\n'
                        '\\centering\n'
                        '\\small\n'
                        '\\setlength{\\tabcolsep}{4pt}\n'
                        '\\begin{tabular}{lcccc}\n'
                        '\\toprule\n'
                        '& \\multicolumn{2}{c}{\\textbf{Sequence-Ranked Calibration}} & '
                        '\\multicolumn{2}{c}{\\textbf{Archive-Max Calibration}} \\\\\n'
                        '\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n'
                        '\\textbf{Configuration} & \\textbf{Sequence} & \\textbf{Archive} & '
                        '\\textbf{Sequence} & \\textbf{Archive} \\\\\n'
                        '\\midrule',
                        '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'conformal_singleton': ['\\begin{table}[!ht]\n'
                         '\\caption{Correct and Incorrect Singleton Predictions at 90\\% Nominal '
                         'Coverage}\n'
                         '\\label{tab:conformal_singleton}\n'
                         '\\centering\n'
                         '\\small\n'
                         '\\setlength{\\tabcolsep}{4pt}\n'
                         '\\begin{tabular}{lcccc}\n'
                         '\\toprule\n'
                         '& \\multicolumn{2}{c}{\\textbf{Sequence-Ranked Calibration}} & '
                         '\\multicolumn{2}{c}{\\textbf{Archive-Max Calibration}} \\\\\n'
                         '\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n'
                         '\\textbf{Configuration} & \\textbf{Correct} & \\textbf{Incorrect} & '
                         '\\textbf{Correct} & \\textbf{Incorrect} \\\\\n'
                         '\\midrule',
                         '\\bottomrule\n\\end{tabular}\n\\end{table}'],
 'frame_sampling': ['\\begin{table}[!ht]\n'
                    '\\caption{Classification Performance Across Different Frame Sampling '
                    'Configurations}\n'
                    '\\label{tab:frame_sampling}\n'
                    '\\centering\n'
                    '\\small\n'
                    '\\setlength{\\tabcolsep}{3pt}\n'
                    '\\resizebox{\\linewidth}{!}{%\n'
                    '\\begin{tabular}{lccccc}\n'
                    '\\toprule\n'
                    '& \\multicolumn{5}{c}{\\textbf{AUROC}} \\\\\n'
                    '\\cmidrule(lr){2-6}\n'
                    '\\textbf{Configuration} & \\textbf{1 Frame} & \\textbf{5 Frames} & '
                    '\\textbf{10 Frames} & \\textbf{15 Frames} & \\textbf{20 Frames} \\\\\n'
                    '\\midrule',
                    '\\bottomrule\n\\end{tabular}%\n}\n\\end{table}']}


def mean_sd(mean, sd, bold=False, digits=4):
    if pd.isna(mean):
        return "--"
    value = f"{mean:.{digits}f}"
    if pd.notna(sd):
        value += rf" \pm {sd:.{digits}f}"
    if bold:
        value = rf"\mathbf{{{value}}}"
    return f"${value}$"


def ci(low, high, bold=False):
    value = f"[{low:.4f}, {high:.4f}]"
    if bold:
        value = rf"\mathbf{{{value}}}"
    return f"${value}$"


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    combined = []

    def read(name):
        return pd.read_csv(args.results / f"{name}.csv")

    def emit(name, records, lines):
        pd.DataFrame(records).to_csv(args.out / f"{name}.csv", index=False)
        head, tail = LAYOUTS[name]
        tex = "\n".join([head, *lines, tail])
        (args.out / f"{name}.tex").write_text(tex + "\n", encoding="utf-8")
        combined.append(tex)

    def indexed(df):
        return df.set_index("model").loc[list(MODELS)]

    def columns(name, columns, opt=None, digits=None, suffix=None):
        """One row per model; columns are (CSV prefix, mean series, SD series)."""
        opt = opt or {}
        digits = digits or {}
        records, lines = [], []
        for m, label in MODELS.items():
            rec = {"model": m}
            values = [label]
            for key, means, sds in columns:
                v, sd = means.loc[m], sds.loc[m]
                rec[key + "_mean"], rec[key + "_std"] = v, sd
                best = (means.max() if opt[key] == "max" else means.min()) if key in opt else None
                values.append(mean_sd(v, sd, best is not None and np.isclose(v, best, atol=1e-12, rtol=0),
                                      digits.get(key, 4)))
            if suffix is not None:
                extra, formatted = suffix(m)
                rec.update(extra)
                values.extend(formatted)
            records.append(rec)
            lines.append(row(*values))
        emit(name, records, lines)

    def metric(df, key, prefix=None):
        return prefix or key, df[key + "_mean"], df[key + "_std"]

    # Experimental setup
    part = read("partition_audit")
    frame_counts = read("partition_frame_counts").set_index("split").frames
    records, lines = [], []
    for split in ("train", "validation", "calibration", "test"):
        p = part[part.split == split].set_index("label")
        values = [int(p.loc[0,"sequences"]), int(p.loc[1,"sequences"]), int(p.sequences.sum()),
                  int(p.loc[0,"archives"]), int(p.loc[1,"archives"]), int(frame_counts.loc[split])]
        records.append(dict(zip(("partition","authentic_sequences","manipulated_sequences","total_sequences",
                                 "authentic_archives","manipulated_archives","frames"), [split,*values])))
        lines.append(row("Training" if split=="train" else split.title(), *[f"{v:,}" for v in values]))
    totals = pd.DataFrame(records).drop(columns="partition").sum().astype(int).tolist()
    records.append(dict(zip(records[0],["total",*totals])))
    lines += [r"\midrule", row(r"\textbf{Total}", *[rf"\textbf{{{v:,}}}" for v in totals])]
    emit("dataset_partition", records, lines)

    config = read("training_configuration")
    keys = ["model","total_parameters","trainable_parameters","trainable_percentage","learning_rate"]
    config = config[keys].drop_duplicates()
    if config.model.duplicated().any():
        raise ValueError("Training configuration differs between seeds")
    records, lines = [], []
    for m in list(MODELS)[:5]:
        r = config[config.model==m].iloc[0]
        mantissa, exponent = f"{r.learning_rate:.0e}".split("e")
        lr = f"10^{{{int(exponent)}}}" if mantissa=="1" else rf"{mantissa} \times 10^{{{int(exponent)}}}"
        records.append(r.to_dict())
        lines.append(row(MODELS[m],f"{r.total_parameters:,}",f"{r.trainable_parameters:,}",
                         f"{r.trainable_percentage:.3f}",f"${lr}$"))
    emit("model_configurations", records, lines)

    metrics = read("metrics_summary")
    raw, scaled = [indexed(metrics[metrics.variant==v]) for v in ("raw","scaled")]
    for name, keys in [("classification_performance", ["auroc","ap","balanced_accuracy","macro_f1"]),
                       ("class_specific_performance",["accuracy","mcc","sensitivity","specificity"])]:
        columns(name,[metric(raw,k) for k in keys],{k:"max" for k in keys})

    boot = read("bootstrap_auroc")
    seq, arch = [indexed(boot[boot["mode"]==v]) for v in ("sequence","archive")]
    records, lines = [], []
    for m,label in MODELS.items():
        a,b = seq.loc[m],arch.loc[m]
        ratio=b.width/a.width
        records.append(dict(model=m,sequence_ci_low=a.ci_low,sequence_ci_high=a.ci_high,
                            archive_ci_low=b.ci_low,archive_ci_high=b.ci_high,width_ratio=ratio))
        lines.append(row(label,ci(a.ci_low,a.ci_high),ci(b.ci_low,b.ci_high),f"{ratio:.2f}"))
    emit("bootstrap_intervals",records,lines)

    pair=read("bootstrap_pairwise")
    seq_pair=pair[pair["mode"]=="sequence"].set_index(["model_a","model_b"])
    arc_pair=pair[pair["mode"]=="archive"].set_index(["model_a","model_b"])
    records,lines=[],[]
    previous=None
    for (m1,m2),a in seq_pair.iterrows():
        if previous is not None and m1!=previous:
            lines.append(r"\midrule")
        previous=m1
        b=arc_pair.loc[(m1,m2)]
        records.append(dict(model_a=m1,model_b=m2,difference=a.difference,
                            sequence_low=a.bonferroni_low,sequence_high=a.bonferroni_high,
                            archive_low=b.bonferroni_low,archive_high=b.bonferroni_high))
        lines.append(row(f"{PAIR_NAMES[m1]} -- {PAIR_NAMES[m2]}",f"{a.difference:.4f}",
                         ci(a.bonferroni_low,a.bonferroni_high,a.adjusted_excludes_zero),
                         ci(b.bonferroni_low,b.bonferroni_high,b.adjusted_excludes_zero)))
    emit("pairwise_comparison",records,lines)

    weighted=indexed(read("archive_weighted_summary"))
    def delta(m):
        d=weighted.loc[m,"archive_weighted_auc_mean"]-raw.loc[m,"auroc_mean"]
        return {"delta_auroc":d},[f"{d:+.4f}"]
    columns("archive_weighted_performance",[metric(raw,"auroc","sequence_auroc"),
            metric(weighted,"archive_weighted_auc","archive_auroc")],
            {"sequence_auroc":"max","archive_auroc":"max"},suffix=delta)

    records,lines=[],[]
    for m,label in MODELS.items():
        rec={"model":m}
        cells=[label]
        for k in ("nll","brier"):
            for name,d in (("raw",raw),("calibrated",scaled)):
                key=f"{k}_{name}"
                v,sd=d.loc[m,k+"_mean"],d.loc[m,k+"_std"]
                rec[key+"_mean"],rec[key+"_std"]=v,sd
                cells.append(mean_sd(v,sd,v==d[k+"_mean"].min()))
        records.append(rec)
        lines.append(row(*cells))
    ref=read("reference_baseline").iloc[0]
    records.append(dict(model="constant_reference",nll_raw_mean=ref.nll,nll_calibrated_mean=ref.nll,
                        brier_raw_mean=ref.brier,brier_calibrated_mean=ref.brier))
    lines += [r"\midrule",row("Constant Reference",rf"\multicolumn{{2}}{{c}}{{${ref.nll:.4f}$}}",
                              rf"\multicolumn{{2}}{{c}}{{${ref.brier:.4f}$}}")]
    emit("probability_calibration",records,lines)

    reduction=100*(raw.ece_mean-scaled.ece_mean)/raw.ece_mean
    records,lines=[],[]
    for m,label in MODELS.items():
        a,b=raw.loc[m],scaled.loc[m]
        d=reduction.loc[m]
        rec=dict(model=m,raw_ece_mean=a.ece_mean,raw_ece_std=a.ece_std,
                 calibrated_ece_mean=b.ece_mean,calibrated_ece_std=b.ece_std,
                 reduction_percent=d,temperature_mean=b.temperature_mean,temperature_std=b.temperature_std)
        percent=rf"{d:.1f}\%"
        if d==reduction.max():
            percent=rf"\textbf{{{percent}}}"
        lines.append(row(label,mean_sd(a.ece_mean,a.ece_std,a.ece_mean==raw.ece_mean.min()),
                         mean_sd(b.ece_mean,b.ece_std,b.ece_mean==scaled.ece_mean.min()),percent,
                         mean_sd(b.temperature_mean,b.temperature_std,digits=2)))
        records.append(rec)
    emit("ece_comparison",records,lines)

    alternative=read("calibration_comparison_summary").set_index(["model","method"])
    records,lines=[],[]
    for m,label in MODELS.items():
        for method in ("logistic","isotonic"):
            r=alternative.loc[(m,method)]
            values={k+s:r[k+s] for k in ("nll","brier","ece") for s in ("_mean","_std")}
            records.append(dict(model=m,method=method,**values))
            lines.append(row(label,method.title(),*[mean_sd(r[k+"_mean"],r[k+"_std"]) for k in ("nll","brier","ece")]))
    emit("alternative_calibration",records,lines)

    selective=read("selective_test_rank_summary")
    sel_cols=[metric(indexed(selective[selective.target_coverage==v]),"risk",f"risk_{int(v*100)}") for v in (.25,.5,.75)]
    sel_cols.append(metric(raw,"aurc"))
    columns("selective_classification",sel_cols,{k:"min" for k,_,_ in sel_cols})

    validation=read("selective_validation_threshold_summary")
    val_cols=[metric(indexed(validation[validation.validation_target==v]),k,f"{k}_{int(v*100)}")
              for v in (.5,.75) for k in ("test_coverage","test_risk")]
    columns("validation_selective",val_cols,{k:"min" for k,_,_ in val_cols if k.startswith("test_risk")})

    conformal=read("conformal_summary")
    conformal=conformal[np.isclose(conformal.alpha,.10)]
    for name,keys in [("conformal_coverage",("coverage","all_sequences_covered_archive_rate")),
                      ("conformal_singleton",("correct_singleton","wrong_singleton"))]:
        cols=[metric(indexed(conformal[conformal.method==method]),k,method+"_"+k)
              for method in ("sequence_rank","archive_max_rank") for k in keys]
        opt={k:"max" for k,_,_ in cols} if name=="conformal_coverage" else {}
        columns(name,cols,opt)

    budget=read("frame_budget_summary")
    cols=[metric(indexed(budget[budget.frames==n]),"auroc",f"auroc_{n}") for n in (1,5,10,15,20)]
    records,lines=[],[]
    for m,label in MODELS.items():
        best=max(series.loc[m] for _,series,_ in cols)
        records.append(dict(model=m,**{key+s:v.loc[m] for key,mean,sd in cols
                                       for s,v in (("_mean",mean),("_std",sd))}))
        lines.append(row(label,*[mean_sd(mean.loc[m],sd.loc[m],mean.loc[m]==best) for _,mean,sd in cols]))
    emit("frame_sampling",records,lines)

    (args.out/"tables.tex").write_text("\n\n".join(combined)+"\n",encoding="utf-8")
    print(f"Generated {len(combined)} manuscript tables (CSV and LaTeX)")


if __name__ == "__main__":
    main()
