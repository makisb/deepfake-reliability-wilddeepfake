"""Generate manuscript-ready LaTeX and numeric CSV tables from evaluation outputs."""
import argparse
from pathlib import Path
import pandas as pd

MODELS = {
    "efficientnet_b0_full": "EfficientNet-B0 (FT)", "vit_b16_full": "ViT-B/16 (FT)",
    "vit_b16_ln": "ViT-B/16 (LN)", "clip_b16_ln": "CLIP ViT-B/16 (LN)",
    "dinov3_b16_ln": "DINOv3 ViT-B/16 (LN)", "simple_fusion": "Simple Fusion",
    "weighted_fusion": "Weighted Fusion",
}
NAMES = {"auroc": "AUROC", "ap": "AP", "balanced_accuracy": "BA",
         "macro_f1": "Macro-F1", "accuracy": "Accuracy", "mcc": "MCC",
         "sensitivity": "Sensitivity", "specificity": "Specificity",
         "nll": "NLL", "brier": "Brier", "ece": "ECE", "aurc": "AURC",
         "temperature": "Temperature", "archive_weighted_auc": "Archive AUROC",
         "archive_weighted_balanced_accuracy": "Archive BA",
         "coverage": "Coverage", "coverage_authentic": "Authentic Coverage",
         "coverage_manipulated": "Manipulated Coverage", "avg_set_size": "Set Size",
         "all_sequences_covered_archive_rate": "Archive Coverage",
         "singleton_rate": "Singleton Rate", "correct_singleton": "Correct Singleton",
         "wrong_singleton": "Wrong Singleton", "ambiguous_rate": "Ambiguous Rate",
         "empty_rate": "Empty Rate", "singleton_accuracy": "Singleton Accuracy",
         "risk": "Risk", "actual_coverage": "Actual Coverage", "test_coverage": "Test Coverage",
         "test_risk": "Test Risk", "wrong_accepted_rate": "Wrong Accepted Rate"}

def fmt(x):
    if pd.isna(x): return "--"
    if isinstance(x, bool): return "Yes" if x else "No"
    if isinstance(x, float): return f"{x:.4f}"
    return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

def mean_sd(df, metrics, keys=("model",)):
    result = df[list(keys)].copy()
    for metric in metrics:
        result[NAMES.get(metric, metric)] = [
            "--" if pd.isna(m) else f"${m:.4f} \\pm {s:.4f}$" if pd.notna(s) else f"${m:.4f}$"
            for m, s in zip(df[metric+"_mean"], df[metric+"_std"])]
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("tables"))
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    all_tex = []
    def read(name):
        df = pd.read_csv(a.results/f"{name}.csv")
        if "model" in df:
            df["_order"] = df.model.map({k:i for i,k in enumerate(MODELS)})
            df = df.sort_values("_order", kind="stable").drop(columns="_order")
        return df.reset_index(drop=True)
    def emit(name, caption, raw, display=None):
        raw.to_csv(a.out/f"{name}.csv", index=False)
        df = (display if display is not None else raw).copy()
        df = df.rename(columns={"model":"Configuration","model_a":"Configuration A","model_b":"Configuration B",
                                "alpha":"Alpha","method":"Method","variant":"Variant","frames":"Frames",
                                "target_coverage":"Target Coverage","validation_target":"Validation Target"})
        for col in df.columns:
            df[col] = df[col].map(lambda v: MODELS.get(v, v) if isinstance(v,str) else v)
        def cell(v): return v if isinstance(v,str) and v.startswith("$") else fmt(v)
        body = [" & ".join(cell(v) for v in row)+r" \\" for row in df.itertuples(index=False,name=None)]
        tex = "\n".join([r"\begin{table}[!ht]",r"\centering",r"\small",
                          r"\caption{"+caption+"}",r"\label{tab:"+name+"}",
                          r"\begin{tabular}{l"+"c"*(len(df.columns)-1)+"}",r"\toprule",
                          " & ".join(r"\textbf{"+fmt(c)+"}" for c in df.columns)+r" \\",
                          r"\midrule",*body,r"\bottomrule",r"\end{tabular}",r"\end{table}"])
        (a.out/f"{name}.tex").write_text(tex+"\n",encoding="utf-8")
        all_tex.append(tex)
    def ms(name, caption, df, metrics, keys=("model",)):
        cols=list(keys)+[m+s for m in metrics for s in ("_mean","_std")]
        emit(name,caption,df[cols],mean_sd(df,metrics,keys))
    # Section 4
    part = read("partition_audit")
    rows=[]
    for split in ("train","validation","calibration","test"):
        p=part[part.split==split].set_index("label")
        rows.append([split.title(), int(p.loc[0,"sequences"]), int(p.loc[1,"sequences"]),
                     int(p.sequences.sum()),int(p.loc[0,"archives"]),int(p.loc[1,"archives"]),int(p.archives.sum())])
    rows.append(["Total"]+[sum(r[i] for r in rows) for i in range(1,7)])
    emit("dataset_partition","Dataset Partition at Sequence and Archive Levels",
         pd.DataFrame(rows,columns=["Partition","Authentic Sequences","Manipulated Sequences","Total Sequences",
                                    "Authentic Archives","Manipulated Archives","Total Archives"]))
    config=read("training_configuration")
    cols=["model","total_parameters","trainable_parameters","trainable_percentage","learning_rate"]
    constants=config[cols].drop_duplicates()
    if constants.model.duplicated().any(): raise ValueError("Training configuration differs between seeds")
    emit("model_configurations","Detector Configurations and Trainable Parameters",constants,
         constants.rename(columns={"total_parameters":"Total Parameters","trainable_parameters":"Trainable Parameters",
                                   "trainable_percentage":"Trainable (%)","learning_rate":"Learning Rate"})
         .assign(**{"Learning Rate":constants.learning_rate.map(lambda v:f"${v:.0e}$")}))
    metrics=read("metrics_summary"); raw=metrics[metrics.variant=="raw"].copy()
    ms("classification_performance","Comparative Classification Performance of the Investigated Detector Configurations",
       raw,["auroc","ap","balanced_accuracy","macro_f1"])
    ms("class_specific_performance","Threshold-Dependent and Class-Specific Classification Performance",
       raw,["accuracy","mcc","sensitivity","specificity"])
    archive=raw.merge(read("archive_weighted_summary"),on="model")
    ms("archive_weighted_performance","Sequence-Weighted and Archive-Weighted Classification Performance",
       archive,["auroc","archive_weighted_auc","balanced_accuracy","archive_weighted_balanced_accuracy"])
    boot=read("bootstrap_auroc")
    keys=["mode","model","mean_auroc","ci_low","ci_high"]
    emit("bootstrap_intervals","Bootstrap Confidence Intervals for AUROC",boot[keys])
    pair=read("bootstrap_pairwise")
    for mode in ("sequence","archive"):
        df=pair[pair["mode"]==mode].drop(columns="mode")
        emit(f"bootstrap_pairwise_{mode}",f"Paired AUROC Differences under {mode.title()} Resampling",df)
    ms("probability_calibration","Probability Calibration Before and After Temperature Scaling",metrics,
       ["nll","brier"],("model","variant"))
    ms("calibration_error","Calibration Error and Temperature Scaling",metrics,
       ["ece","temperature"],("model","variant"))
    alternative=read("calibration_comparison_summary")
    alternative=alternative[alternative.method!="temperature"].copy()
    alternative["method"]=alternative.method.map({"logistic":"Logistic","isotonic":"Isotonic"})
    ms("alternative_calibration","Comparison of Alternative Probability Calibration Methods",alternative,
       ["nll","brier","ece"],("model","method"))
    ms("selective_classification","Selective Classification at Fixed Test Coverage",read("selective_test_rank_summary"),
       ["actual_coverage","risk","wrong_accepted_rate"],("model","target_coverage"))
    ms("validation_selective","Selective Classification with Validation-Selected Thresholds",
       read("selective_validation_threshold_summary"),["test_coverage","test_risk","wrong_accepted_rate"],("model","validation_target"))
    conformal=read("conformal_summary")
    ms("conformal_coverage","Conformal Prediction Coverage",conformal,
       ["coverage","coverage_authentic","coverage_manipulated","avg_set_size","all_sequences_covered_archive_rate"],
       ("model","method","alpha"))
    ms("conformal_singletons","Conformal Prediction Set Composition",conformal,
       ["singleton_rate","correct_singleton","wrong_singleton","ambiguous_rate","empty_rate","singleton_accuracy"],
       ("model","method","alpha"))
    ms("frame_sampling","Sensitivity to Frame Sampling",read("frame_budget_summary"),
       ["auroc","ap","nll","ece"],("model","frames"))
    (a.out/"tables.tex").write_text("\n\n".join(all_tex)+"\n",encoding="utf-8")
    print(f"Generated {len(all_tex)} tables (CSV and LaTeX)")

if __name__ == "__main__":
    main()

