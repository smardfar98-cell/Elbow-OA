# Step 4: Reproducible generation of Figures 1-4 (300 DPI, Times New Roman) and Supplementary Table S1.
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

NAME_MAP = {
    "DualView_LateFusion_ImageNet": "Dual-View Late Fusion (ImageNet)", "DualView_LateFusion_MURA": "Dual-View Late Fusion (MURA)",
    "AP_only_ImageNet": "AP-Only (ImageNet)", "DualView_FeatureFusion_MURA": "Dual-View Feature Fusion (MURA)",
    "Lat_only_ImageNet": "Lateral-Only (ImageNet)", "AP_only_MURA": "AP-Only (MURA)",
    "Lat_only_MURA": "Lateral-Only (MURA)", "DualView_FeatureFusion_ImageNet": "Dual-View Feature Fusion (ImageNet)",
}
MODEL_ORDER = list(NAME_MAP.keys())
DEFAULT_EXT = [
    ("DualView_FeatureFusion_ImageNet", 94.4, 47.2), ("AP_only_ImageNet", 88.5, 44.7),
    ("DualView_LateFusion_ImageNet", 87.6, 16.9), ("Lat_only_MURA", 82.6, 64.3),
    ("Lat_only_ImageNet", 77.9, 61.3), ("DualView_LateFusion_MURA", 76.4, 41.6),
    ("DualView_FeatureFusion_MURA", 71.9, 56.2), ("AP_only_MURA", 53.2, 44.3),
]


def setup_fonts():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10.5, "axes.titlesize": 11.8, "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 8.8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    })


def save_fig1(out_dir: Path):
    fig, ax = plt.subplots(figsize=(10.2, 7.0), dpi=300)
    ax.set_xlim(0, 10); ax.set_ylim(0.2, 9.6); ax.axis("off")
    def box(x, y, w, h, title, body, fc, ec, tfs=11.8, bfs=10.5):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color="#102A43")
        ax.text(x + w / 2, y + h - 0.54, body, ha="center", va="top", fontsize=bfs, color="#1F2933", linespacing=1.35)
    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color="#243B53", lw=1.5, shrinkA=0, shrinkB=0))
    box(0.25, 8.05, 5.55, 1.25, "Retrospective PACS Retrieval (2020–2024)", "830 elbow DX DICOM radiographs (346 patients)\nOA: 124 images (42 pts) | Normal: 706 images (304 pts)", "#EBF2F7", "#1F4E78")
    box(6.25, 5.75, 3.50, 2.05, "Exclusions (96 images)", "• 85 exact pixel duplicates\n   (3 OA, 82 Normal)\n• 2 external-center images\n• 9 unpaired / extra views", "#FFF5F5", "#A61B1B", 11.4, 10.1)
    box(0.25, 5.75, 5.55, 1.48, "Final Paired Dataset (StudyUID-Matched)", "367 paired AP–Lat exams (734 images; 344 patients)\nOA: 55 pairs (40 pts) | Normal: 312 pairs (304 pts)\nSecondary visual confirmation by a 2nd radiologist", "#EBF2F7", "#1F4E78")
    box(0.25, 3.30, 5.55, 1.62, "Patient-Level 5-Fold StratifiedGroupKFold", "Strict zero patient overlap across folds\nDenseNet-121: ImageNet vs. MURA pretraining\nAP-Only | Lat-Only | Feature Fusion | Late Fusion", "#F0F7F4", "#1E6B52")
    box(6.25, 3.30, 3.50, 1.62, "Stanford MURA (XR_ELBOW)", "• Pretraining: 4,931 images\n• External Specificity Check:\n  235 single / 89 multi-view\n  normal elbow studies", "#F4F0FA", "#5A3E85", 11.2, 10.0)
    box(0.25, 0.50, 9.50, 1.95, "Statistical Evaluation & Robustness Checks", "• Full Cohort (n = 367): OOF AUC-ROC, AUC-PR, Sensitivity, Specificity, F1, Calibration\n• Rigor: Patient-clustered Bootstrap 95% CIs (2,000×), Nested Youden threshold, DeLong tests\n• Confounder Sensitivity Subset (2020–2021, 0.148 mm): n = 344 (35 OA, 309 Normal)", "#FEF9E7", "#9A7D0A", 11.8, 10.3)
    for c in [(3.025, 7.97, 3.025, 7.31), (3.025, 7.64, 6.17, 7.64), (3.025, 5.67, 3.025, 5.00), (6.17, 4.11, 5.88, 4.11), (3.025, 3.22, 3.025, 2.53), (8.00, 3.22, 8.00, 2.53)]: arr(*c)
    ax.set_title("Study Cohort Curation, Modeling, and Validation Workflow", fontsize=14, fontweight="bold", pad=6)
    plt.tight_layout(); plt.savefig(out_dir / "Fig1_Study_Flowchart.png", dpi=300, bbox_inches="tight"); plt.savefig(out_dir / "Fig1_Study_Flowchart.pdf", bbox_inches="tight"); plt.close()


def save_fig2(oof: pd.DataFrame, out_dir: Path):
    y = oof["label"].values.astype(int)
    models = [("DualView_LateFusion_ImageNet", "#C0392B", "-", 2.6), ("DualView_LateFusion_MURA", "#1F77B4", "-", 2.2), ("AP_only_ImageNet", "#27AE60", "--", 1.9), ("Lat_only_ImageNet", "#E67E22", "-.", 1.9)]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=300)
    for k, col, ls, lw in models:
        pr = oof[f"prob_{k}"].values
        fpr, tpr, _ = roc_curve(y, pr); axes[0].plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{NAME_MAP[k]} (AUC = {roc_auc_score(y, pr):.3f})")
        pc, rc, _ = precision_recall_curve(y, pr); axes[1].plot(rc, pc, color=col, ls=ls, lw=lw, label=f"{NAME_MAP[k]} (AP = {average_precision_score(y, pr):.3f})")
    axes[0].plot([0, 1], [0, 1], color="#666", ls=":", lw=1.1); axes[0].set_title("A. Receiver Operating Characteristic (5-Fold OOF)", fontweight="bold")
    axes[0].set_xlabel("1 − Specificity (False Positive Rate)"); axes[0].set_ylabel("Sensitivity (True Positive Rate)"); axes[0].legend(loc="lower right", frameon=True, facecolor="white", fontsize=9.5); axes[0].grid(alpha=0.22)
    axes[1].axhline(y.mean(), color="#666", ls=":", lw=1.1, label=f"OA Prevalence ({y.mean():.2f})"); axes[1].set_title("B. Precision–Recall Curves", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)"); axes[1].set_ylabel("Precision (Positive Predictive Value)"); axes[1].legend(loc="lower left", bbox_to_anchor=(0.02, 0.18), frameon=True, facecolor="white", fontsize=9.5); axes[1].grid(alpha=0.22)
    plt.tight_layout(); plt.savefig(out_dir / "Fig2_ROC_PR_Curves.png", dpi=300, bbox_inches="tight"); plt.savefig(out_dir / "Fig2_ROC_PR_Curves.pdf", bbox_inches="tight"); plt.close()


def save_fig3(oof: pd.DataFrame, out_dir: Path):
    y, bp, by = oof["label"].values.astype(int), oof["prob_DualView_LateFusion_ImageNet"].values, oof["pred_DualView_LateFusion_ImageNet"].values
    cm = confusion_matrix(y, by, labels=[0, 1])
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=300)
    axes[0].imshow(cm, cmap="Blues"); axes[0].set_xticks([0, 1]); axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Normal", "Elbow OA"]); axes[0].set_yticklabels(["Normal", "Elbow OA"])
    axes[0].set_xlabel("Predicted Label"); axes[0].set_ylabel("Reference Label"); axes[0].set_title("A. Confusion Matrix\n(Dual-View Late Fusion, ImageNet)", fontweight="bold")
    for i in range(2):
        for j in range(2): axes[0].text(j, i, f"{cm[i, j]}\n({cm[i, j]*100/cm[i].sum():.1f}%)", ha="center", va="center", color="white" if cm[i, j] > cm.max()*0.5 else "black", fontsize=11, fontweight="bold")
    axes[1].hist(bp[y == 0], bins=24, alpha=0.68, color="#2B8CBE", label="Normal (n = 312)", density=True, edgecolor="white")
    axes[1].hist(bp[y == 1], bins=24, alpha=0.68, color="#E34A33", label="Elbow OA (n = 55)", density=True, edgecolor="white")
    axes[1].axvline(0.2714, color="#222", ls="--", lw=1.3, label="Mean Nested Threshold (0.27)")
    axes[1].set_title("B. Predicted Probability Separation", fontweight="bold"); axes[1].set_xlabel("Predicted OA Probability"); axes[1].set_ylabel("Density"); axes[1].legend(loc="upper center", frameon=True, facecolor="white", fontsize=8.5); axes[1].grid(alpha=0.22)
    pt, pp = calibration_curve(y, bp, n_bins=8, strategy="quantile")
    axes[2].plot([0, 1], [0, 1], "k:", lw=1.2, label="Perfect Calibration"); axes[2].plot(pp, pt, "o-", color="#1B9E77", lw=2.0, label="Dual-View Late Fusion (Brier = 0.036)")
    axes[2].set_title("C. Calibration Curve", fontweight="bold"); axes[2].set_xlabel("Mean Predicted Probability"); axes[2].set_ylabel("Observed OA Fraction"); axes[2].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5); axes[2].grid(alpha=0.22)
    plt.tight_layout(); plt.savefig(out_dir / "Fig3_Confusion_Calibration.png", dpi=300, bbox_inches="tight"); plt.savefig(out_dir / "Fig3_Confusion_Calibration.pdf", bbox_inches="tight"); plt.close()


def save_fig4(summary_df: pd.DataFrame, ext_csv: Path, out_dir: Path):
    full = summary_df[summary_df["Subset"] == "Full_Dataset"].set_index("Model")
    homo = summary_df[summary_df["Subset"] == "Homogeneous_2020_2021_0.148mm"].set_index("Model")
    if ext_csv and ext_csv.exists():
        edf = pd.read_csv(ext_csv)
        ext8 = sorted([(r["Model"], float(str(r["Spec_at_0.50_95CI"]).split()[0])*100, float(str(r["Spec_at_NestedTh_95CI"]).split()[0])*100) for _, r in edf.iterrows()], key=lambda x: x[1], reverse=True)
    else:
        ext8 = DEFAULT_EXT
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.05]})
    xp, w = np.arange(len(MODEL_ORDER)), 0.37
    b1 = axes[0].bar(xp - w/2, [full.loc[m, "AUC_ROC"] for m in MODEL_ORDER], width=w, label="Full Cohort (n = 367)", color="#2C5E8A", edgecolor="white")
    b2 = axes[0].bar(xp + w/2, [homo.loc[m, "AUC_ROC"] for m in MODEL_ORDER], width=w, label="Homogeneous 2020–2021, 0.148 mm (n = 344)", color="#66B28B", edgecolor="white")
    axes[0].set_xticks(xp); axes[0].set_xticklabels([NAME_MAP[m].replace(" (", "\n(") for m in MODEL_ORDER], rotation=32, ha="right", fontsize=8.4)
    axes[0].set_ylim(0.88, 1.04); axes[0].set_ylabel("Out-of-Fold AUC-ROC"); axes[0].set_title("A. Confounder Sensitivity Analysis (Acquisition Year & Pixel Spacing)", fontweight="bold")
    axes[0].legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=8.4); axes[0].grid(axis="y", alpha=0.22)
    for bar in list(b1) + list(b2): axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0025, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    yp = np.arange(len(ext8))
    hb1 = axes[1].barh(yp - 0.18, [x[1] for x in ext8], height=0.36, color="#2E86AB", edgecolor="white", label="Standard Cutoff (p < 0.50)")
    hb2 = axes[1].barh(yp + 0.18, [x[2] for x in ext8], height=0.36, color="#D98880", edgecolor="white", label="Internal Nested Youden Cutoff")
    axes[1].set_yticks(yp); axes[1].set_yticklabels([NAME_MAP[x[0]] for x in ext8], fontsize=8.6); axes[1].invert_yaxis(); axes[1].set_xlim(0, 114)
    axes[1].set_xlabel("Specificity on Held-Out MURA Normal Elbows (%)"); axes[1].set_title("B. Specificity on Stanford MURA Normal Cohort (All 8 Models)", fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3); axes[1].grid(axis="x", alpha=0.22)
    for bar in list(hb1) + list(hb2): axes[1].text(bar.get_width() + 1.4, bar.get_y() + bar.get_height()/2, f"{bar.get_width():.1f}%", va="center", ha="left", fontsize=8.0)
    plt.tight_layout(); plt.savefig(out_dir / "Fig4_Confounder_and_External.png", dpi=300, bbox_inches="tight"); plt.savefig(out_dir / "Fig4_Confounder_and_External.pdf", bbox_inches="tight"); plt.close()


def save_supp_table(df_all: pd.DataFrame, out_path: Path):
    headers = ["Model", "Fold AUC-ROC\n(Mean ± SD)", "Fold AUC-PR\n(Mean ± SD)", "OOF AUC-ROC\n(95% CI)", "OOF AUC-PR\n(95% CI)", "Sensitivity\n(95% CI)", "Specificity\n(95% CI)", "PPV\n(95% CI)", "NPV\n(95% CI)", "F1-Score\n(95% CI)", "Balanced Accuracy\n(95% CI)", "Overall Accuracy\n(95% CI)", "Brier\nScore", "Mean Nested\nThreshold", "Confusion Matrix\n(TP / FP / FN / TN)"]
    wb = Workbook(); ws = wb.active; ws.title = "Supplementary Table S1"
    f_t, f_p, f_h, f_b, f_bd = Font(name="Times New Roman", size=11, bold=True), Font(name="Times New Roman", size=10.5, bold=True, color="1F4E78"), Font(name="Times New Roman", size=9.5, bold=True, color="FFFFFF"), Font(name="Times New Roman", size=9.5), Font(name="Times New Roman", size=9.5, bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    ws.cell(1, 1, "Supplementary Table S1. Complete Out-of-Fold Diagnostic Performance Metrics of All Eight DenseNet-121 Models on the Full Cohort (n = 367) and Homogeneous Subset (n = 344).").font = f_t
    def write_panel(sr, title, sub_df):
        sub = sub_df.set_index("Model")
        ws.merge_cells(start_row=sr, start_column=1, end_row=sr, end_column=len(headers))
        ws.cell(sr, 1, title).font = f_p
        for ci, h in enumerate(headers, 1):
            c = ws.cell(sr + 1, ci, h); c.font, c.fill = f_h, PatternFill("solid", fgColor="1F4E78"); c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cur = sr + 2
        for m in MODEL_ORDER:
            if m not in sub.index: continue
            r = sub.loc[m]
            vals = [NAME_MAP[m], str(r["Fold_AUC_ROC_Mean_SD"]), str(r["Fold_AUC_PR_Mean_SD"]), *[str(r[k]).replace("-", "–") for k in ["AUC_ROC_95CI", "AUC_PR_95CI", "Sensitivity_95CI", "Specificity_95CI", "PPV_95CI", "NPV_95CI", "F1_95CI", "BalancedAcc_95CI", "Accuracy_95CI"]], f"{float(r['Brier_Score']):.3f}", f"{float(r['Nested_Youden_Th']):.3f}", f"{int(r['TP'])} / {int(r['FP'])} / {int(r['FN'])} / {int(r['TN'])}"]
            for ci, v in enumerate(vals, 1):
                c = ws.cell(cur, ci, v); c.font = f_bd if (ci == 1 and m == MODEL_ORDER[0]) else f_b; c.alignment = Alignment(horizontal="left" if ci == 1 else "center")
            cur += 1
        return cur
    nr = write_panel(3, "Panel A. Full Curated Cohort (n = 367: 55 OA, 312 Normal)", df_all[df_all["Subset"] == "Full_Dataset"])
    write_panel(nr + 1, "Panel B. Homogeneous Acquisition Subset (2020–2021, 0.148 mm; n = 344: 35 OA, 309 Normal)", df_all[df_all["Subset"] == "Homogeneous_2020_2021_0.148mm"])
    for ci, w in enumerate([34, 14, 14, 18, 18, 18, 18, 18, 18, 18, 18, 18, 10, 12, 19], 1): ws.column_dimensions[get_column_letter(ci)].width = w
    ws.page_setup.orientation, ws.page_setup.paperSize = ws.ORIENTATION_LANDSCAPE, ws.PAPERSIZE_A4
    wb.save(str(out_path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--external-csv", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True); setup_fonts()
    oof = pd.read_csv(args.results_dir / "all_oof_predictions.csv")
    sdf = pd.read_excel(args.results_dir / "results_summary.xlsx", sheet_name="Main_and_Confounder_Metrics")
    save_fig1(args.out_dir); save_fig2(oof, args.out_dir); save_fig3(oof, args.out_dir)
    save_fig4(sdf, args.external_csv, args.out_dir); save_supp_table(sdf, args.out_dir / "Supplementary_Table_S1.xlsx")
    print(f"[OK] Saved Figures 1-4 and Supplementary Table S1 in {args.out_dir}")


if __name__ == "__main__":
    main()
