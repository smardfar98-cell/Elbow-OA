# Step 2: Two-stage MURA pretraining, 5-fold patient-level CV, bootstrap CIs, DeLong tests, and confounder analysis.
import argparse
import os
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageOps
from scipy import stats
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_torch_load(path: Path, loc):
    try:
        return torch.load(path, map_location=loc, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=loc)


class SquarePad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        pl, pt = (m - w) // 2, (m - h) // 2
        return ImageOps.expand(img, (pl, pt, m - w - pl, m - h - pt), fill=0)


def get_transforms(img_size: int, is_train: bool):
    if is_train:
        return T.Compose([
            SquarePad(), T.Resize((img_size, img_size)), T.RandomHorizontalFlip(0.5),
            T.RandomAffine(degrees=12, translate=(0.06, 0.06), scale=(0.90, 1.10), fill=0),
            T.ColorJitter(brightness=0.15, contrast=0.15), T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([SquarePad(), T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class SingleImageDataset(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), np.asarray(labels, dtype=np.float32), tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB")), torch.tensor(self.labels[i])


class DualViewDataset(Dataset):
    def __init__(self, ap_paths, lat_paths, labels, tf):
        self.ap, self.lat, self.labels, self.tf = list(ap_paths), list(lat_paths), np.asarray(labels, dtype=np.float32), tf
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return self.tf(Image.open(self.ap[i]).convert("RGB")), self.tf(Image.open(self.lat[i]).convert("RGB")), torch.tensor(self.labels[i])


class SingleViewNet(nn.Module):
    def __init__(self, backbone="densenet121", pretrained=True, dropout=0.3):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.encoder.num_features, 1))
    def forward(self, x): return self.head(self.encoder(x)).squeeze(-1)


class DualViewFusionNet(nn.Module):
    def __init__(self, backbone="densenet121", pretrained=True, dropout=0.3):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        fd = self.encoder.num_features
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(fd * 2, 256), nn.LayerNorm(256),
            nn.ReLU(inplace=True), nn.Dropout(dropout * 0.7), nn.Linear(256, 1),
        )
    def forward(self, xa, xl): return self.head(torch.cat([self.encoder(xa), self.encoder(xl)], dim=1)).squeeze(-1)


def make_scaler(amp: bool):
    try: return torch.amp.GradScaler("cuda", enabled=amp)
    except Exception: return torch.cuda.amp.GradScaler(enabled=amp)


def amp_ctx(amp: bool):
    try: return torch.amp.autocast("cuda", enabled=amp)
    except Exception: return torch.cuda.amp.autocast(enabled=amp)


@torch.no_grad()
def predict_loader(model, loader, is_dual: bool, device, amp: bool, tta: bool = True):
    model.eval()
    probs, trues = [], []
    for batch in loader:
        if is_dual:
            xa, xl, y = batch
            xa, xl = xa.to(device, non_blocking=True), xl.to(device, non_blocking=True)
            with amp_ctx(amp):
                p1 = torch.sigmoid(model(xa, xl))
                p = 0.5 * (p1 + torch.sigmoid(model(torch.flip(xa, [3]), torch.flip(xl, [3])))) if tta else p1
        else:
            x, y = batch
            x = x.to(device, non_blocking=True)
            with amp_ctx(amp):
                p1 = torch.sigmoid(model(x))
                p = 0.5 * (p1 + torch.sigmoid(model(torch.flip(x, [3])))) if tta else p1
        probs.append(p.cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(probs), np.concatenate(trues)


def load_curated_df(csv_path: Path, n_folds: int, seed: int) -> pd.DataFrame:
    df, root = pd.read_csv(csv_path), csv_path.parent
    resolve = lambda v: str(root / str(v).replace("\\", "/").strip()) if (root / str(v).replace("\\", "/").strip()).exists() else str(v)
    out = pd.DataFrame({
        "study_id": df["study_anon"].astype(str), "patient_id": df["pid_anon"].astype(str),
        "ap_path": df["ap_png"].apply(resolve), "lat_path": df["lat_png"].apply(resolve), "label": df["label"].astype(int),
    })
    if "study_year" in df.columns: out["study_year"] = pd.to_numeric(df["study_year"], errors="coerce")
    ps_col = "pixel_spacing_ap" if "pixel_spacing_ap" in df.columns else ("pixel_spacing" if "pixel_spacing" in df.columns else None)
    if ps_col: out["pixel_spacing"] = df[ps_col].astype(str)
    if "fold" in df.columns and df["fold"].notna().all():
        out["fold"] = df["fold"].astype(int)
    else:
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        out["fold"] = -1
        for f, (_, vi) in enumerate(sgkf.split(out, out["label"], groups=out["patient_id"])): out.loc[vi, "fold"] = f
    for f in range(n_folds):
        assert len(set(out.loc[out["fold"] != f, "patient_id"]) & set(out.loc[out["fold"] == f, "patient_id"])) == 0
    return out


def load_mura_train(mura_dir: Path) -> pd.DataFrame:
    paths = pd.read_csv(mura_dir / "train_image_paths.csv", header=None)[0].astype(str).tolist()
    p_str, b_str, rows = str(mura_dir.parent), str(mura_dir), []
    for rel in paths:
        if "XR_ELBOW" not in rel.upper(): continue
        rc = rel.replace("\\", "/").lstrip("/")
        c1, c2 = os.path.join(p_str, rc), os.path.join(b_str, rc.replace("MURA-v1.1/", "", 1))
        res = c1 if os.path.exists(c1) else (c2 if os.path.exists(c2) else None)
        if not res: continue
        parts = Path(res).parts
        pid = next((x for x in parts if x.lower().startswith("patient")), "unknown")
        study = next((x for x in parts if x.lower().startswith("study")), "unknown")
        rows.append({"img_path": res, "patient_id": pid, "label": 1 if "positive" in study.lower() else 0})
    return pd.DataFrame(rows)


def pretrain_mura(mura_tr: pd.DataFrame, args, ckpt_dir: Path, device, amp: bool) -> Path:
    ckpt = ckpt_dir / f"mura_xr_elbow_{args.backbone}.pt"
    if ckpt.exists(): return ckpt
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_i, va_i = next(sgkf.split(mura_tr, mura_tr["label"], groups=mura_tr["patient_id"]))
    tr_df, va_df = mura_tr.iloc[tr_i], mura_tr.iloc[va_i]
    tr_l = DataLoader(SingleImageDataset(tr_df["img_path"], tr_df["label"], get_transforms(args.img_size, True)), batch_size=32, shuffle=True, num_workers=args.num_workers)
    va_l = DataLoader(SingleImageDataset(va_df["img_path"], va_df["label"], get_transforms(args.img_size, False)), batch_size=32, shuffle=False, num_workers=args.num_workers)
    model = SingleViewNet(args.backbone, True, args.dropout).to(device)
    pw = max(1, int((tr_df["label"] == 0).sum())) / max(1, int(tr_df["label"].sum()))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.mura_epochs)
    scaler, best_auc = make_scaler(amp), -1.0
    for ep in range(1, args.mura_epochs + 1):
        model.train()
        for x, y in tr_l:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx(amp): loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sch.step()
        vp, vt = predict_loader(model, va_l, False, device, amp, False)
        auc = float(roc_auc_score(vt, vp))
        if auc > best_auc:
            best_auc = auc
            torch.save({"encoder_state": model.encoder.state_dict(), "val_auc": best_auc}, ckpt)
    return ckpt


def run_cv(df: pd.DataFrame, name: str, mode: str, args, ckpt_dir: Path, device, amp: bool, mura_ckpt: Path = None):
    is_dual, oof = (mode == "dual"), np.zeros(len(df), dtype=np.float64)
    for f in range(args.n_folds):
        f_npz, f_pt = ckpt_dir / f"{name}_fold{f}_oof.npz", ckpt_dir / f"{name}_fold{f}_best.pt"
        va_m = (df["fold"] == f).values
        if f_npz.exists() and f_pt.exists():
            oof[va_m] = np.load(f_npz)["probs"]; continue
        seed_everything(args.seed + f)
        tr_df, va_df = df.loc[~va_m].reset_index(drop=True), df.loc[va_m].reset_index(drop=True)
        tr_tf, va_tf = get_transforms(args.img_size, True), get_transforms(args.img_size, False)
        if is_dual:
            tr_ds = DualViewDataset(tr_df["ap_path"], tr_df["lat_path"], tr_df["label"], tr_tf)
            va_ds = DualViewDataset(va_df["ap_path"], va_df["lat_path"], va_df["label"], va_tf)
            model = DualViewFusionNet(args.backbone, mura_ckpt is None, args.dropout)
        else:
            col = "ap_path" if mode == "ap" else "lat_path"
            tr_ds = SingleImageDataset(tr_df[col], tr_df["label"], tr_tf)
            va_ds = SingleImageDataset(va_df[col], va_df["label"], va_tf)
            model = SingleViewNet(args.backbone, mura_ckpt is None, args.dropout)
        if mura_ckpt: model.encoder.load_state_dict(safe_torch_load(mura_ckpt, "cpu")["encoder_state"], strict=True)
        model = model.to(device)
        tr_l = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        va_l = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        pw = max(1, int((tr_df["label"] == 0).sum())) / max(1, int(tr_df["label"].sum()))
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
        opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr * 0.5}, {"params": model.head.parameters(), "lr": args.lr * 3.0}], weight_decay=1e-4)
        sch, scaler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.oa_epochs), make_scaler(amp)
        best_s, no_imp = -1.0, 0
        for _ in range(args.oa_epochs):
            model.train()
            for b in tr_l:
                opt.zero_grad(set_to_none=True)
                if is_dual:
                    xa, xl, y = [t.to(device) for t in b]
                    with amp_ctx(amp): loss = crit(model(xa, xl), y)
                else:
                    x, y = [t.to(device) for t in b]
                    with amp_ctx(amp): loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sch.step()
            vp, vt = predict_loader(model, va_l, is_dual, device, amp, False)
            sc = 0.6 * roc_auc_score(vt, vp) + 0.4 * average_precision_score(vt, vp)
            if sc > best_s: best_s, no_imp = sc, 0; torch.save(model.state_dict(), f_pt)
            else:
                no_imp += 1
                if no_imp >= args.patience: break
        model.load_state_dict(safe_torch_load(f_pt, device))
        fp, ft = predict_loader(model, va_l, is_dual, device, amp, True)
        oof[va_m] = fp; np.savez(f_npz, probs=fp, trues=ft)
    return oof


def delong_roc_test(y_true, p1, p2):
    y_true, p1, p2 = np.asarray(y_true, int), np.asarray(p1, float), np.asarray(p2, float)
    pos, neg = y_true == 1, y_true == 0
    m, n = int(pos.sum()), int(neg.sum())
    def comps(s):
        x, y = s[pos], s[neg]
        tz, tx, ty = stats.rankdata(np.concatenate([x, y])), stats.rankdata(x), stats.rankdata(y)
        v10, v01 = (tz[:m] - tx) / n, 1.0 - (tz[m:] - ty) / m
        return np.mean(v10), v10, v01
    a1, v10_1, v01_1 = comps(p1); a2, v10_2, v01_2 = comps(p2)
    cov = np.cov(np.vstack([v10_1, v10_2]), ddof=1) / m + np.cov(np.vstack([v01_1, v01_2]), ddof=1) / n
    vd = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if vd <= 1e-12: return float(a1 - a2), 0.0, 1.0
    z = (a1 - a2) / np.sqrt(vd)
    return float(a1 - a2), float(z), float(2.0 * stats.norm.sf(abs(z)))


def evaluate_exp(df: pd.DataFrame, probs: np.ndarray, name: str, subset: str, n_boot: int, seed: int):
    y, folds, pids = df["label"].values.astype(int), df["fold"].values, df["patient_id"].values
    yp, ths = np.zeros_like(y), []
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        fpr, tpr, ts = roc_curve(y[tr], probs[tr])
        th = float(ts[np.argmax(tpr - fpr)]); ths.append(th); yp[va] = (probs[va] >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    frocs = [roc_auc_score(y[folds == f], probs[folds == f]) for f in sorted(np.unique(folds)) if len(np.unique(y[folds == f])) == 2]
    fprs = [average_precision_score(y[folds == f], probs[folds == f]) for f in sorted(np.unique(folds)) if len(np.unique(y[folds == f])) == 2]
    vals = {
        "auc_roc": roc_auc_score(y, probs), "auc_pr": average_precision_score(y, probs),
        "sens": tp / max(1, tp + fn), "spec": tn / max(1, tn + fp), "ppv": tp / max(1, tp + fp),
        "npv": tn / max(1, tn + fn), "f1": f1_score(y, yp, zero_division=0),
        "bal_acc": balanced_accuracy_score(y, yp), "acc": (tp + tn) / len(y),
    }
    rng = np.random.default_rng(seed)
    grp = {p: idx.values for p, idx in pd.Series(pids).groupby(pids).groups.items()}
    upids = np.array(list(grp.keys()))
    boot = {k: [] for k in vals}
    for _ in range(n_boot):
        idx = np.concatenate([grp[p] for p in rng.choice(upids, len(upids), replace=True)])
        yb = y[idx]
        if len(np.unique(yb)) < 2: continue
        pb, yh = probs[idx], yp[idx]
        btn, bfp, bfn, btp = confusion_matrix(yb, yh, labels=[0, 1]).ravel()
        boot["auc_roc"].append(roc_auc_score(yb, pb)); boot["auc_pr"].append(average_precision_score(yb, pb))
        boot["sens"].append(btp / max(1, btp + bfn)); boot["spec"].append(btn / max(1, btn + bfp))
        boot["ppv"].append(btp / max(1, btp + bfp)); boot["npv"].append(btn / max(1, btn + bfn))
        boot["f1"].append(f1_score(yb, yh, zero_division=0)); boot["bal_acc"].append(balanced_accuracy_score(yb, yh))
        boot["acc"].append((btp + btn) / len(yb))
    fmt = lambda k: f"{vals[k]:.3f} ({np.percentile(boot[k], 2.5):.3f}-{np.percentile(boot[k], 97.5):.3f})"
    return {
        "Subset": subset, "Model": name, "N_Studies": len(y), "N_OA": int(y.sum()), "N_Normal": int((y == 0).sum()),
        "Fold_AUC_ROC_Mean_SD": f"{np.mean(frocs):.3f} ± {np.std(frocs, ddof=1):.3f}",
        "Fold_AUC_PR_Mean_SD": f"{np.mean(fprs):.3f} ± {np.std(fprs, ddof=1):.3f}",
        "AUC_ROC": round(vals["auc_roc"], 4), "AUC_ROC_95CI": fmt("auc_roc"),
        "AUC_PR": round(vals["auc_pr"], 4), "AUC_PR_95CI": fmt("auc_pr"),
        "Sensitivity_95CI": fmt("sens"), "Specificity_95CI": fmt("spec"),
        "PPV_95CI": fmt("ppv"), "NPV_95CI": fmt("npv"), "F1_95CI": fmt("f1"),
        "BalancedAcc_95CI": fmt("bal_acc"), "Accuracy_95CI": fmt("acc"),
        "Brier_Score": round(brier_score_loss(y, probs), 4), "Nested_Youden_Th": round(float(np.mean(ths)), 4),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }, yp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-csv", type=Path, required=True)
    p.add_argument("--mura-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backbone", type=str, default="densenet121")
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--mura-epochs", type=int, default=10)
    p.add_argument("--oa-epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = load_curated_df(args.data_csv, args.n_folds, args.seed)
    mura_ckpt = pretrain_mura(load_mura_train(args.mura_dir), args, ckpt_dir, device, amp) if (args.mura_dir and args.mura_dir.exists()) else None

    exps = [("AP_only_ImageNet", "ap", None), ("Lat_only_ImageNet", "lat", None), ("DualView_FeatureFusion_ImageNet", "dual", None)]
    if mura_ckpt: exps += [("AP_only_MURA", "ap", mura_ckpt), ("Lat_only_MURA", "lat", mura_ckpt), ("DualView_FeatureFusion_MURA", "dual", mura_ckpt)]

    oofs = {n: run_cv(df, n, m, args, ckpt_dir, device, amp, ck) for n, m, ck in exps}
    oofs["DualView_LateFusion_ImageNet"] = 0.5 * (oofs["AP_only_ImageNet"] + oofs["Lat_only_ImageNet"])
    if mura_ckpt: oofs["DualView_LateFusion_MURA"] = 0.5 * (oofs["AP_only_MURA"] + oofs["Lat_only_MURA"])

    rows, preds = [], {}
    for n, pr in oofs.items():
        r, yp = evaluate_exp(df, pr, n, "Full_Dataset", args.n_bootstrap, args.seed)
        rows.append(r); preds[n] = yp

    if "study_year" in df.columns and "pixel_spacing" in df.columns:
        hm = df["study_year"].isin([2020, 2021]) & df["pixel_spacing"].astype(str).str.contains("0.148")
        hdf = df.loc[hm].reset_index(drop=True)
        for n, pr in oofs.items():
            rh, _ = evaluate_exp(hdf, pr[hm.values], n, "Homogeneous_2020_2021_0.148mm", args.n_bootstrap, args.seed)
            rows.append(rh)

    pairs = [
        ("DualView_LateFusion_ImageNet", "AP_only_ImageNet"), ("DualView_LateFusion_ImageNet", "Lat_only_ImageNet"),
        ("DualView_LateFusion_ImageNet", "DualView_FeatureFusion_ImageNet"),
        ("DualView_FeatureFusion_ImageNet", "AP_only_ImageNet"), ("DualView_FeatureFusion_ImageNet", "Lat_only_ImageNet"),
    ]
    if mura_ckpt:
        pairs += [
            ("DualView_LateFusion_MURA", "AP_only_MURA"), ("DualView_LateFusion_MURA", "Lat_only_MURA"),
            ("DualView_LateFusion_MURA", "DualView_FeatureFusion_MURA"),
            ("DualView_FeatureFusion_MURA", "AP_only_MURA"), ("DualView_FeatureFusion_MURA", "Lat_only_MURA"),
            ("DualView_LateFusion_MURA", "DualView_LateFusion_ImageNet"), ("DualView_FeatureFusion_MURA", "DualView_FeatureFusion_ImageNet"),
            ("AP_only_MURA", "AP_only_ImageNet"), ("Lat_only_MURA", "Lat_only_ImageNet"),
        ]
    y_all = df["label"].values.astype(int)
    dl_rows = []
    for a, b in pairs:
        d, z, pv = delong_roc_test(y_all, oofs[a], oofs[b])
        dl_rows.append({"Model_A": a, "Model_B": b, "AUC_A": round(roc_auc_score(y_all, oofs[a]), 4), "AUC_B": round(roc_auc_score(y_all, oofs[b]), 4), "Delta_AUC (A-B)": round(d, 4), "Z_stat": round(z, 3), "DeLong_p_value": round(pv, 4)})

    oof_tbl = df[["study_id", "patient_id", "label", "fold"]].copy()
    for c in ["study_year", "pixel_spacing"]:
        if c in df.columns: oof_tbl[c] = df[c]
    for n, pr in oofs.items(): oof_tbl[f"prob_{n}"], oof_tbl[f"pred_{n}"] = np.round(pr, 5), preds[n]
    oof_tbl.to_csv(args.out_dir / "all_oof_predictions.csv", index=False)

    with pd.ExcelWriter(args.out_dir / "results_summary.xlsx", engine="openpyxl") as w:
        pd.DataFrame(rows).to_excel(w, sheet_name="Main_and_Confounder_Metrics", index=False)
        pd.DataFrame(dl_rows).to_excel(w, sheet_name="DeLong_Tests", index=False)
        oof_tbl.to_excel(w, sheet_name="OOF_Predictions", index=False)
    print(f"[OK] Saved results_summary.xlsx and all_oof_predictions.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
