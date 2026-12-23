# Step 3: All-8-model 5-fold ensemble specificity evaluation on held-out Stanford MURA XR_ELBOW normal elbows.
import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
DEFAULT_TH = {
    "DualView_LateFusion_ImageNet": 0.2714, "DualView_LateFusion_MURA": 0.2794,
    "AP_only_ImageNet": 0.3199, "Lat_only_ImageNet": 0.4037,
    "AP_only_MURA": 0.4048, "Lat_only_MURA": 0.2942,
    "DualView_FeatureFusion_ImageNet": 0.1386, "DualView_FeatureFusion_MURA": 0.2372,
}


def safe_load(p, dev):
    try: return torch.load(p, map_location=dev, weights_only=False)
    except TypeError: return torch.load(p, map_location=dev)


class SquarePad:
    def __call__(self, img):
        w, h = img.size; m = max(w, h)
        return ImageOps.expand(img, ((m - w) // 2, (m - h) // 2, m - w - (m - w) // 2, m - h - (m - h) // 2), fill=0)


class SingleDS(Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = list(paths), tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB"))


class DualDS(Dataset):
    def __init__(self, p0, p1, tf): self.p0, self.p1, self.tf = list(p0), list(p1), tf
    def __len__(self): return len(self.p0)
    def __getitem__(self, i): return self.tf(Image.open(self.p0[i]).convert("RGB")), self.tf(Image.open(self.p1[i]).convert("RGB"))


class SingleViewNet(nn.Module):
    def __init__(self, backbone="densenet121"):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=False, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.encoder.num_features, 1))
    def forward(self, x): return self.head(self.encoder(x)).squeeze(-1)


class DualViewFusionNet(nn.Module):
    def __init__(self, backbone="densenet121"):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=False, num_classes=0)
        fd = self.encoder.num_features
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(fd * 2, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Dropout(0.21), nn.Linear(256, 1))
    def forward(self, xa, xl): return self.head(torch.cat([self.encoder(xa), self.encoder(xl)], dim=1)).squeeze(-1)


@torch.no_grad()
def infer_ens(ckpt_dir: Path, name: str, loader, is_dual: bool, backbone: str, n_folds: int, dev):
    preds = []
    for f in range(n_folds):
        m = (DualViewFusionNet if is_dual else SingleViewNet)(backbone).to(dev)
        m.load_state_dict(safe_load(ckpt_dir / f"{name}_fold{f}_best.pt", dev))
        m.eval()
        out = []
        for b in loader:
            if is_dual:
                xa, xl = b[0].to(dev), b[1].to(dev)
                p = 0.5 * (torch.sigmoid(m(xa, xl)) + torch.sigmoid(m(torch.flip(xa, [3]), torch.flip(xl, [3]))))
            else:
                x = b.to(dev)
                p = 0.5 * (torch.sigmoid(m(x)) + torch.sigmoid(m(torch.flip(x, [3]))))
            out.append(p.cpu().numpy())
        preds.append(np.concatenate(out))
    return np.mean(preds, axis=0)


def wilson(k, n):
    z, p = 1.96, k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / d
    return f"{p:.3f} ({max(0, c - h):.3f}-{min(1, c + h):.3f})"


def summarize(name, unit, probs, th):
    n = len(probs)
    return {
        "Model": name, "External_Unit": unit, "N": n, "Nested_Th": round(th, 4),
        "Spec_at_NestedTh_95CI": wilson(int(np.sum(probs < th)), n),
        "Spec_at_0.50_95CI": wilson(int(np.sum(probs < 0.50)), n),
        "Median_Prob": round(float(np.median(probs)), 4),
        "IQR_Prob": f"{np.percentile(probs, 25):.4f}-{np.percentile(probs, 75):.4f}",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--mura-valid-csv", type=Path, required=True)
    p.add_argument("--summary-xlsx", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backbone", type=str, default="densenet121")
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ths = dict(DEFAULT_TH)
    if args.summary_xlsx and args.summary_xlsx.exists():
        s = pd.read_excel(args.summary_xlsx, sheet_name="Main_and_Confounder_Metrics")
        for _, r in s[s["Subset"] == "Full_Dataset"].iterrows(): ths[str(r["Model"])] = float(r["Nested_Youden_Th"])

    base = args.mura_valid_csv.parent
    paths = pd.read_csv(args.mura_valid_csv, header=None)[0].astype(str).tolist()
    rows = []
    for rel in paths:
        if "XR_ELBOW" not in rel.upper(): continue
        rc = rel.replace("\\", "/").lstrip("/")
        c1, c2 = os.path.join(str(base.parent), rc), os.path.join(str(base), rc.replace("MURA-v1.1/", "", 1))
        res = c1 if os.path.exists(c1) else (c2 if os.path.exists(c2) else None)
        if not res: continue
        parts = Path(res).parts
        pid = next((x for x in parts if x.lower().startswith("patient")), "unknown")
        st = next((x for x in parts if x.lower().startswith("study")), "unknown")
        if "positive" not in st.lower(): rows.append({"img_path": res, "study_uid": f"{pid}_{st}"})
    norm_df = pd.DataFrame(rows).sort_values(["study_uid", "img_path"]).reset_index(drop=True)

    tf = T.Compose([SquarePad(), T.Resize((args.img_size, args.img_size)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    s_loader = DataLoader(SingleDS(norm_df["img_path"], tf), batch_size=32, shuffle=False)
    pairs = pd.DataFrame([{"img0": sorted(g["img_path"])[0], "img1": sorted(g["img_path"])[1]} for _, g in norm_df.groupby("study_uid") if len(g) >= 2])
    d_loader = DataLoader(DualDS(pairs["img0"], pairs["img1"], tf), batch_size=32, shuffle=False)

    sp = {m: infer_ens(args.ckpt_dir, m, s_loader, False, args.backbone, args.n_folds, dev) for m in ["AP_only_ImageNet", "Lat_only_ImageNet", "AP_only_MURA", "Lat_only_MURA"]}
    fp = {m: infer_ens(args.ckpt_dir, m, d_loader, True, args.backbone, args.n_folds, dev) for m in ["DualView_FeatureFusion_ImageNet", "DualView_FeatureFusion_MURA"]}
    p2i = {pth: idx for idx, pth in enumerate(norm_df["img_path"])}
    i0, i1 = np.array([p2i[x] for x in pairs["img0"]]), np.array([p2i[x] for x in pairs["img1"]])
    late_img = 0.25 * (sp["AP_only_ImageNet"][i0] + sp["Lat_only_ImageNet"][i1] + sp["AP_only_ImageNet"][i1] + sp["Lat_only_ImageNet"][i0])
    late_mura = 0.25 * (sp["AP_only_MURA"][i0] + sp["Lat_only_MURA"][i1] + sp["AP_only_MURA"][i1] + sp["Lat_only_MURA"][i0])

    res_df = pd.DataFrame([
        summarize("DualView_LateFusion_ImageNet", "Multi-view (>=2 imgs, symmetric)", late_img, ths["DualView_LateFusion_ImageNet"]),
        summarize("DualView_LateFusion_MURA", "Multi-view (>=2 imgs, symmetric)", late_mura, ths["DualView_LateFusion_MURA"]),
        summarize("DualView_FeatureFusion_ImageNet", "Multi-view (>=2 imgs)", fp["DualView_FeatureFusion_ImageNet"], ths["DualView_FeatureFusion_ImageNet"]),
        summarize("DualView_FeatureFusion_MURA", "Multi-view (>=2 imgs)", fp["DualView_FeatureFusion_MURA"], ths["DualView_FeatureFusion_MURA"]),
        summarize("AP_only_ImageNet", "Single Radiographs", sp["AP_only_ImageNet"], ths["AP_only_ImageNet"]),
        summarize("Lat_only_ImageNet", "Single Radiographs", sp["Lat_only_ImageNet"], ths["Lat_only_ImageNet"]),
        summarize("AP_only_MURA", "Single Radiographs", sp["AP_only_MURA"], ths["AP_only_MURA"]),
        summarize("Lat_only_MURA", "Single Radiographs", sp["Lat_only_MURA"], ths["Lat_only_MURA"]),
    ])
    res_df.to_csv(args.out_dir / "External_MURA_Specificity_ALL8.csv", index=False)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
