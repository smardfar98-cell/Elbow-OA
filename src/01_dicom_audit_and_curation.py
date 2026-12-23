# Step 1: DICOM audit, MD5 deduplication, StudyUID view pairing, 5-fold split, and 512x512 PNG export.
import argparse
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image, ImageOps
from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
GENERIC_EMPTY = {"", "NONE", "NAN", "NULL", "N/A", "UNKNOWN", "ANON", "ANONYMOUS"}


def short_hash(val, prefix: str) -> str:
    if val is None:
        return ""
    s = str(val).strip().upper()
    if s in GENERIC_EMPTY:
        return ""
    return f"{prefix}_{hashlib.sha256(s.encode('utf-8', errors='ignore')).hexdigest()[:10]}"


def fmt_spacing(val) -> str:
    if val is None:
        return ""
    try:
        if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
            return " x ".join(f"{float(x):.4f}" for x in val)
        return str(val).strip()
    except Exception:
        return str(val).strip()


def dicom_to_uint8(ds) -> np.ndarray:
    arr = ds.pixel_array
    try:
        arr = apply_modality_lut(arr, ds)
    except Exception:
        arr = arr.astype(np.float32)

    used_voi = False
    try:
        voi = apply_voi_lut(arr, ds)
        voi_f = np.asarray(voi, dtype=np.float32)
        if np.isfinite(voi_f).all() and (np.percentile(voi_f, 99.5) - np.percentile(voi_f, 0.5)) > 1e-3:
            arr_f, used_voi = voi_f, True
        else:
            arr_f = np.asarray(arr, dtype=np.float32)
    except Exception:
        arr_f = np.asarray(arr, dtype=np.float32)

    if not used_voi:
        p_low, p_high = np.percentile(arr_f, [0.5, 99.5])
        if p_high > p_low:
            arr_f = np.clip(arr_f, p_low, p_high)

    if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip().upper() == "MONOCHROME1":
        arr_f = np.max(arr_f) - arr_f

    mn, mx = float(np.min(arr_f)), float(np.max(arr_f))
    return np.clip((arr_f - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8) if mx > mn else np.zeros_like(arr_f, dtype=np.uint8)


def letterbox_square(arr_u8: np.ndarray, size: int = 512) -> Image.Image:
    return ImageOps.pad(Image.fromarray(arr_u8, mode="L"), (size, size), method=Image.Resampling.LANCZOS, color=0)


def main():
    p = argparse.ArgumentParser(description="DICOM audit, curation, and patient-level 5-fold split.")
    p.add_argument("--dicom-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--oa-folder", type=str, default="ill (DCM)")
    p.add_argument("--normal-folder", type=str, default="normal (DCM)")
    p.add_argument("--max-bits-stored", type=int, default=14)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    img_out = args.out_dir / f"images_{args.img_size}"
    img_out.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    for cls, folder in {"ill": args.oa_folder, "normal": args.normal_folder}.items():
        for vw in ["AP", "Lat"]:
            sub_dir = args.dicom_dir / folder / vw
            for fpath in sorted(sub_dir.rglob("*")):
                if not fpath.is_file():
                    continue
                ds = pydicom.dcmread(str(fpath), force=True)
                arr = ds.pixel_array
                img_lat = str(getattr(ds, "ImageLaterality", "")).strip().upper()
                lat = str(getattr(ds, "Laterality", "")).strip().upper()
                sdate = str(getattr(ds, "StudyDate", "")).strip()
                raw_rows.append({
                    "class_label": cls, "label": 1 if cls == "ill" else 0, "view_folder": vw,
                    "full_path": str(fpath), "file_name": fpath.name,
                    "pid_anon": short_hash(getattr(ds, "PatientID", None), "PID"),
                    "study_anon": short_hash(getattr(ds, "StudyInstanceUID", None), "STD"),
                    "pixel_md5": hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest(),
                    "laterality": img_lat if img_lat else lat,
                    "study_year": int(sdate[:4]) if len(sdate) >= 4 and sdate[:4].isdigit() else -1,
                    "bits_stored": int(getattr(ds, "BitsStored", 0)),
                    "scanner_model": str(getattr(ds, "ManufacturerModelName", "")).strip(),
                    "pixel_spacing": fmt_spacing(getattr(ds, "PixelSpacing", None)),
                    "rows": int(getattr(ds, "Rows", arr.shape[0])), "cols": int(getattr(ds, "Columns", arr.shape[1])),
                })

    raw_df = pd.DataFrame(raw_rows)
    df_valid = raw_df[raw_df["bits_stored"] <= args.max_bits_stored].copy()
    df_dedup = df_valid.drop_duplicates(subset=["class_label", "view_folder", "pixel_md5"]).copy()

    pair_records = []
    for (cls, study), g in df_dedup.groupby(["class_label", "study_anon"]):
        aps = g[g["view_folder"] == "AP"].sort_values("file_name")
        lats = g[g["view_folder"] == "Lat"].sort_values("file_name")
        if len(aps) == 1 and len(lats) == 1:
            chosen = [("SINGLE_STUDY", aps.iloc[0], lats.iloc[0])]
        elif len(aps) >= 1 and len(lats) >= 1:
            chosen = []
            for side in ["L", "R"]:
                s_ap, s_lat = aps[aps["laterality"] == side], lats[lats["laterality"] == side]
                if len(s_ap) >= 1 and len(s_lat) >= 1:
                    b_ap = s_ap.assign(area=s_ap["rows"] * s_ap["cols"]).sort_values("area", ascending=False).iloc[0]
                    b_lat = s_lat.assign(area=s_lat["rows"] * s_lat["cols"]).sort_values("area", ascending=False).iloc[0]
                    chosen.append((f"MULTI_OR_BILATERAL_{side}", b_ap, b_lat))
        else:
            chosen = []

        for rule, ap_r, lat_r in chosen:
            homog = (ap_r["study_year"] in [2020, 2021]) and (ap_r["pixel_spacing"] == "0.1480 x 0.1480") and (lat_r["pixel_spacing"] == "0.1480 x 0.1480")
            pair_records.append({
                "class_label": cls, "label": int(ap_r["label"]), "pid_anon": ap_r["pid_anon"], "study_anon": study,
                "pair_rule": rule, "laterality_ap": ap_r["laterality"], "laterality_lat": lat_r["laterality"],
                "study_year": int(ap_r["study_year"]), "scanner_model": ap_r["scanner_model"],
                "pixel_spacing_ap": ap_r["pixel_spacing"], "pixel_spacing_lat": lat_r["pixel_spacing"],
                "homogeneous_2020_2021_0148": bool(homog), "ap_src_path": ap_r["full_path"], "lat_src_path": lat_r["full_path"],
            })

    pairs_df = pd.DataFrame(pair_records).sort_values(["label", "pid_anon", "study_anon", "pair_rule"]).reset_index(drop=True)
    pairs_df["exam_id"] = [f"EX_{i+1:04d}" for i in range(len(pairs_df))]

    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    pairs_df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(pairs_df, pairs_df["label"], groups=pairs_df["pid_anon"])):
        pairs_df.loc[val_idx, "fold"] = fold_idx
    assert (pairs_df.groupby("pid_anon")["fold"].nunique() == 1).all(), "Patient leakage detected!"

    ap_pngs, lat_pngs = [], []
    for _, row in pairs_df.iterrows():
        ap_name, lat_name = f"{row['exam_id']}_AP.png", f"{row['exam_id']}_Lat.png"
        letterbox_square(dicom_to_uint8(pydicom.dcmread(row["ap_src_path"], force=True)), args.img_size).save(img_out / ap_name)
        letterbox_square(dicom_to_uint8(pydicom.dcmread(row["lat_src_path"], force=True)), args.img_size).save(img_out / lat_name)
        ap_pngs.append(f"images_{args.img_size}/{ap_name}")
        lat_pngs.append(f"images_{args.img_size}/{lat_name}")

    pairs_df["ap_png"], pairs_df["lat_png"] = ap_pngs, lat_pngs
    cols = ["exam_id", "pid_anon", "study_anon", "label", "class_label", "fold", "ap_png", "lat_png",
            "pair_rule", "laterality_ap", "laterality_lat", "study_year", "scanner_model",
            "pixel_spacing_ap", "pixel_spacing_lat", "homogeneous_2020_2021_0148"]
    pairs_df[cols].to_csv(args.out_dir / "master_paired_dataset.csv", index=False)
    print(f"[OK] Curated {len(pairs_df)} pairs ({pairs_df['pid_anon'].nunique()} patients) with zero leakage.")


if __name__ == "__main__":
    main()
