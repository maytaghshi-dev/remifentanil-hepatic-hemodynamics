#!/usr/bin/env python3
"""Step 2 QC: Screen extracted thin-slice AbdomenAtlas3.0Mini CTAs and trace CHA/PHA -> LHA + RHA."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skimage.measure import label
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW_IMG_DIR = pathlib.Path("/mnt/hdd3/patient_specific_cta_raw/images_selected")
RAW_MSK_DIR = pathlib.Path("/mnt/hdd3/patient_specific_cta_raw/masks_0929_1160")
OUT_DIR = pathlib.Path("/home/lemonr/lft_aicu/patient_specific_cta_cfd")


def load_canonical(path: pathlib.Path):
    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = np.asarray(img.dataobj, dtype=np.float32)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return arr, zooms, img.affine


def extract_all_masks_needed(cid: str) -> None:
    """Ensure portal_vein_and_splenic_vein and liver masks are also extracted if missing."""
    import subprocess
    need = [
        f"{cid}/segmentations/liver.nii.gz",
        f"{cid}/segmentations/portal_vein_and_splenic_vein.nii.gz",
    ]
    missing = [n for n in need if not (RAW_MSK_DIR / n).exists()]
    if missing:
        tar_path = RAW_MSK_DIR.parent / "masks_0929_1160.tar.gz"
        subprocess.run(
            ["tar", "-xzf", str(tar_path), "-C", str(RAW_MSK_DIR), *missing],
            check=True,
        )


def screen_case(cid: str) -> dict:
    ct_path = RAW_IMG_DIR / cid / "ct.nii.gz"
    if not ct_path.exists():
        return {"cid": cid, "status": "missing_ct"}

    extract_all_masks_needed(cid)
    ct, zooms, affine = load_canonical(ct_path)
    m_dir = RAW_MSK_DIR / cid / "segmentations"
    aorta, _, _ = load_canonical(m_dir / "aorta.nii.gz")
    ctk, _, _ = load_canonical(m_dir / "celiac_trunk.nii.gz")
    caa, _, _ = load_canonical(m_dir / "celiac_aa.nii.gz")
    liver, _, _ = load_canonical(m_dir / "liver.nii.gz")
    ls2, _, _ = load_canonical(m_dir / "liver_segment_2.nii.gz")
    ls3, _, _ = load_canonical(m_dir / "liver_segment_3.nii.gz")
    pv, _, _ = load_canonical(m_dir / "portal_vein_and_splenic_vein.nii.gz")
    lesion, _, _ = load_canonical(m_dir / "liver_lesion.nii.gz")

    aorta_b = aorta > 0.5
    ctk_b = ctk > 0.5
    caa_b = caa > 0.5
    liver_b = liver > 0.5
    lobe_b = (ls2 > 0.5) | (ls3 > 0.5)
    pv_b = pv > 0.5
    les_vox = int((lesion > 0.5).sum())

    aorta_hu = float(np.median(ct[aorta_b])) if aorta_b.any() else float("nan")
    caa_hu = float(np.median(ct[caa_b])) if caa_b.any() else float("nan")
    caa_p90 = float(np.percentile(ct[caa_b], 90)) if caa_b.any() else float("nan")
    liver_hu = float(np.median(ct[liver_b])) if liver_b.any() else float("nan")
    pv_hu = float(np.median(ct[pv_b])) if pv_b.any() else float("nan")

    # Region of interest around celiac + hepatic hilum
    seed_b = caa_b | ctk_b
    xs, ys, zs = np.where(seed_b)
    pad_x = max(16, int(round(18.0 / zooms[0])))
    pad_y = max(16, int(round(18.0 / zooms[1])))
    pad_z = max(16, int(round(18.0 / zooms[2])))
    sl = (
        slice(max(0, int(xs.min()) - pad_x), min(ct.shape[0], int(xs.max()) + pad_x)),
        slice(max(0, int(ys.min()) - pad_y), min(ct.shape[1], int(ys.max()) + pad_y)),
        slice(max(0, int(zs.min()) - pad_z), min(ct.shape[2], int(zs.max()) + pad_z)),
    )

    ct_roi = ct[sl]
    caa_roi = caa_b[sl]
    ctk_roi = ctk_b[sl]
    pv_roi = pv_b[sl]
    lobe_roi = lobe_b[sl]
    liver_roi = liver_b[sl]

    # Trace continuous arterial lumen from celiac seed using hysteresis HU thresholding
    # High core threshold ensures arterial enhancement; low threshold captures thin 1-voxel LHA/RHA branches
    hi_hu = max(150.0, 0.55 * aorta_hu)
    lo_hu = max(115.0, 0.42 * aorta_hu, liver_hu + 45.0)
    dil_rad = (max(2, int(round(8.0 / zooms[0]))), max(2, int(round(8.0 / zooms[1]))), max(2, int(round(8.0 / zooms[2]))))
    search_zone = ndi.binary_dilation(caa_roi | ctk_roi, structure=np.ones(dil_rad, dtype=bool))
    # Exclude portal vein except within 1 voxel of celiac_aa (to bridge hilum proximity safely)
    pv_excl = ndi.binary_erosion(pv_roi, iterations=1) & (~caa_roi)
    cand_hi = ((ct_roi >= hi_hu) & search_zone & (~pv_excl)) | (caa_roi & (ct_roi >= lo_hu)) | ctk_roi
    cand_lo = ((ct_roi >= lo_hu) & search_zone & (~pv_excl)) | caa_roi | ctk_roi

    # Keep only connected components of cand_lo that touch celiac_trunk or main caa component
    lbl_lo, n_lo = label(cand_lo, return_num=True)
    seed_lbls = set(np.unique(lbl_lo[ctk_roi | caa_roi])) - {0}
    traced = np.isin(lbl_lo, list(seed_lbls))
    # Keep largest connected component of traced
    lbl_tr, n_tr = label(traced, return_num=True)
    if n_tr > 0:
        sizes = np.bincount(lbl_tr.ravel())
        sizes[0] = 0
        traced = lbl_tr == int(np.argmax(sizes))

    # Render 3-view QC MIP figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    mip_cor = np.max(ct_roi, axis=1).T
    mip_ax = np.max(ct_roi, axis=2).T
    mip_sag = np.max(ct_roi, axis=0).T

    for ax, bg, tr_proj, mask_proj, lob_proj, title_s in [
        (axes[0], mip_cor, traced.max(axis=1).T, caa_roi.max(axis=1).T, lobe_roi.max(axis=1).T, "Coronal MIP (x-z)"),
        (axes[1], mip_ax, traced.max(axis=2).T, caa_roi.max(axis=2).T, lobe_roi.max(axis=2).T, "Axial MIP (x-y)"),
        (axes[2], mip_sag, traced.max(axis=0).T, caa_roi.max(axis=0).T, lobe_roi.max(axis=0).T, "Sagittal MIP (y-z)"),
    ]:
        ax.imshow(bg, origin="lower", cmap="gray", vmin=-40, vmax=360, aspect="auto")
        ax.contour(lob_proj.astype(float), levels=[0.5], colors=["#4C72B0"], linewidths=0.8, alpha=0.8)
        ax.contour(mask_proj.astype(float), levels=[0.5], colors=["#DD8452"], linewidths=0.9, linestyles="--")
        ax.contour(tr_proj.astype(float), levels=[0.5], colors=["#D62728"], linewidths=1.0)
        ax.set_title(title_s, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{cid} | zooms={tuple(round(z,3) for z in zooms)} mm | Aorta={aorta_hu:.0f} HU, "
        f"CAA={caa_hu:.0f} HU (p90={caa_p90:.0f}), PV={pv_hu:.0f} HU, Liver={liver_hu:.0f} HU | "
        f"Lesion={les_vox} vox | Traced={int(traced.sum())} vox",
        fontsize=10.5,
    )
    plt.tight_layout()
    qc_png = OUT_DIR / f"qc_cta_{cid}.png"
    plt.savefig(qc_png, dpi=150)
    plt.close(fig)

    info = {
        "cid": cid,
        "status": "ok",
        "shape": list(ct.shape),
        "zooms_mm": list(zooms),
        "aorta_median_hu": round(aorta_hu, 1),
        "celiac_aa_median_hu": round(caa_hu, 1),
        "celiac_aa_p90_hu": round(caa_p90, 1),
        "portal_median_hu": round(pv_hu, 1),
        "liver_median_hu": round(liver_hu, 1),
        "liver_lesion_vox": les_vox,
        "traced_arterial_vox": int(traced.sum()),
        "hi_hu": round(hi_hu, 1),
        "lo_hu": round(lo_hu, 1),
        "roi_slices": [[int(s.start), int(s.stop)] for s in sl],
        "qc_png": str(qc_png),
    }
    print(json.dumps(info, ensure_ascii=False))
    return info


def main() -> None:
    cids = sorted(p.name for p in RAW_IMG_DIR.glob("BDMAP_*") if (p / "ct.nii.gz").exists())
    results = [screen_case(cid) for cid in cids]
    out_json = OUT_DIR / "cta_screening_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary to {out_json}")


if __name__ == "__main__":
    main()
