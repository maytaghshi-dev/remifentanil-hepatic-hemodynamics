# Remifentanil exposure and early postoperative transaminase elevation: computational materials

Code and frozen aggregate outputs that accompany a retrospective study of intraoperative
remifentanil exposure and early postoperative transaminase elevation after sleeve gastrectomy
and gastrectomy. The repository holds aggregate results only. No patient-level or
clinician-level records are included.

## Contents

| Folder | What it holds |
|---|---|
| `physiology_anchors/` | `08_anchor_physiology_poiseuille_compression.py` and its frozen tables. Transcribes published human vascular and surgical-compression measurements, converts a resistance drop to the arteriolar diameter change implied by Poiseuille's law, and converts a published retraction force to a contact pressure (P = F / A). |
| `cfd_3d0d/` | Zero-dimensional hepatic arterial buffer response model, GPU lattice-Boltzmann benchmarks, 3D-0D pulsatile runs of a compressed hepatic artery bifurcation, and the frozen result tables and verification log. |
| `patient_specific_cta_cfd/` | Patient-specific 3D-0D pulsatile CFD sensitivity validation across three tumor-free thin-slice (`0.50–0.70 mm`) arterial-phase abdominal CTAs (AbdomenAtlas 3.0 Mini, CC-BY-NC-SA 4.0), reconstructed STL/centerlines, ParaView `.vtp` TAWSS surfaces, and Figure S3. |
| `multiomics/` | Donor-level analyses of public human liver datasets (HLiCA, GSE126848, GSE151648, GSE289173, GSE192741/GSE192742) and the frozen Mendelian randomization table. |
| `external_databases/` | Reproducible external surgical database script (`mover_epic_cohort_and_models.py`) for MOVER EPIC cohort assembly and patient-clustered LBW-normalized logistic regression (satisfies UCI MOVER DUA open-code requirement; requires authorized local MOVER files). |
| `jca_manuscript_scripts/` | Manuscript statistical recomputation (`recompute_infusion_rate.py`), 3D Couinaud hepatic arterial mapping (`render_fig4a_3d_cfd.py`), vector mechanism rendering (`make_fig5_biorender_vector.py`), and publication ggplot2 scripts (`make_jca_figs_ggplot2.R`). |
| `clinical_aggregates/` | Aggregate clinical summary tables. |

## Reproducing

* Python 3.12 with numpy, pandas, scipy, statsmodels. The CFD scripts also need cupy and a CUDA GPU;
  the 0D model needs the `svzerodsolver` Python binding (v3.2); 3D VTK/ParaView rendering in `patient_specific_cta_cfd/` uses `pyvista` and `vtk` (with `trimesh`, `nibabel`, and `scikit-image` for CTA mesh reconstruction).
* The omics scripts need R with edgeR. They read raw GEO and atlas files from a local `raw/` folder
  that you download from the public sources (not redistributed here).
* Scripts write to the current directory. Run each script from inside its own folder.
* The physiology anchor script has no heavy dependencies:

```
cd physiology_anchors
python 08_anchor_physiology_poiseuille_compression.py
```

## Limits to keep in mind

* The remifentanil-to-resistance scenarios (10 to 30 % resistance drop) are anchored to human
  systemic, mesenteric, forearm and umbilical-artery data. No ex vivo human hepatic-artery
  myography for remifentanil is cited.
* Retractor contact areas in the pressure conversion are illustrative; only the force is taken
  from the literature, and that force comes from an ex vivo porcine test.
* Unlugenc 2007 relaxation values are read from a figure and are approximate.
* The clinical data are retrospective and observational.

## License

MIT. See `LICENSE`.
