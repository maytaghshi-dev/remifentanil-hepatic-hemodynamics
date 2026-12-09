# Patient-Specific Thin-Slice CTA 3D-0D Pulsatile CFD Sensitivity Validation

This folder extends [`cfd_3d0d/`](../cfd_3d0d/) with **three real human, tumor-free, thin-slice arterial-phase abdominal CTAs** (`0.50–0.70 mm` slice thickness) from **AbdomenAtlas 3.0 Mini** (CC-BY-NC-SA 4.0; raw CT volumes are not redistributed).

## Cohort & Reconstructed Geometries (`A_min / A_0 = 50.0%` LHA Compression)

| Case | CTA ID | Slice Thickness (`mm`) | `D_PHA` (`mm`) | `D_LHA` (`mm`) | `D_RHA` (`mm`) | Bifurcation Angle |
|---|---|---|---|---|---|---|
| Patient 1 | `BDMAP_00001088` | `0.625` | `3.91` | `3.75` | `2.23` | `100.1°` |
| Patient 2 | `BDMAP_00001112` | `0.700` | `4.50` | `2.08` | `3.52` | `124.2°` |
| Patient 3 | `BDMAP_00001257` | `0.500` | `4.50` | `3.69` | `2.00` | `62.9°` |

## Key Hemodynamic Results (`patient_specific_cfd_results.csv`)

All simulations reuse the exact Hermite-Regularized D3Q19 GPU-LBM kernels and Implicit-Robin 0D Windkessel/HABR circuit from [`cfd_3d0d/`](../cfd_3d0d/) (`dx = 0.115 mm`, `nu_lu = 0.0014`; plus `dx = 0.095 mm` grid-refinement check on Patient 1):

| Model / Case | `+ Remifentanil` (`ΔQ_LHA`) | `+ Remifentanil + NE (T2)` (`ΔQ_LHA`) | `+ SYS-only Control` (`ΔQ_LHA`) |
|---|---|---|---|
| Idealized Bifurcation | `-19.9%` | `-23.1%` | `+11.3%` |
| Patient 1 (`BDMAP_00001088`) | `-19.7%` (fine `-19.7%`) | `-23.8%` | `+12.4%` |
| Patient 2 (`BDMAP_00001112`) | `-19.1%` | `-21.5%` | `+9.4%` |
| Patient 3 (`BDMAP_00001257`) | `-18.9%` | `-23.1%` | `+11.4%` |

- Max mass conservation error across all 13 runs: `0.390%` (`< 0.5%`).
- Peak Mach number: `0.184` (`< 0.25`).
- Grid independence (`dx = 0.095` vs `0.115 mm` on Patient 1): `103.98` vs `104.02 mL/min` (`0.04%` difference).

## Contents

- `01_screen_and_segment_cta.py`: Arterial-phase CTA screening and Couinaud-guided vessel tracing.
- `02_reconstruct_patient_trees.py`: FWHM partial-volume diameter calibration, Taubin-smoothed STL reconstruction, and exact smooth `S = 0.50` LHA area compression.
- `03_run_patient_specific_3d0d.py` & `03b_run_patient_3d0d_with_vel.py`: Dual-GPU coupled 3D-0D pulsatile CFD solver (with peak-systolic 3D velocity export).
- `04_render_vtk_cfd.py`: ParaView/VTK (PyVista) 3D TAWSS surface + translucent 3D streamline renderer and Figure S3 composite generator.
- `*_tree.npz` & `*_S50.stl`: Reconstructed 3D arterial centerlines and surface meshes (allow direct CFD reproduction without downloading raw CTAs).
- `paraview_exports/*.vtp`: ParaView-ready 3D wall `TAWSS_Pa` surfaces (`.vti` peak-systolic 3D velocity grids are regenerated locally by running `03b_run_patient_3d0d_with_vel.py` + `04_render_vtk_cfd.py`).
- `fig_S3_patient_specific_cta_cfd.{png,pdf}`: Publication-ready composite Figure S3.
