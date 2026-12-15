# Multigrain data generation

This repository contains the inputs, workflow, and scalar results of micromagnetic simulations for an 80 nm cube with eight grains. The workflow uses `tommos` to compute descending hysteresis branches on the same ten fixed microstructures for each of 12,012 sets of intrinsic material parameters. The result tables contain one row per material point, with properties derived from the ensemble-mean curve.

## Data files

### Multigrain results

Each export contains the same 12,012 material points. Join rows across files using `sample_id`.

- **Fused export** · [multigrain_cube_80nm_8grains_h2_fused_original_fixed5T.csv](multigrain_cube_80nm_8grains_h2_fused_original_fixed5T.csv)

  Start here for a complete table of scalar results. It combines 9,579 unchanged rows from the original sweep with results from the fixed ±5 T rerun for the other 2,433 material points.

- **Original export** · [multigrain_cube_80nm_8grains_h2.csv](multigrain_cube_80nm_8grains_h2.csv)

  Results from the anisotropy-scaled sweep. The export contains all three results for 11,957 points and blank result fields for 55 points.

- **Curated export** · [curated_0.95_multigrain_cube_80nm_8grains_h2.csv](curated_0.95_multigrain_cube_80nm_8grains_h2.csv)

  Keeps every intrinsic input and masks `Hc`, `Mr`, and `BHmax` for the 2,433 points below the polarization threshold.

### Source data and simulation inputs

- **BSW source** · [single_grain_cube_50nm_aligned.csv](intrinsic_parmater_samples/single_grain_cube_50nm_aligned.csv)

  Contains 12,012 simulations of a 50 nm single-grain cube with the field and easy axis aligned. The multigrain workflow takes `Ms`, `A`, and `K1` from this file. The `D`, `Hc`, `Mr`, and `BHmax` columns describe the single-grain simulations. The checked-in file matches the [pinned BSW source](https://github.com/MaMMoS-project/BSW_data_generation/blob/bca62a9d4dcc38cb5915fae47468e5f7204a54c7/single_grain_cube_50nm_aligned.csv).

- **Intrinsic manifest** · [bsw_intrinsic_manifest.csv](intrinsic_parmater_samples/bsw_intrinsic_manifest.csv)

  Contains 12,012 sets of solver inputs in SI units, characteristic lengths, and mesh-scale flags. The one-based `source_index` forms the `bsw_000001`-style `sample_id`. Preserve the source row order when rebuilding the manifest. `source_filepath` records the upstream YAML path for each row.

### Fixed-field rerun selections

The selection uses the maximum ensemble polarization relative to saturation, $r_J=\max_B J_{\mathrm{mean}}(B)/J_s$, on the original descending branch. Evaluating $r_J$ after the rerun requires the rerun curves.

- **Rerun candidates** · [bsw_rj_below_0p95_sample_ids.csv](intrinsic_parmater_samples/bsw_rj_below_0p95_sample_ids.csv)

  Lists all 2,433 material points with $r_J<0.95$, including the 55 with missing original summaries. It records the original polarization ratio, diagnostic group, and analysis status for each ID. The curated export masks these rows. To extract just the fixed ±5 T results, keep the rows in the fused export whose `sample_id` appears in this list.

- **Fixed-field pilot** · [bsw_rj_below_0p95_pilot56.csv](intrinsic_parmater_samples/bsw_rj_below_0p95_pilot56.csv)

  Selects 56 points across four diagnostic groups of 14, with evenly spaced ranks by original polarization ratio within each group. The groups cover missing summaries, negative external remanence, negative internal remanence only, and the remaining points below the threshold.

### CSV formats

The multigrain exports use MaMMoS CSV v3. Use `mammos_entity.from_csv(...)` or skip the eight metadata lines before the header with a generic CSV reader. Blank result fields represent missing or masked values. The BSW source uses MaMMoS CSV v2. The manifest and the two selection files are plain CSVs with the header on the first line.

## Model and quantities

### Material parameters

Each material point uses the same `Ms`, `A`, and `K1` values across its eight grains.

- **Saturation magnetization** · `Ms` in A/m
- **Exchange stiffness** · `A` in J/m
- **Uniaxial anisotropy constant** · `K1` in J/m³
- **Saturation polarization** · `Js_T` in T, with $J_s=\mu_0 M_s$

### Reported properties

- **External coercive field** · `Hc` in A/m

  Magnitude of the external field at zero mean polarization.

- **Remanent magnetization** · `Mr` in A/m

  Signed magnetization at zero applied field.

- **Maximum energy product** · `BHmax` in J/m³

  Maximum of $-HB$ on the second-quadrant, piecewise-linear internal $B(H)$ curve. The analysis applies the scalar correction $H_{\mathrm{int}}=H_{\mathrm{ext}}-J_\parallel/(3\mu_0)$.

### Field sweeps and ensemble analysis

- **Field setup** · `isotrop.p2`

  The runner starts from uniform magnetization along $+z$ and applies the field along `[0, 0.01745, 0.99984]`. It records the sweep and minimizer settings in this file.

- **Anisotropy-scaled sweep**

  The original protocol spans $+1.5$ to $-1.5$ times the anisotropy-field scale $\mu_0 H_K=2K_1/M_s$ in 400 intervals.

- **Fixed-field sweep**

  The rerun goes from $+5$ to $-5$ T in steps of $-0.005$ T, giving 2,001 field points.

- **Curve inputs** · `isotrop.mh`

  The analysis treats the first two columns as applied field $\mu_0 H_{\mathrm{ext}}$ and parallel polarization $J_\parallel$, both in tesla.

- **Ensemble statistics** · `ensemble_curve.csv`

  The analysis averages duplicate field entries and linearly interpolates the structure curves onto the overlapping portion of the first structure's field grid. It computes the scalar results from the mean curve. `B_ext_T` is the applied field in tesla, and `J_std_T` is the population standard deviation of polarization across structures at that field.

## Structures and scripts

The reference meshes and the scripts for simulation, analysis, and export live in [evaluate_materials/](evaluate_materials/).

### Reference structures and input preparation

- **Fixed H2 structures** · [base_structures_h2/](evaluate_materials/base_structures_h2/)

  Each of the ten reference structures contains a mesh and a grain template. In [structure_01/](evaluate_materials/base_structures_h2/structure_01/), [isotrop.npz](evaluate_materials/base_structures_h2/structure_01/isotrop.npz) holds the mesh nodes (`knt`) and element data (`ijk`), and [isotrop.krn](evaluate_materials/base_structures_h2/structure_01/isotrop.krn) holds the fixed easy axes and template material values. The runner keeps the orientations and replaces `K1`, `Js`, and `A` for each material point. The cube extent and number of grains are recorded in [metadata.txt](evaluate_materials/base_structures_h2/metadata.txt).

- **Structure generator** · [generate_structures.py](evaluate_materials/generate_structures.py)

  Generates meshes and easy axes with Tommos and Neper and writes them into the tracked structure directory. The defaults use geometry IDs 124–133 and easy-axis seeds 1001–1010 with a tolerance of 0.05. Rebuilding the exact reference meshes also requires the Tommos and Neper versions and the H2 meshing settings used for the campaign.

- **Intrinsic sample scripts** · [intrinsic_parmater_samples/](intrinsic_parmater_samples/)

  - [prepare_bsw_manifest.py](intrinsic_parmater_samples/prepare_bsw_manifest.py) converts the BSW source table into solver inputs.
  - [select_bsw_samples.py](intrinsic_parmater_samples/select_bsw_samples.py) selects a reproducible subset from the manifest.
  - [prepare_soft_magnet_rerun_selection.py](intrinsic_parmater_samples/prepare_soft_magnet_rerun_selection.py) rebuilds the rerun selection from the curated export, manifest, original curves, and quality audit.
  - [plot_intrinsic_parameter_histograms.py](intrinsic_parmater_samples/plot_intrinsic_parameter_histograms.py) plots the distributions of the intrinsic parameters.

### Simulation and export

- **Material-point runner** · [run_bsw_material_point.py](evaluate_materials/run_bsw_material_point.py)

  Prepares the inputs for one material point and runs its ensemble of fixed structures.

- **Slurm jobs** · [slurm/](evaluate_materials/slurm/)

  These scripts are the reference entry points for the production simulations. Each GPU task processes the fixed structures for one material point sequentially on the MPSD cluster and writes the outputs used for aggregation and fusion.

  - [submit_bsw_array_mpsd.sh](evaluate_materials/slurm/submit_bsw_array_mpsd.sh) submits the anisotropy-scaled array using [run_bsw_array_mpsd.slurm](evaluate_materials/slurm/run_bsw_array_mpsd.slurm).
  - [run_bsw_soft_magnets_fixed5T_array_mpsd.slurm](evaluate_materials/slurm/run_bsw_soft_magnets_fixed5T_array_mpsd.slurm) runs the fixed ±5 T protocol.

- **Curve analysis** · [analyze_bsw_material_point.py](evaluate_materials/analyze_bsw_material_point.py)

  Calculates the mean curve, the spread across structures, and the scalar properties for one material point.

- **Campaign summary** · [aggregate_bsw_summaries.py](evaluate_materials/aggregate_bsw_summaries.py)

  Collects the per-point summary rows in selection order.

- **MaMMoS export** · [export_multigrain_mammos_summary.py](evaluate_materials/export_multigrain_mammos_summary.py)

  Writes a compact MaMMoS CSV in manifest order.

### Notebooks

- **Dataset viewer** · [view_data.ipynb](view_data.ipynb)

  Explores the committed result tables. The polarization-audit cells also read the original run files and the sample ID lists under `analyse/full_campaign_quality/`.

- **Hysteresis viewer** · [view_hysteresis.ipynb](view_hysteresis.ipynb)

  Reads the individual structure curves and plots the ensemble for a selected material point.

Run the notebooks from the repository root with `numpy` and `matplotlib`. The dataset viewer also uses `mammos-entity`. Both notebooks look for original run files under `outputs/bsw_full12012_h2_tom/`.

### Earlier evaluation workflow

- **Parameter corridor** · [K1MsAx_space/](evaluate_materials/K1MsAx_space/)

  Contains the sampled points and plotting script for the separate $K_1$–$J_s$ corridor study.

- **Evaluation driver** · [evaluate_properties.py](evaluate_materials/evaluate_properties.py)

  Runs the earlier evaluation and analysis for a material point. The BSW campaign uses the material-point runner described above.

## Reproduction guide

### Clone the `multigrain_data_generation` repository

```bash
mkdir multigrain_reproduction
cd multigrain_reproduction
git clone https://github.com/MaMMoS-project/multigrain_data_generation.git
```

### Clone the `tommos` version used for the data production

```bash
git clone --no-checkout https://github.com/MaMMoS-project/tommos.git
git -C tommos checkout --detach ef4c0cef6e2aac2a26bad53624290bc32654f153
```

### Install `tommos` for cuda

```bash
cd tommos
pixi install -e cuda
```

### Check the inputs locally

From the repository root, use Python 3.12 and its standard library to rebuild the manifest and prepare one structure. The dry run writes the solver inputs and metadata without launching the solver.

```bash
pilot_dir="runs/pilot50"
python3 intrinsic_parmater_samples/prepare_bsw_manifest.py \
  --output "$pilot_dir/manifest.csv"
cmp intrinsic_parmater_samples/bsw_intrinsic_manifest.csv "$pilot_dir/manifest.csv"
python3 intrinsic_parmater_samples/select_bsw_samples.py \
  --manifest "$pilot_dir/manifest.csv" --count 50 --policy all \
  --seed multigrain-bsw-v1 --output "$pilot_dir/bsw_selection.csv"
python3 evaluate_materials/run_bsw_material_point.py \
  --sample-id bsw_008116 --manifest "$pilot_dir/manifest.csv" \
  --max-structures 1 --dry-run --output-root "$pilot_dir/dry-run"
```

Expect 12,012 manifest rows, a matching committed manifest, and 50 selected IDs starting with `bsw_008116`. The dry run produces `isotrop.npz` as a mesh link, `isotrop.krn`, and `isotrop.p2` under `runs/pilot50/dry-run/bsw_008116/structure_01/`.

The selector ranks IDs by a seeded SHA-256 digest. The manifest records the exchange length $\sqrt{2A/(\mu_0M_s^2)}$ and the anisotropy length $\sqrt{A/K_1}$. All points pass the 1 nm diagnostic, and 3,194 pass the default 2 nm diagnostic. `--policy mesh-scale` restricts the selection to points that pass the second flag. Establish mesh convergence on representative material points before using the flag as a production criterion.

The [Pixi configuration](pixi.toml) targets macOS ARM64 and Linux x86-64. The [lockfile](pixi.lock) was generated with Pixi 0.84.2. Install the locked dependencies and run the workflow unit tests from the repository root.

```bash
pixi install --locked
pixi run --locked python -m unittest discover -s tests -v
```

### Prepare Tommos on MPSD

The Slurm scripts use the `cuda` environment in a separate Tommos checkout. For a fresh setup, clone the solver revision pinned in [pixi.toml](pixi.toml) from the workflow directory on the login node.

```bash
workflow_repo="$(pwd)"
export SOLVER_REPO="$(dirname "$workflow_repo")/tommos-ef4c0ce"
git clone --no-checkout https://github.com/MaMMoS-project/tommos.git "$SOLVER_REPO" &&
  git -C "$SOLVER_REPO" checkout --detach ef4c0cef6e2aac2a26bad53624290bc32654f153
```

The pinned solver workspace includes macOS targets in its shared Pixi solve group. Apply this one-time patch in the fresh solver checkout to restrict the solve to Linux x86-64 and Python 3.12 and remove the macOS example tasks.

```bash
git -C "$SOLVER_REPO" apply <<'PATCH'
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -46,6 +46,9 @@
 [tool.pixi.workspace]
 channels = ["conda-forge"]
-platforms = ["linux-64", "osx-arm64", "osx-64"]
+platforms = ["linux-64"]
+
+[tool.pixi.dependencies]
+python = "3.12.*"

 [tool.pixi.pypi-dependencies]
 tommos = { path = ".", editable = true }
@@ -57,9 +60,3 @@
-[tool.pixi.target.osx-arm64.tasks]
-sample = { cmd = "cd samples && ./run_cube.sh --cpu-spmv-backend scipy --no-cpp-mkl" }
-
-[tool.pixi.target.osx-64.tasks]
-sample = { cmd = "cd samples && ./run_cube.sh --cpu-spmv-backend scipy --no-cpp-mkl" }
-
 [tool.pixi.feature.test.pypi-dependencies]
 pytest = "*"

PATCH
```

The install and dry run require only a CPU. Use an interactive CPU allocation if the native build needs more resources than the login node provides under the [MPSD HPC guidelines](https://computational-science.mpsd.mpg.de/docs/mpsd-hpc.html#interactive-use-of-hpc-nodes).

```bash
(
  cd "$SOLVER_REPO" &&
  CMAKE_BUILD_PARALLEL_LEVEL=2 UV_CONCURRENT_BUILDS=1 \
    pixi install -e cuda --concurrent-solves 1 --concurrent-downloads 2 &&
  pixi run --locked -e cuda python --version
)
```

The first install creates the solver checkout's own `pixi.lock`. Keep it with the campaign metadata. For subsequent installations of the same workspace, use `pixi install --locked -e cuda`. The interpreter at `$SOLVER_REPO/.pixi/envs/cuda/bin/python` can also run the input preparation and dry-run commands above.

### Run the anisotropy-scaled pilot on Slurm

Submit from the MPSD login node, with `SOLVER_REPO` pointing to the configured Tommos checkout. The job runs `nvidia-smi` and the solver on its allocated GPU node. The scripts request one V100 GPU, four CPUs, and 64 GB of host memory per task. Adapt the partition, wall time, and concurrency to the available allocation.

Run the following from the workflow repository root after preparing the local pilot selection on the shared filesystem.

```bash
workflow_repo="$(pwd)"
pilot_dir="$workflow_repo/runs/pilot50"

ARRAY_SPEC='1-50%2' \
  SELECTION_FILE="$pilot_dir/bsw_selection.csv" \
  RUNS_ROOT="$pilot_dir/scaled" \
  LOG_DIR="$pilot_dir/logs" \
  ./evaluate_materials/slurm/submit_bsw_array_mpsd.sh
```

Array task numbers are one-based selection row numbers, excluding the header. Each task reads the ID from the first column and loads its material parameters from the committed manifest. Use a fresh `RUNS_ROOT` for each change of field protocol, solver, or mesh. The batch scripts pass `--resume`, which treats an existing `isotrop.mh` as sufficient to reuse the structure result.

### Run the fixed-field pilot

Use the same workflow and solver paths. The fixed-field script defaults to the solver's `.pixi/envs/cuda/bin/python` and accepts `PYTHON_BIN` as an override. The following selection contains the 56 pilot IDs. To run all 2,433 candidates, point `SELECTION_FILE` to the full candidate list and submit array ranges that cover its rows within the cluster's limits.

```bash
WORKFLOW_REPO="$workflow_repo" \
  SELECTION_FILE="$workflow_repo/intrinsic_parmater_samples/bsw_rj_below_0p95_pilot56.csv" \
  RUNS_ROOT="$pilot_dir/fixed5T" \
  sbatch --array=1-56%2 evaluate_materials/slurm/run_bsw_soft_magnets_fixed5T_array_mpsd.slurm
```

### Read and aggregate outputs

Each completed task writes the following under `RUNS_ROOT/<sample_id>/`.

| Output | Contents |
| --- | --- |
| `structure_*/hyst_isotrop/isotrop.mh` | Descending field and polarization history for each structure. The batch runner disables VTU snapshots. |
| `ensemble_curve.csv` | Applied field, ensemble-mean polarization, standard deviation, and number of structures at each point. |
| `summary.csv` | One row with the intrinsic parameters, external and internal scalar properties, and run identifiers. |
| `run_metadata.json` and `analysis_metadata.json` | Run and analysis inputs, field sweep, structure list, commit identifiers when available, and analysis conventions. |
| `gpu_samples.csv`, `*_time.txt`, and `structure_*/solver.log` | GPU monitoring, timing, and per-structure solver logs. |

After all tasks in the anisotropy-scaled pilot have finished, collect the summaries in selection order.

```bash
python3 evaluate_materials/aggregate_bsw_summaries.py \
  --runs-root "$pilot_dir/scaled" --selection "$pilot_dir/bsw_selection.csv" \
  --output "$pilot_dir/scaled_summary.csv"
```

Check the exit status and the accompanying `scaled_summary_missing.txt`. An incomplete run may leave a partial CSV even when the command exits with an error.

For a MaMMoS v3 export, run [the exporter](evaluate_materials/export_multigrain_mammos_summary.py) with `numpy` and `mammos-entity` installed. Set `--runs-root` to the per-point run directory, `--output` to the destination CSV, and `--manifest` to the full intrinsic manifest or a pilot selection that contains the intrinsic columns. The exporter reads `summary.csv` for each ID and leaves result fields blank where a summary is missing.

## Campaign provenance

The candidate list identifies the curated mask and the rows replaced in the fused export. Recalculating that mask from the simulation output requires the original `ensemble_curve.csv` file or all ten `isotrop.mh` files per material point. The [rerun selection script](intrinsic_parmater_samples/prepare_soft_magnet_rerun_selection.py) reads the curated table, the manifest, the original curves, and `full_campaign_material_point_audit.csv` to rebuild the diagnostic groups and the pilot. The run files and audit are campaign outputs stored outside the tracked files.

Rebuilding the fused export also requires the fixed-field summaries. Join by `sample_id`, keep the original result triplet for IDs outside the rerun list, and use the fixed-field triplet for the listed IDs.

Archive the workflow and solver commits and lockfiles, the exact selection and mesh files, GPU and driver versions, and the raw curves with any new campaign. Repeat a representative subset to check field coverage, mesh convergence, and agreement of the scalar results within stated numerical tolerances.

Cite the [multigrain data snapshot at 40d1cb0](https://github.com/MaMMoS-project/multigrain_data_generation/tree/40d1cb0efdfbd0cbaeef32b448cf7ebbbea4eebe) when reusing these tables and the pinned BSW source above when reusing the intrinsic inputs. The repository includes an [MIT license](LICENSE).
