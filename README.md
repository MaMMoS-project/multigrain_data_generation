# Multigrain data generation

This repository contains the fixed multigrain structures, intrinsic material samples, evaluation workflow, and local
presentation used to prepare a reproducible `tommos` data-generation campaign.

## BSW intrinsic samples

The source dataset is stored at
`intrinsic_parmater_samples/single_grain_cube_50nm_aligned.csv`. Create a simulation-ready manifest with:

```bash
python intrinsic_parmater_samples/prepare_bsw_manifest.py
```

The generated `bsw_intrinsic_manifest.csv` contains stable sample IDs, the original `Ms`, `A`, and `K1` values,
`Js = mu0 * Ms`, exchange and anisotropy length scales, and resolution annotations. The manifest retains every valid
intrinsic triplet. In particular, the mesh-scale annotation is diagnostic and does not select or reject samples.

The production sample-selection rule must be chosen only after validating the multigrain mesh resolution.

## Installation workflow

The following workflow is aimed to use on the MPSD HPC. We cannot guarantee that, due to possibly different software and hardware, that the same workflow functions on other HPC's.

### Clone `tommos`

```bash
mkdir multigrain_data_production
cd multigrain_data_production
git clone https://github.com/MaMMoS-project/tommos.git
```

### Use the following `tommos` commit

```bash
git -C tommos checkout --detach ef4c0cef6e2aac2a26bad53624290bc32654f153
```

### Clone `multigrain_data_generation`

```bash
git clone https://github.com/MaMMoS-project/multigrain_data_generation.git
```

At this point your directory structure should look as follows: 

```plain text
multigrain_data_production/
├── multigrain_data_generation/
│   ├── evaluate_materials/
│   ├── intrinsic_parmater_samples/
│   ├── tommos_historic_pixi/
│   │   ├── pixi.lock
│   │   └── pyproject.toml
│   ├── pixi.lock
│   └── pixi.toml
└── tommos/
    ├── src/
    └── pyproject.toml
```

### Copy the historic `pixi.lock` file from `multigrain_data_production` to `tommos`

```
cd tommos
cp ../multigrain_data_generation/tommos_historic_pixi/pixi.lock .
```

### Install `tommos` for cuda

```bash
export PIXI_FROZEN=true
pixi install -e cuda
```

## Pilot simulation workflow

Before running the pilot simulation, complete the installation workflow exactly as described above. Continue in the same terminal session from the tommos directory.

The pilot simulation evaluates a single material point (bsw_008116) across all ten reference microstructures using one GPU. It provides a first test of the complete simulation workflow, including the calculation of the ensemble-averaged hysteresis curve and the resulting extrinsic magnetic properties.

### Choose a material point

```bash
workflow="$PWD/../multigrain_data_generation"

pixi run -e cuda python \
  "$workflow/intrinsic_parmater_samples/select_bsw_samples.py" \
  --count 1 --policy all
```

### Run the simulation

```bash
SOLVER_REPO="$PWD" \
RUNS_ROOT="$PWD/../multigrain_runs/pilot1" \
sbatch --array=1 "$workflow/evaluate_materials/slurm/run_bsw_array_mpsd.slurm"
```




### old

The production path is deliberately separate from the copied legacy scripts:

1. Create the complete manifest as shown above.
2. Create an explicit deterministic selection. For example, a 50-point pilot drawn from all valid BSW intrinsic
   triplets is prepared with:

   ```bash
   python intrinsic_parmater_samples/select_bsw_samples.py --count 50 --policy all
   ```

   Use `--policy mesh-scale` only when the stricter manifest resolution flag is scientifically intended. The selected
   rows are ranked by a seeded SHA-256 digest, making the subset reproducible across machines.
3. From the `mumag_matrixfree2` solver checkout on the MPSD HPC, submit an explicit Slurm array. Assuming the solver
   and workflow repositories are siblings:

   ```bash
   SELECTION_FILE="$PWD/../multigrain_data_generation/intrinsic_parmater_samples/bsw_selection.csv" \
     sbatch --array=1-50%4 \
     "$PWD/../multigrain_data_generation/evaluate_materials/slurm/run_bsw_array_mpsd.slurm"
   ```

   Each array task uses one GPU and runs all fixed structures sequentially for one material point. The concurrency cap
   in the example is four and must be adapted to the available allocation and cluster policy.
4. After every array task has finished, aggregate the isolated material-point summaries:

   ```bash
   pixi run -e cuda python \
     ../multigrain_data_generation/evaluate_materials/aggregate_bsw_summaries.py \
     --runs-root ../multigrain_runs/bsw_selection \
     --selection ../multigrain_data_generation/intrinsic_parmater_samples/bsw_selection.csv \
     --output ../multigrain_runs/bsw_selection_summary.csv
   ```

The material-point runner disables VTU snapshots and the analyzer writes no plots. Per-structure MH curves, the
ensemble mean and standard deviation, scalar properties, solver provenance, timings, and GPU samples remain available.

## Scientific validation gates

The current production runner makes two inherited workflow conventions explicit but configurable:

- Without explicit field arguments, the descending sweep spans `+1.5` to `-1.5` times the anisotropy field using 400
  intervals.
- Internal-field properties use an effective demagnetization factor of `1/3`. `BHmax` is the maximum `-H*B` value on
  the second-quadrant, piecewise-linear internal `B(H)` curve.

These conventions and the mesh-resolution policy must be validated on representative material points before creating
the final 10,000-point selection or submitting a large production array.
