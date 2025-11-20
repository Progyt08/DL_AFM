DL_AFM — Deep Learning Models for AFM Image Acquisition
=======================================================

Author: Fernando Londoño Palacio (Universidad EAFIT, 2025)  
Project type: AFM (Atomic Force Microscopy) image restoration with deep learning and physics-informed models.  

This repository contains all the code used to implement and analyze deep learning models that restore
high-quality AFM images from fast, degraded scans on a **conventional tip-scanning AFM**.

The project combines:

- **Explicit instrument characterization**: ESF/LSF/PSF and MTF vs. scan speed on a Nanosurf BT01015
  calibration grid.
- **Deep-learning models**: several U-Net–based architectures (SmallUNet, ResUNet variants) including
  a **physics-informed ResUNet (PhysicsUNet)** that enforces consistency with the measured PSF/MTF.
- **Systematic evaluation**: classical image metrics (MSE, PSNR, SSIM, LPIPS) and metrological analysis
  (step-edge profiles, ringing artifacts, resolution loss).

The intent of this README is to serve as a complete, self-contained guide to the repository: structure,
notebooks, scripts, required data, and typical workflows.

------------------------------------------------------------
1. High-level goals and pipeline
------------------------------------------------------------

**Goal.**  
Quantify and push the limits of AFM imaging speed by answering:  
> “How much can we accelerate tip-scanning AFM if we later restore the images with deep learning,
> while **preserving metrological fidelity**?”

To answer this, the project follows four main stages:

1. **AFM calibration (optics-like characterization)**
   - Acquire AFM images of a step-height calibration grid (Nanosurf BT01015) at multiple line times
     (e.g. 52, 200, 500, 800, 1000, 1400, 1800, 2500, 3500 ms/line).
   - Align all scans to a slow reference (3500 ms/line).
   - Extract ESF (Edge Spread Function) and LSF (Line Spread Function) per speed and estimate an
     effective 1D PSF and MTF along the fast-scan direction.

2. **Dataset construction (paired AFM patches)**
   - Starting from large AFM images (e.g. 2048×2048) acquired at slow (reference) and fast (degraded)
     scan speeds on the same region.
   - Align fast vs. slow images, normalize heights and extract many paired patches of 256×256 pixels.
   - Compute SSIM between each fast–slow pair and build **TOPN** subsets (TOP100, TOP200, …) and a
     final **ALL581** dataset of 581 valid pairs.

3. **Model training (U-Net family)**
   - Implement and train several models:
     - **SmallUNet** — compact U-Net baseline.
     - **ResUNet** — U-Net with residual blocks and GroupNorm.
     - **ResUNetDrop** — ResUNet with spatial dropout in encoder/decoder.
     - **ResUNetDropExp** — ResUNet with expanded bottleneck and depth-dependent dropout
       (“exponential dropout”).
     - **PhysicsUNet** — ResUNet with a physics-informed loss: PSF ⊗ PRED ≈ fast scan, optionally
       combined with MTF-based spectral consistency.
   - Loss functions combine SSIM/LPIPS with edge and frequency losses (Sobel, Laplacian pyramid,
     Fourier multiband, phase term).

4. **Evaluation and analysis**
   - Evaluate models on a fixed test split using MSE, PSNR, SSIM, LPIPS.
   - Generate triptych images (LOW | PRED | HIGH) and profile plots through step edges.
   - Compare models and datasets globally using CSV/JSON summaries, analysis scripts and notebooks.


------------------------------------------------------------
2. Repository layout
------------------------------------------------------------

The repository root (inside `DL_AFM-main/`) contains:

- `.gitignore`  
  Standard Git ignore file (cache, Python artifacts, etc.).

- **Core notebooks**
  - `AFM_MTF_LSF_ESF_ScanSpeed_Diagnostics_FIXED2.ipynb`
  - `AFM_OpticsPack_PSF_MTF_PSD_V2.ipynb`
  - `Preprocessing.ipynb`
  - `Main.ipynb`
  - `Main-main.ipynb`
  - `metrics_vis.ipynb`

- **Training scripts**
  - `train_topn_fix5_splitscsv.py`
  - `train_topn_fix6_resunet_splitscsv.py`
  - `train_topn_fix7_resunet_dropout_splits.py`
  - `train_topn_fix8_resunet_dropout_gaussi.py`
  - `train_topn_fix9_resunet_perceptual_splitscsv.py`
  - `train_topn_fix10_resunet_perceptual_splistscsv.py`
  - `train_topn_fix10v2_0_resunet_perceptual_splitscsv.py`
  - `train_topn_fix10v3_resunet_perceptual_splitscsv.py`
  - `train_topn_fix11_resunet_perceptual_splitscsv.py`
  - `train_topn_fixPhysics_resunet_perceptual_splitscsv.py`

- **Evaluation / analysis scripts**
  - `eval_all_models_fixedtest_fix2.py`
  - `evaluate_on_fixed_test_fix2.py`
  - `compare_all_test_metrics_fix1.py`
  - `analyze_models_fix1.py`
  - `comparar_entrenamientos.py`
  - `comparar_metrics.py`

- **Utility script**
  - `Imagenes.py` — cropping and stitching figures (triptychs, panels).

- **Data & results folders**
  - `scans/` — calibration AFM grids at different line times  
    (`52 ms.csv`, `200 ms.csv`, `500 ms.csv`, `800 ms.csv`, `1000 ms.csv`,
     `1400 ms.csv`, `1800 ms.csv`, `2500 ms.csv`, `3500 ms.csv`).
  - `runs/` — training / tuning / evaluation outputs.  
    Includes, for example:
    - `runs/autotune_B10_fix3/…`
    - `runs/autotune_B10_fix4/…`
    - `runs/train_TOPN_fix*/…` (created after running training scripts)
    - `runs/eval_fixedtest/…` (created after running evaluation scripts)
    - `runs/analysis_models/…` (created by analysis scripts).

> **Note:** Patch datasets such as `patches_256_TOPN_581_NORM/` are not committed by default.
> They are generated locally through `Preprocessing.ipynb` and stored wherever you choose
> on disk (usually next to this repository).


------------------------------------------------------------
3. Notebooks — detailed description
------------------------------------------------------------

3.1. AFM_MTF_LSF_ESF_ScanSpeed_Diagnostics_FIXED2.ipynb
-------------------------------------------------------

**Purpose:**  
Characterize how AFM image quality degrades with scan speed using a step-height grid
(Nanosurf BT01015).

**Main steps:**

1. **Load calibration scans**
   - Reads CSV files from `scans/` corresponding to different line times.
   - Each CSV provides AFM height data (z-values) over the grid.

2. **Registration to reference**
   - Uses the 3500 ms/line scan as “ground truth” reference.
   - Aligns each faster scan to this reference via FFT-based phase correlation.
   - Crops all scans to a common ROI where data is valid for every speed.

3. **ESF and LSF extraction**
   - Locates the main step edge in the ROI.
   - Computes ESF by averaging across a stripe orthogonal to the edge.
   - Differentiates ESF to obtain LSF.
   - Repeats for each speed to visualize ESF broadening and LSF widening
     as scan speed increases.

4. **PSF and MTF estimation**
   - Interprets LSF as a 1D slice of the PSF along the fast-scan direction.
   - Computes Fourier transform to obtain an MTF-like characterization of the
     system for each speed.
   - Optionally exports a representative PSF array to be used in PhysicsUNet training.

**Outputs:**  
Figures and arrays describing ESF/LSF/PSF/MTF vs. scan speed, directly supporting
the calibration part of the report.


3.2. AFM_OpticsPack_PSF_MTF_PSD_V2.ipynb
----------------------------------------

**Purpose:**  
Additional “optics pack” notebook to deepen the analysis of PSF/MTF/PSD.

**Typical contents:**

- Construction and visualization of 2D PSF from 1D assumptions.
- MTF and PSD curves for various speeds.
- Intuition about how high frequencies are suppressed and how noise behaves
  as speed increases.

**Outputs:**  
Frequency-domain plots and diagnostic figures useful for interpreting the AFM system
as a speed-dependent low-pass filter with noise.


3.3. Preprocessing.ipynb
------------------------

**Purpose:**  
Build the paired AFM patch datasets (fast vs. slow) that all training scripts use.

**Main steps:**

1. **Load raw AFM images**
   - Reads large AFM images (e.g. 2048×2048) for the same region, acquired at
     slow reference speed and fast degraded speed.
   - Normalizes heights (e.g. per-image or per-patch normalization based on the
     slow image).

2. **Alignment (fast vs. slow)**
   - Registers the fast image to the slow reference using integer or small
     sub-pixel shifts.
   - Crops to the overlapping region to avoid NaN / padding artefacts.

3. **Patch extraction (256×256)**
   - Tiles the aligned 2048×2048 ROI into 8×8 patches of size 256×256.
   - For each tile, extracts:
     - `low`  (fast/degraded patch, input to the network).
     - `high` (slow/high-quality patch, training target).

4. **Data cleaning and SSIM computation**
   - Filters out patches with missing data, extreme noise, or inconsistent
     coverage.
   - Computes SSIM between each `low` and `high` patch.

5. **TOPN subsets and ALL581 dataset**
   - Ranks all patches by SSIM.
   - Builds subsets TOP100, TOP200, …, TOP581.
   - “ALL581” corresponds to using every valid pair.
   - Exports a dataset folder such as `patches_256_TOPN_581_NORM/` containing:
     - The patch files on disk (images or NumPy arrays).
     - A single `splits.csv` file with at least columns:

       - `pair_id`  
       - `low_patch` (relative or absolute path to the fast patch)  
       - `high_patch` (path to the slow patch)  
       - `split` (one of `train`, `eval` or `test`).

**Outputs:**  
One or more patch datasets (`patches_256_TOPN_*_NORM/`) ready to be used by
`train_topn_fix*.py` scripts.


3.4. Main.ipynb and Main-main.ipynb
-----------------------------------

**Purpose:**  
High-level “driver” notebooks to demonstrate model inference and reproduce figures.

**Typical usage:**

- Select a trained run (e.g. a folder under `runs/train_TOPN_fix*/...`).
- Load the best checkpoint (`best.pt` or `model_script.pt`).  
- Run inference on:
  - Individual patches from the test set, or
  - Larger regions by sliding-window reconstruction.
- Generate:
  - Triptych images (LOW | PRED | HIGH) in 16-bit.
  - Cross-section profiles through grid steps or features of interest.
- Export final images as PNG/TIFF suitable for LaTeX or posters.

These notebooks act as the bridge between raw model outputs and the figures
presented in the written report.


3.5. metrics_vis.ipynb
----------------------

**Purpose:**  
Interactive visualization and exploration of metrics across experiments.

**Typical usage:**

- Load CSV and JSON outputs from `runs/train_TOPN_fix*/` and `runs/eval_fixedtest/`:
  - `log.csv` (per-epoch metrics)  
  - `test_metrics.csv`  
  - `test_metrics_summary.json`
- Plot:
  - Metric evolution during training (MSE, PSNR, SSIM, LPIPS).
  - Bar or scatter plots comparing different architectures or datasets.
- Inspect correlations between:
  - Input quality (e.g. LPIPS of the low patch),
  - and learned improvement (ΔPSNR, ΔSSIM, ΔLPIPS).


------------------------------------------------------------
4. Training scripts (train_topn_fix*.py)
------------------------------------------------------------

All training scripts are **CPU-only** (they explicitly set `device = torch.device("cpu")`)
and rely on a dataset defined by:

- `--dataset`  → path to the dataset folder (e.g. `patches_256_TOPN_581_NORM`), and  
- `--split_csv` → CSV file with columns (`pair_id`, `low_patch`, `high_patch`, `split`).

Each script follows the same core structure:

1. **Dataset & DataLoader**
   - A custom `Dataset` reads `low_patch` / `high_patch` paths from `splits.csv`.
   - Patches are loaded using `imageio.v3` or NumPy, normalized to `[0, 1]`.
   - Dataloaders for `train` and `eval`/`test` splits are created with configurable
     batch size and worker count.

2. **Model definition**
   - A U-Net–style architecture is chosen (SmallUNet, ResUNet, etc.).
   - Convolutions use ReLU activations; residual blocks and GroupNorm are used in
     deeper architectures.

3. **Loss function**
   - A weighted sum of several terms, configurable from CLI:
     - **Structural/Perceptual**: SSIM, LPIPS (optional), MSE/L1.
     - **Edge**: gradient (Sobel) with Charbonnier penalty.
     - **Multi-scale**: Laplacian pyramid loss.
     - **Frequency**: Fourier-band matching and phase consistency.

4. **Training loop**
   - For each epoch:
     - Forward pass, loss computation, backward pass & optimizer step.
     - Periodic evaluation on the validation (or test) split.
   - Best model (according to validation metric) is saved as `best.pt`.
   - Last epoch weights are saved as `last.pt`.
   - A TorchScript version (`model_script.pt`) with I/O shape `1×1×256×256` may also be exported.

5. **Outputs**
   - Log files: `train_log.txt`, `log.csv`, `cfg_used.json`.
   - Checkpoints: `best.pt`, `last.pt`, `model_script.pt`.
   - Visualizations: triptych PNGs (LOW | PRED | HIGH) for train/eval/test.
   - Metric summaries: `test_metrics.csv`, `test_metrics_summary.json`.


4.1. train_topn_fix5_splitscsv.py — SmallUNet
----------------------------------------------

- **Model:** `SmallUNet`, a compact U-Net with relatively few channels and blocks.
- **Role:** Baseline architecture to measure how much performance can be obtained with a
  lightweight network.
- **Loss:** Combination of SSIM and pixel-wise losses, plus basic edge/frequency terms.


4.2. train_topn_fix6_resunet_splitscsv.py — ResUNet
---------------------------------------------------

- **Model:** `ResUNet`, a deeper U-Net with residual blocks and GroupNorm.
- **Role:** Stronger baseline that typically improves PSNR/SSIM over SmallUNet.
- **Loss:** Similar structure, tuned for this architecture.


4.3. train_topn_fix7_resunet_dropout_splits.py — ResUNetDrop
------------------------------------------------------------

- **Model:** ResUNet with **spatial dropout** added to encoder and decoder blocks.
- **Idea:** Introduce regularization to improve generalization and robustness against
  noise and slight misalignment between patches.
- **Parameters:** Dropout probabilities are configurable per stage.


4.4. train_topn_fix8_resunet_dropout_gaussi.py — ResUNetDropExp
----------------------------------------------------------------

- **Model:** ResUNet with:
  - Expanded bottleneck (more channels or blocks in the deepest level).
  - Depth-dependent (often increasing) dropout, sometimes referred to as
    “exponential dropout”.

- **Role:** Explore the interplay between capacity and regularization to avoid
  overfitting while still recovering fine details.


4.5. train_topn_fix9/10/10v2_0/10v3/11_resunet_perceptual_splitscsv.py
----------------------------------------------------------------------

These scripts extend ResUNet with **more aggressive perceptual/frequency losses**.

Common features:

- **Loss components (configurable):**
  - SSIM loss.
  - LPIPS (if installed; otherwise disabled automatically).
  - Optional MSE/L1 (can be down-weighted or turned off).
  - Gradient (Sobel) with Charbonnier penalty.
  - Laplacian pyramid (multi-scale) loss.
  - Fourier multiband loss (match energy in certain frequency bands).
  - Phase consistency term (cosine distance between complex FFTs).

- **Role of each variant:**
  - `fix9`: first perceptual/frequency mix.
  - `fix10` / `fix10v2_0` / `fix10v3`: tuning of loss weights, bottleneck depth,
    and dropout strategies to obtain better trade-offs between detail recovery
    and artefact suppression.
  - `fix11`: further refinements or ablations (depending on current experiment setup).

These runs are essential for understanding when pure perceptual optimization starts
to introduce **ringing** or unrealistic edges, compared with more conservative models.


4.6. train_topn_fixPhysics_resunet_perceptual_splitscsv.py — PhysicsUNet
-------------------------------------------------------------------------

- **Model:** ResUNet backbone plus physics-informed loss components.
- **Key idea:** Enforce that the predicted slow-scan patch `PRED` is consistent with
  the **measured AFM PSF/MTF**.

Core physics terms:

1. **PSF-consistency (spatial domain)**
   - A 1D PSF measured from calibration is embedded into a 2D separable kernel.
   - The predicted patch is convolved with this PSF:
     - `PSF ⊗ PRED ≈ LOW` (fast degraded patch).
   - A penalty term encourages this equality, making the reconstruction metrically
     consistent with the actual system blur.

2. **MTF-consistency (frequency domain, optional)**
   - Magnitude spectra of `PRED` and `LOW` are compared within the AFM passband.
   - Out-of-band energy can be penalized to avoid unrealistic high frequencies.

Together with SSIM, LPIPS, edge and Laplacian losses, this yields the **PhysicsUNet**
described in the report: a model that not only improves metrics but also respects
the underlying AFM physics.


------------------------------------------------------------
5. Evaluation and analysis scripts
------------------------------------------------------------

5.1. eval_all_models_fixedtest_fix2.py
--------------------------------------

**Purpose:**  
Evaluate many runs on a **single fixed test set** (usually defined in `splits.csv`).

**Typical usage:**

```bash
python eval_all_models_fixedtest_fix2.py   --runs_glob "runs/train_TOPN_fix6/*"   --fixed_csv patches_256_TOPN_581_NORM/splits.csv   --eval_root runs/eval_fixedtest   --batch_size 8   --threads 16
```

**Behavior:**

- For each run folder matching `--runs_glob`:
  - Load the best checkpoint.
  - Select rows from `fixed_csv` whose `split` is `test` (or `eval` if `test` is missing).
  - Compute MSE, PSNR, SSIM, LPIPS on these patches.
  - Save:
    - `test_metrics.csv`
    - `test_metrics_summary.json`
    - Triptych images for visual inspection.

**Outputs:**  
`runs/eval_fixedtest/<run_name>/…` with per-run metrics and triptychs.


5.2. compare_all_test_metrics_fix1.py
-------------------------------------

**Purpose:**  
Aggregate test metrics across all evaluated runs to obtain a global comparison.

**Behavior:**

- Scans `runs/eval_fixedtest/*`.
- Reads each `test_metrics.csv` or `test_metrics_summary.json`.
- Produces:
  - `runs/analysis_models/comparative_test_metrics.csv`
  - `runs/analysis_models/best_models_by_metric.json`
  - Optionally `runs/analysis_models/comparative_test_metrics.md`
    (Markdown table) if `tabulate` is installed.

**Role:**  
Provides a single “leaderboard” where each row is a model/run and columns
are metrics such as PSNR/SSIM/LPIPS (and their improvements).


5.3. analyze_models_fix1.py
---------------------------

**Purpose:**  
More advanced consolidation and baseline analysis.

**Features:**

- Robustly reads evaluation CSV/JSON files from nested directories.
- Computes global statistics (mean, std, percentiles) for MSE, PSNR, SSIM, LPIPS.
- Computes a **baseline** (LOW vs HIGH without any model) from the same `splits.csv` to
  quantify how much improvement each model achieves over raw fast scans.
- Writes a human-readable `README.md` summary under `runs/analysis_models/`, including:
  - Tables in Markdown (with a fallback text table if `tabulate` is missing).
  - Notes about how many images were successfully evaluated and any issues
    resolving paths.

This script is ideal for generating a compact textual summary of model
performance directly inside the `runs` tree.


5.4. comparar_entrenamientos.py
-------------------------------

**Purpose:**  
Compare the **training runs** (e.g. `train_TOPN_fix5`–`train_TOPN_fix10`) by
looking at their test metric summaries.

**Behavior:**

- Walks through `runs/train_TOPN_fix*/` directories.
- Searches for `test_metrics_summary.json` inside each relevant run.
- Builds a DataFrame containing metrics and metadata (e.g., which TOPN subset
  and which experiment ID each run corresponds to).
- Writes a CSV summary (for example `comparativa_modelos.csv`) that can be
  used to build tables in the report.

This helps identify which architecture / loss / dataset combination performed
best on the test set.


5.5. comparar_metrics.py
------------------------

**Purpose:**  
Relate **dataset quality metrics** to **model performance**.

**Behavior:**

- Looks for patch-dataset folders matching `patches_256_TOPN_*_NORM`.
- Reads each dataset’s `metrics_summary.csv` (input LPIPS, SSIM, etc.).
- Reads a model metrics CSV such as
  `runs/train_TOPN_fix5/patches_256_TOPN_581_NORM_.../test_metrics_summary.csv`.
- Combines both to analyze correlations between:
  - Input quality (LPIPS_in, SSIM_in).
  - Learned improvements (ΔPSNR, ΔSSIM, ΔLPIPS).

**Role:**  
Supports the conclusion that a diverse dataset (ALL581) gives more robust
learning than only very high-quality patches (TOP100, etc.).


------------------------------------------------------------
6. Utility script — Imagenes.py
------------------------------------------------------------

`Imagenes.py` contains helper functions to post-process figure files, especially
triptychs exported by the training/evaluation scripts.

Typical capabilities:

- Load a figure containing three panels horizontally (LOW | PRED | HIGH).
- Automatically detect panel regions by splitting the image into thirds.
- Crop away labels, tick marks or margins.
- Stitch cropped panels tightly side-by-side.
- Save the combined image to disk for direct inclusion in LaTeX or PowerPoint.

This script is purely for figure formatting convenience and does not affect
the training or evaluation logic.


------------------------------------------------------------
7. Data organization and formats
------------------------------------------------------------

7.1. Calibration scans — scans/
-------------------------------

The `scans/` folder includes AFM height maps of the calibration grid
at different line times:

- `52 ms.csv`
- `200 ms.csv`
- `500 ms.csv`
- `800 ms.csv`
- `1000 ms.csv`
- `1400 ms.csv`
- `1800 ms.csv`
- `2500 ms.csv`
- `3500 ms.csv`

Each CSV typically contains three columns (x, y, z) or a 2D grid of heights.
The calibration notebooks read these files and interpret them as 2D arrays.
No manual editing is usually required; just keep them inside `scans/`.


7.2. Patch datasets — patches_256_TOPN_*_NORM/
----------------------------------------------

Patch datasets are generated by `Preprocessing.ipynb` and are **not** part of
this repo by default (they can be large). A typical dataset folder looks like:

```text
patches_256_TOPN_581_NORM/
├── splits.csv
├── ... (patch image files, referenced in splits.csv)
```

`splits.csv` minimally contains columns:

- `pair_id`  
- `low_patch` (path to fast/degraded patch)  
- `high_patch` (path to slow/high-quality patch)  
- `split` in {`train`, `eval`, `test`}.

Paths may be absolute or relative; the scripts include helper functions to
resolve slightly inconsistent paths, but it is safest to:
- Keep dataset folders close to the project root.
- Avoid changing names once you have started training.


7.3. Runs — runs/
-----------------

Training and evaluation outputs are stored under `runs/`. Typical structure:

```text
runs/
├── autotune_B10_fix3/
│   └── 20251027-161930/
│       └── b10_trial_runner.py  (example tuning run)
├── autotune_B10_fix4/
│   └── 20251027-163831/
│       └── b10_trial_runner.py
├── train_TOPN_fix6/
│   └── patches_256_TOPN_581_NORM_YYYYmmdd-HHMMSS/
│       ├── best.pt
│       ├── last.pt
│       ├── model_script.pt
│       ├── train_log.txt
│       ├── log.csv
│       ├── cfg_used.json
│       ├── triptychs_train/...
│       ├── triptychs_eval/...
│       └── test_metrics_summary.json
├── eval_fixedtest/
│   └── ... (created by eval_all_models_fixedtest_fix2.py)
└── analysis_models/
    └── ... (created by compare_all_test_metrics_fix1.py, analyze_models_fix1.py, etc.)
```

You can safely delete or move subfolders under `runs/` to free space, as long
as you keep the runs you still want to analyze.


------------------------------------------------------------
8. Installation and environment
------------------------------------------------------------

All scripts are written for Python 3.10+ (tested with 3.11 / 3.13) and are
CPU-only by design.

**Minimal dependencies (Python packages):**

- `numpy`
- `pandas`
- `torch`  (CPU build is enough)
- `scikit-image`
- `imageio`  (version 3, imported as `imageio.v3 as iio`)
- `Pillow`  (PIL)
- `tabulate`  (optional, for nicer Markdown tables in analysis scripts)
- `lpips`  (optional, for LPIPS perceptual loss and metric)

**Recommended setup (virtual env):**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy pandas scikit-image imageio pillow torch tabulate lpips
```

If `lpips` is not installed, the scripts automatically disable LPIPS-related
loss terms and metrics (`HAS_LPIPS = False`).


------------------------------------------------------------
9. Typical workflows
------------------------------------------------------------

9.1. AFM calibration (optional but recommended)
-----------------------------------------------

1. Ensure `scans/` contains the calibration CSV files.
2. Open `AFM_MTF_LSF_ESF_ScanSpeed_Diagnostics_FIXED2.ipynb`.
3. Run all cells to:
   - Register each speed to the 3500 ms/line reference.
   - Compute ESF/LSF per speed.
   - Estimate PSF and MTF vs. line time.
4. Optionally export the PSF array for use in PhysicsUNet training.

This provides the physical context for how blur and resolution depend on
scan speed in your AFM system.


9.2. Build the patch dataset
----------------------------

1. Place your raw AFM images (slow and fast scans of the same regions) in
   locations expected by `Preprocessing.ipynb`.
2. Open and run `Preprocessing.ipynb`:
   - Align slow vs. fast scans.
   - Extract 256×256 patch pairs.
   - Filter invalid patches.
   - Compute SSIM and build TOPN subsets.
   - Export `patches_256_TOPN_581_NORM/` with `splits.csv`.
3. (Optional) Compute dataset-level metrics and save `metrics_summary.csv`
   for each patch dataset (used later by `comparar_metrics.py`).


9.3. Train a model (example: PhysicsUNet on ALL581)
---------------------------------------------------

```bash
python train_topn_fixPhysics_resunet_perceptual_splitscsv.py   --dataset  patches_256_TOPN_581_NORM   --split_csv patches_256_TOPN_581_NORM/splits.csv   --epochs 50   --lr 5e-4 --wd 1e-5   --loss_type ssim+lpips   --w_ssim 0.78 --w_lpips 0.22 --w_mse 0.00   --w_edge 0.55 --w_lap 0.30 --w_fft 0.35   --max_shift 2 --shift_metric edge   --drop_spatial   --drop_p_enc 0.08 --drop_p_bot 0.18 --drop_p_dec 0.08   --bot_mult 2.0 --bot_blocks 2
```

These arguments correspond to one of the main PhysicsUNet configurations used
in the experiments. See the header comments inside the script for more ready-
to-use commands (e.g. for other datasets or ablations).


9.4. Evaluate all runs on a fixed test set
------------------------------------------

```bash
python eval_all_models_fixedtest_fix2.py   --runs_glob "runs/train_TOPN_fix6/*"   --fixed_csv patches_256_TOPN_581_NORM/splits.csv   --eval_root runs/eval_fixedtest   --batch_size 8   --threads 16
```

Then aggregate and compare:

```bash
python compare_all_test_metrics_fix1.py
python analyze_models_fix1.py   --eval_root runs/eval_fixedtest   --fixed_csv patches_256_TOPN_581_NORM/splits.csv
python comparar_entrenamientos.py
python comparar_metrics.py
```

Finally, inspect the tables and Markdown summaries generated under
`runs/analysis_models/` and visualize key results in `metrics_vis.ipynb`.


9.5. Generate figures and profiles
----------------------------------

1. Open `Main.ipynb` or `Main-main.ipynb`.
2. Load the best checkpoint from the chosen run.
3. Select representative test patches (e.g. those associated with the calibration grid).
4. Generate:
   - Triptych images (LOW | PRED | HIGH).
   - Cross-section profiles through step edges.
5. Optionally refine visual layouts with `Imagenes.py` to obtain polished
   panels suitable for inclusion in the report, thesis, or poster.


------------------------------------------------------------
10. Practical notes and troubleshooting
------------------------------------------------------------

- **CPU-only training:**  
  All training/evaluation scripts are written assuming CPU usage. If you wish to
  use a GPU, you will need to adapt the `device` logic and possibly batch sizes.

- **Path resolution:**  
  Scripts include helper functions like `resolve_patch_path` that try to fix
  common path issues (duplicate prefixes, relative vs. absolute paths, searches
  by filename). Still, best practice is to keep datasets and repository together
  and avoid renaming folders once runs have been launched.

- **LPIPS optionality:**  
  If LPIPS is not installed, perceptual-loss terms involving LPIPS are disabled
  and metrics are computed only using SSIM, MSE, PSNR, etc.

- **Large logs and images:**  
  Training can generate many triptych images and logs inside `runs/`. Feel free
  to delete old runs or triptych folders once you have extracted the metrics and
  figures you need.

- **Reproducibility:**  
  Scripts typically include a random seed and log the arguments in `cfg_used.json`.
  To reproduce a run, copy the exact command line and ensure you use the same
  dataset and environment version.


------------------------------------------------------------
11. Relationship to the written report
------------------------------------------------------------

This code base implements the full workflow described in the report
**“Implementation of Deep Learning Models in AFM Image Acquisition Techniques”**, including:

- AFM calibration using ESF/LSF and PSF/MTF vs. scan speed.
- Construction of TOPN and ALL581 patch datasets.
- Training and comparison of several U-Net architectures and variants.
- Design, implementation and evaluation of a physics-informed model (PhysicsUNet).
- Analysis of trade-offs between visual metrics and metrological fidelity
  (e.g. ringing, step overshoot, resolution recovery).

Each figure and table in the report can be traced back to a combination of:

- One of the core notebooks (calibration, preprocessing, metrics visualization).
- A specific training script and run under `runs/train_TOPN_fix*/`.
- Evaluation and analysis outputs under `runs/eval_fixedtest/` and `runs/analysis_models/`.


------------------------------------------------------------
12. Citation and license
------------------------------------------------------------

If you use this code or ideas from this project in academic work, please cite it as:

> Fernando Londoño Palacio, *Implementation of Deep Learning Models in AFM Image Acquisition
> Techniques*, Universidad EAFIT, 2025.

A more formal journal or conference citation can be added here once available.

**License:**  
A formal open-source license has not yet been specified. Until a `LICENSE` file is added,
please treat this repository as shared for **academic, non-commercial research use only**.
For commercial or industrial applications, please contact the author to discuss terms.
