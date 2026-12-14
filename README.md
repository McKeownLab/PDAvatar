# PDAvatar

PDAvatar generates synthetic 3D skeletal motion sequences from Parkinson’s disease gait recordings using a conditional COSCI-GAN (Coordinated Signals GAN). Each of the 15 joints has an LSTM-based generator and local discriminator. A shared noise vector and a central discriminator coordinate motion across joints. The current training configuration conditions generation on the body's forward-facing direction.

## Installation

```bash
git clone https://github.com/robbergen/PDAvatar.git
cd PDAvatar
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install torch torchvision numpy pandas scipy matplotlib seaborn scikit-learn opencv-python pycatch22 tqdm pillow
```

Training automatically selects CUDA when available, otherwise CPU. For GPU training, install a compatible PyTorch/torchvision build.

## Input data

Place the subject recordings in `../Data/` relative to the repository root:

```text
Data/
  Predictions_S01.npy
  Predictions_S02.npy
  ...
PDAvatar/
  run.py
  ...
```

Each NumPy file contains one recording with shape `(T, 15, 3)`, where `T` is the number of frames and the final dimension contains the three spatial coordinates. The expected joint ordering is:

| Indices | Joints (in order) |
| --- | --- |
| 0 | Pelvis |
| 1–3 | Right hip, knee, ankle |
| 4–6 | Left hip, knee, ankle |
| 7–8 | Neck, head |
| 9–11 | Right shoulder, elbow, hand |
| 12–14 | Left shoulder, elbow, hand |

`process_keypoints.py` downsamples designated 30 fps recordings (S01, S02, S28, S29, S31) to 15 fps, centers coordinates on the pelvis, normalizes by pelvis-to-right-shoulder distance, and extracts sliding windows. It also computes gait-related features.

The resulting training array has shape `(N, 18, 3, L)`, where `N` is the number of windows and `L` is the window length. Channels 0–14 contain joints; channels 15–17 contain discretized arm-swing amplitude, discretized step length, and the forward-facing vector, respectively. Generated motion has shape `(N, 15, 3, L)`.

**Using your own data:** `cg.py` and `report.py` contain hard-coded subject-selection indices for the original dataset. The current selection requires at least 34 matching files before filtering. Update the `not3` selection in both scripts and the 30 fps filename list in `process_keypoints.py` to match your dataset. The report also uses fixed window indices up to 5730; adjust these for smaller datasets.

## Training and evaluation

From the repository root:

```bash
python run.py --help
python run.py --nepochs 2 --batch_size 128 --nsamples 150 --window_stride 1 --save_dir ../Results/Models/
```

Preprocessing, training and evaluation are called automatically by `run.py`. The default window is 150 frames (10 seconds at 15 fps). For a longer experiment, increase `--nepochs`.

| Argument | Default | Description |
| --- | --- | --- |
| `--nepochs` | 2 | Training epochs |
| `--batch_size` | 128 | Batch size |
| `--nsamples` | 150 | Frames per window |
| `--window_stride` | 1 | Sliding-window stride (frames) |
| `--noise_len` | 32 | Latent noise dimension |
| `--gamma` | 0.5 | Central discriminator loss weight |
| `--glr`, `--dlr`, `--cdlr` | 0.001 | Generator, local and central discriminator learning rates |
| `--discrete_steps` | 3 | Number of gait-feature quantile bins |

Keep `--njoints 15` and `--naxes 3` for the current skeleton implementation. Use a new `--save_dir` for independent runs; existing per-joint checkpoints may be loaded automatically.

## Outputs

The output directory contains PyTorch checkpoints (`test_Generator_*.pt`, `test_Discriminator_*.pt`, `test_CentralDiscriminator.pt`) and, when reporting completes, gait and time-series comparison figures, skeletal GIF animations, `summary_fig.png`, and `params.txt`.

`report.py` provides `get_fake_samples()` for generating synthetic joint trajectories from saved generators and real-data conditioning inputs. The current pipeline evaluates generated samples in memory; it does not automatically export them as NumPy files. PDF export is currently disabled in the source.

## Code structure

| File | Purpose |
| --- | --- |
| `run.py` | Command-line entry point for training and evaluation |
| `process_keypoints.py` | Data loading, normalization, windowing and gait features |
| `cg.py` | COSCI-GAN training and checkpointing |
| `models/gan3D/gan_conv.py` | Generator and discriminator architectures |
| `report.py` | Synthetic sample generation, gait metrics and visualizations |
| `multirun.py` | Experimental hyperparameter sweeps (`--runrange`, `--multirun`); requires updates to match the current training function signature |

This is research software for synthetic motion generation, not a clinically validated diagnostic or simulation tool.
