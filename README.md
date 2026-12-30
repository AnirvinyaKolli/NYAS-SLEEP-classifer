# In-Ear EEG Sleep Stage Classifier

This repository builds and evaluates a five-class sleep-stage classifier from in-ear EEG. It uses the `ELE − ERE` bipolar signal from OpenNeuro dataset `ds005185` (EESM19) and the dataset's `Scoring1` annotations. The project also includes a YASA baseline comparison between in-ear EEG and scalp PSG (`C3 − M2`).

## Pipeline overview

1. Download EEG recordings and scoring metadata from the public OpenNeuro S3 bucket.
2. Read each recording's `ELE` and `ERE` channels, resample to 100 Hz, and split the data into the 30-second epochs defined by `Scoring1`.
3. Compute signal and spectral features for each epoch. The builder retains only epochs with a valid signal and a scored sleep stage: Wake, REM, N1, N2, or N3.
4. Train and evaluate a LightGBM multiclass model using leave-one-subject-out cross-validation. Also evaluate a model trained on the cohort against the held-out recording `sub-016:001`.

## Requirements

- Python 3.10 or newer
- AWS CLI, used to copy public S3 objects without credentials
- Python packages: `mne`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `matplotlib`, and `yasa`

There is no dependency lockfile in this repository. Install the packages in your Python environment, for example:

```bash
python3 -m pip install mne numpy pandas scipy scikit-learn lightgbm matplotlib yasa
```

Install and configure the AWS CLI separately if it is not already available. The scripts pass `--no-sign-request` for public data access.

## Run the pipeline

From the repository root, fetch one recording (the default is `sub-016:001`):

```bash
python3 scripts/fetch_data.py --recording sub-016:001
```

You can fetch more than one recording in a single invocation by repeating `--recording`:

```bash
python3 scripts/fetch_data.py \
  --recording sub-016:001 \
  --recording sub-016:002
```

Run the YASA comparison on a fetched recording:

```bash
python3 src/yasa_pipeline.py --recording sub-016:001
```

Build the training cohort and then train/evaluate the classifier:

```bash
python3 scripts/build_ear_training_dataset.py
python3 scripts/train_ear_lightgbm.py
```

The cohort builder processes 10 fixed subjects across sessions `001`–`004` (40 planned nights). It skips `sub-011:004` because the EEGLAB header and paired data file disagree. The builder writes per-night CSV batches and a manifest under `data/processed/ear_sleep_training/`, then combines the saved batches into `ear_sleep_training.csv`. Once a night's processed batch is saved, its raw `.set` and `.fdt` files are deleted; scoring metadata remains. The `data/` directory is ignored by Git.

`config.json` sets the resampling rate (100 Hz), epoch length (30 seconds), maximum peak-to-peak epoch amplitude (1000 µV), and maximum download size (18 GB). The download limit applies to each fetch batch or individual cohort night, depending on the script.

## Outputs

- `data/processed/ear_sleep_training/by_night/`: processed cohort batches
- `data/processed/ear_sleep_training/ear_sleep_training.csv`: combined training table
- `data/processed/ear_sleep_training/manifest.json`: cohort progress, skipped nights, and counts
- `results/yasa/`: YASA comparison JSON and Markdown reports
- `results/ear_lightgbm/report.md`: human-readable evaluation summary
- `results/ear_lightgbm/metrics.json`: aggregate metrics, confusion matrices, and feature importance
- `results/ear_lightgbm/oof_predictions.csv`: out-of-fold predictions and class probabilities
- `results/ear_lightgbm/per_subject_metrics.csv`: metrics by held-out subject
- `results/ear_lightgbm/run_config.json`: model parameters, feature schema, and cohort accounting
- `results/ear_lightgbm/*.png`: confusion matrix and feature-importance plots

## Model details

Each 30-second ear EEG epoch has time-domain features (amplitude statistics, line length, zero-crossing rate, and Hjorth parameters) and spectral features (delta through beta band power, relative power, ratios, entropy, and peak frequency). The model adds per-night median/IQR-scaled features and temporal context: lags and leads at 1, 2, and 4 epochs, plus centered five-epoch rolling summaries for selected features.

The model's class order is Wake, N1, N2, N3, REM. Cross-validation leaves out one subject at a time. Reported smoothed scores apply 3- or 5-epoch median filters to the out-of-fold predictions.

## Existing results

The checked-in report records 29,021 retained epochs from 10 subjects. Raw leave-one-subject-out accuracy is 78.6%, Cohen's kappa is 0.697, and macro-F1 is 0.730. On the single held-out `sub-016:001` recording, the report gives LightGBM accuracy of 68.3%; the stored YASA results give 18.0% for in-ear EEG and 88.0% for scalp PSG on the same 690 scored epochs. See [`results/ear_lightgbm/report.md`](results/ear_lightgbm/report.md) and [`results/yasa/sub-016_ses-001_comparison.md`](results/yasa/sub-016_ses-001_comparison.md).

## Caveats

- Temporal context includes future epochs, so the reported classifier is for offline staging and is not a real-time model.
- The cohort builder removes artifact/unscored and signal-invalid epochs before training. Context and per-night scaling therefore operate on the remaining rows; removed epochs are not available to those calculations.
- Four of the 40 planned cohort nights were excluded: three with no finite ear-channel samples and one with the mismatched EEGLAB files described above. Some retained nights also have substantial signal-invalid epoch counts; see the run configuration and cohort manifest.
- The `sub-016:001` comparison is one held-out night, not an independent validation study. The stored YASA comparison covers this night only.
- The scripts expect local input files and Python dependencies to be present. The repository does not include raw EEG or the generated cohort CSV.
