# Adaptive Orbital Period Embedding and Physics-informed Loss for Satellite Anomaly Detection

Research code for satellite orbit anomaly detection. The accompanying manuscript is unpublished.

We introduce two model-agnostic plug-in components for satellite orbit anomaly detection:

- **Adaptive Orbital Period Embedding (AOPE)**: a positional embedding whose fundamental period is automatically derived from training data via Kepler's third law.
- **Physics-informed Loss**: a reconstruction objective augmented with temporal smoothness and angular momentum conservation.

Both components attach to existing reconstruction-based AD backbones with a single-module substitution or an additive loss term. We evaluate on a new KOMPSAT-3 / KOMPSAT-3A benchmark constructed via SACM-based anomaly injection across eight state-of-the-art backbones.

---

## Results

All numbers are from the manuscript. Models are trained on anomaly-free orbital elements from 2016 to 2019 and tested on 2020, with synthetic along-track, in-plane and out-of-plane anomalies injected into the test period (about 2.3% of points).

**Binary F1, both components** (AOPE and Physics-informed Loss)

| Backbone | KOMPSAT-3 baseline | KOMPSAT-3 + ours | KOMPSAT-3A baseline | KOMPSAT-3A + ours |
|---|---:|---:|---:|---:|
| Anomaly Transformer | 0.655 | **0.804** | 0.752 | **0.899** |
| MEMTO | 0.666 | **0.839** | 0.788 | **0.900** |
| Sub-Adjacent Transformer | 0.712 | **0.780** | 0.723 | **0.815** |

**Binary F1, Physics-informed Loss only**

| Backbone | KOMPSAT-3 baseline | KOMPSAT-3 + ours | KOMPSAT-3A baseline | KOMPSAT-3A + ours |
|---|---:|---:|---:|---:|
| DAGMM | 0.486 | **0.508** | 0.506 | **0.566** |
| DTAAD | 0.685 | **0.735** | 0.817 | **0.834** |
| LSTM-AE | 0.626 | **0.641** | 0.596 | **0.631** |
| NPSR | 0.732 | **0.811** | 0.678 | **0.774** |
| TranAD | 0.691 | **0.821** | 0.720 | **0.758** |

How to read these scores:

- The detection threshold is the one that maximizes F1 on the test set, so the scores are an upper bound for a deployed detector.
- The evaluation code in this repository applies point adjustment: detecting any point of an anomalous segment counts the whole segment as detected.
- Gains are concentrated on in-plane anomalies. Out-of-plane F1 improved in only 9 of 28 cases.

---

## Quick start

```bash
pip install -r requirements.txt

# Check the pipeline on synthetic data (runs on a CPU):
python examples/make_demo_data.py
python main.py --root_path data/demo --train_epochs 2 --loss Physics --use_ope 1
```

The synthetic data only check that the code runs. With the real data in place:

```bash
# Default backbone (Anomaly Transformer), MSE loss, no AOPE:
python main.py

# Physics-informed Loss on the default backbone:
python main.py --loss Physics

# Both plug-in components on MEMTO:
python main.py --loss Physics --use_ope 1 --model memto

# Sub-Adjacent Transformer with both components:
python main.py --loss Physics --use_ope 1 --model sub_adjacent_transformer
```

## Data format

The KOMPSAT data and the anomaly-injection script are not included. `main.py` reads two CSV files from `--root_path` (default `./data/KOMPSAT-3A_multiclass`), named by `--train_data_path` and `--test_data_path`:

| Column | Content |
|---|---|
| `timestamp` | Time of each one-minute sample |
| `Semi_major_axis` | km |
| `Eccentricity` | |
| `Inclination`, `RAAN`, `Argument_of_perigee`, `Mean_anomaly` | degrees |
| `Anomaly` (test file only) | 0 normal, 1 along-track, 2 in-plane, 3 out-of-plane |

Keep the six elements in this order, because the Physics-informed Loss selects them by position. Normalization statistics are saved in `--root_path` on the first run, so use a separate folder for each satellite. Early stopping monitors the file given by `--val_data_path`; without it, the training file is used.

## Backbones

| Backbone | Group | Venue | `--model` |
|----------|-------|-------|-----------|
| Anomaly Transformer    | Full plug-in       | ICLR 2022    | `anomalytransformer` |
| MEMTO                  | Full plug-in       | NeurIPS 2023 | `memto`              |
| Sub-Adjacent Transformer | Full plug-in     | IJCAI 2024   | `sub_adjacent_transformer` |
| DAGMM                  | Loss-only plug-in  | ICLR 2018    | `dagmm`              |
| DTAAD                  | Loss-only plug-in  | Knowledge-Based Systems 2024 | `dtaad` |
| LSTM-AE                | Loss-only plug-in  | ICML 2015 WS | `lstm_autoencoder`   |
| NPSR                   | Loss-only plug-in  | NeurIPS 2023 | `npsr`               |
| TranAD                 | Loss-only plug-in  | VLDB 2022    | `tranad`             |

- **Full plug-in models** support both AOPE (`--use_ope 1`) and Physics Loss (`--loss Physics`).
- **Loss-only plug-in models** use no positional embedding (or one incompatible with direct AOPE substitution); only Physics Loss applies.

## Key arguments

| Argument | Default | Description |
|---|---|---|
| `--model`             | `anomalytransformer` | AD backbone (see table above) |
| `--loss`              | `MSE`     | `MSE`, `Physics`, or `SATLoss` (SAT only) |
| `--use_ope`           | `0`       | Set to `1` to enable AOPE |
| `--ope_n_harmonics`   | `4`       | Number of harmonics K |
| `--ope_auto_period`   | `1`       | Estimate T_orb via Kepler third law from data |
| `--physics_lambda_smooth`  | `0.1` | Temporal smoothness weight λ_s |
| `--physics_lambda_angular` | `0.1` | Angular momentum weight λ_a |
| `--seq_len`           | `48`      | Sliding window length L |
| `--seed`              | `42`      | Random seed |

## Repository structure

```
.
├── main.py                  # Unified entry point for all eight backbones
├── requirements.txt
├── examples/
│   └── make_demo_data.py    # Synthetic data for checking the pipeline
│
├── data_provider/
│   ├── data_factory.py      # Builds the train/test DataLoader
│   └── data_loader.py       # KAFASATAnomalyDataset (sliding-window TLE)
│
├── exp/                     # Experiment classes
│   ├── exp_basic.py         # Backbone registry
│   ├── exp_ad.py            # Standard reconstruction training/evaluation loop
│   └── exp_ad_sat.py        # SAT-specific training loop
│
├── models/                  # Backbone implementations (eight paper models)
│   ├── anomalytransformer.py
│   ├── memto.py
│   ├── sub_adjacent_transformer.py
│   ├── dagmm.py
│   ├── dtaad.py
│   ├── lstm_autoencoder.py
│   ├── npsr.py
│   └── tranad.py
│
└── utils/
    ├── ope_module.py        # OrbitalPeriodEmbedding (Section 4.2)
    ├── ope_patch.py         # Plug-in substitution into Transformer backbones
    ├── physics_loss.py      # Physics-informed Loss (Section 4.3)
    ├── orbital_period.py    # T_orb estimation via Kepler third law
    ├── metrics.py           # Reconstruction-error metrics (MAE / MSE / RMSE)
    └── tools.py             # EarlyStopping, learning-rate schedule
```

## License

MIT License — see [LICENSE](LICENSE).
