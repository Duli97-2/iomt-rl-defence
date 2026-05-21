# Multi-Agent IDS with RL-Based Adaptive Response for IoMT Networks

End-to-end pipeline linking a multi-agent intrusion-detection ensemble
(trained on **CIC-BCCC-NRC IoMT-2024**) to a Cyberwheel-based RL defence agent.

## Repository Layout

```
notebooks/
  01_data_preparation.ipynb      # Load and clean CIC-BCCC-NRC IoMT-2024
  02_filter_training.ipynb       # Stage 1: binary filter (RF)
  03_specialist_training.ipynb   # Stage 2: 5 class-specialist classifiers
  04_meta_learner.ipynb          # Stage 3: stacking meta-learner
  05_bridge_construction.ipynb   # Build flow pools + bridge artefacts
  06a_cyberwheel_setup.ipynb     # Clone Cyberwheel, apply patches, install
  06b_rl_training.ipynb          # Multi-seed RL training (IoMT vs Perfect)
  06c_evaluation.ipynb           # Multi-seed analysis + charts
  07_simulation_demo.ipynb       # Single-episode qualitative demo

cw_iomt_files/                   # IoMT detector and patched Cyberwheel files
cw_files_for_copy/               # Patched Cyberwheel YAMLs and __init__.py
models/bridge/                   # Trained models (output of notebook 05)
logs/                            # RL training logs (output of notebook 06b)
evaluation_results/              # Charts (output of notebook 06c)
```

## Prerequisites

- **Python 3.10** (local) or **3.12** (Google Colab)
- **Dataset**: download CIC-BCCC-NRC IoMT-2024 from
  http://cicresearch.ca/IOTDataset/CIC-BCCC-NRC-TabularIoTAttacks-2024/.
- **Hardware**: CPU is sufficient; no GPU required.
- **Disk**: ~5 GB for raw dataset, ~1 GB for trained models and logs.

## How to Run

The notebooks must be executed in order. Each one's outputs are inputs for
the next.

### 1. Detection pipeline (notebooks 01 to 04)

Train the three-stage stacking ensemble:

```
01 -> data prep, 75K/25K/25K split, 60 features
02 -> binary filter (Random Forest, threshold 0.95)
03 -> 5 specialists (RF, XGB, MLP, KNN, DT)
04 -> stacking meta-learner (logistic regression)
```

Output: trained models cached under `models/`.

### 2. Bridge artefacts (notebook 05)

Builds `bridge_artefacts.pkl`, `flow_pools.npz`, and `flow_pool_names.pkl`
under `models/bridge/`. These are loaded by the IoMT detector inside
Cyberwheel.

### 3. Cyberwheel setup (notebook 06a)

One-time setup. Clones Cyberwheel, copies the IoMT detector files, applies
patches, installs the package. The runtime is auto-detected, paths are
set up for both local Windows and Colab. Re-run if Cyberwheel is missing
or has been updated.

### 4. RL training (notebook 06b)

Configurable via the `SEEDS` list at the top of cell 4:

```python
SEEDS = [1, 2, 3, 4, 5]              # 5-seed primary campaign
# SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]   # 8-seed sensitivity check
```

Each seed trains one IoMT-Detector agent and one Perfect-Detector agent
for 50,000 environment steps. Total runtime is roughly 5-7 minutes per
agent on local Windows, slightly longer on Colab when reading from Drive.
Logs are written to `logs/`.

### 5. Evaluation (notebook 06c)

Set the `SEEDS` list at the top to match the campaign that was trained,
then run all cells. Produces the headline numbers and the four charts
under `evaluation_results/`.

### 6. Demo (notebook 07)

Loads the seed-1 trained agents and runs one episode each (IoMT and
Perfect) for visual inspection. Produces detector-accuracy tables, action
distributions, and a network-state diagram.

## Colab Notes

- Notebook 06a applies a small set of compatibility patches needed for
  Colab's Python 3.12 environment (pydantic v2 service-version validation;
  one missing module export). These do not affect local runs.
- If the Colab runtime restarts, re-run notebook 06a before 06b, the
  installed Cyberwheel package is wiped on session reset.

## Reproducing the Reported Numbers

The headline 5-seed numbers (Section 3 of the report) are produced by:

1. Training with `SEEDS = [1, 2, 3, 4, 5]` in 06b.
2. Running 06c with the same `SEEDS` value.

The 8-seed sensitivity check is reproduced identically with
`SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]`. All RL training is deterministic given
the seed values; the same seeds yield the same agents.
