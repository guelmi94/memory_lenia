# Memory Lenia

Multi-channel Lenia (`cue1` / `creature` / `cue2`) for studying growth and
persistence under different training regimes.

One shared setup (kernels, seeds, optimizer, optional sample pool) drives
**six** interchangeable trainings: mass loss vs. L2 shape loss on
cue2-contact, with or without a Growing-CA-style sample pool, with or
without mid-rollout cue removal. Each run exports its bank snapshots to
`MEMORY_LENIA/<run_name>/epochs.json` for later inference.

This is a refactor of the original `MEMORY_LENIA.ipynb` notebook into a
plain Python package + CLI scripts. No notebook is needed to reproduce any
of the original results — everything the notebook did (training, gifs,
loss curves, mass curves, heatmaps) is now a script.

## Project layout

```
memory_lenia/
├── src/memory_lenia/
│   ├── config.py       # Hyperparams + the registry of the 6 RunConfigs
│   ├── lenia.py         # Orbium seed, kernels, growth, banks, step_3ch (LeniaSystem)
│   ├── pool.py          # PyTorchSamplePool (Growing-CA-style sample pool)
│   ├── scenarios.py     # cue masks + the 5 scenario states (nocue/contact/far/cue2_*)
│   ├── training.py      # train_run(): the one loop that replaces all 6 notebook cells
│   ├── io_utils.py      # save/load MEMORY_LENIA/<run>/epochs.json, loss-curve plot
│   └── inference.py     # gif rollout, epoch grid, mass curves, cue-removal heatmap
├── scripts/
│   ├── train.py                     # train one of the 6 configs
│   ├── infer_gif.py                 # RGB gif for all 5 scenarios
│   ├── infer_epoch_grid.py          # creature-channel grid across snapshots
│   ├── infer_mass_curve.py          # mass vs. time
│   ├── infer_cue_removal_curve.py   # final mass vs. cue-removal timing
│   └── infer_heatmap.py             # cue removal x reinsertion heatmap
├── MEMORY_LENIA/         # outputs land here (epochs.json, gifs, pngs) — gitignored
├── requirements.txt
└── pyproject.toml
```

## Why this structure

The original notebook had six copy-pasted ~90-line training cells and six
copy-pasted ~80-line export cells, differing only along three axes:

- **loss type**: mass-difference loss vs. L2 shape loss on the cue2-contact rollout
- **sample pool**: on/off (Growing-CA-style pool with warm-up + reseeding)
- **cue removal**: whether cues are zeroed mid-rollout at `CUE_OFF_AT`

`training.py` collapses all six into a single `train_run(cfg, hp, device)`
function, branching on `cfg.loss_type`, `cfg.use_pool`, `cfg.cue_off`. Adding
a 7th variant means adding one `RunConfig` entry to `config.py`, not
copy-pasting another cell. Same idea for the export logic (`io_utils.save_run`)
and the loss-curve plot.

The inference functions take an explicit frozen bank (`p11, p01, p21`)
loaded from a saved `epochs.json`, rather than relying on notebook globals
left over from a previous cell — so any script can be run standalone,
in any order, against any saved run.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
# or: pip install -r requirements.txt
```

## Usage

### 1. Train a configuration

```bash
python scripts/train.py --run mass_loss_no_pool
python scripts/train.py --run mass_loss_no_pool_cue_off
python scripts/train.py --run mass_loss_pool
python scripts/train.py --run mass_loss_pool_cue_off
python scripts/train.py --run l2_loss_pool
python scripts/train.py --run l2_loss_pool_cue_off
```

Optional flags: `--iters N` (override `OPT_ITERS`, default 350),
`--out-root DIR` (default `MEMORY_LENIA`), `--quiet`.

Each run writes:

```
MEMORY_LENIA/<run_name>/epochs.json      # bank snapshots + losses every 10 iters
MEMORY_LENIA/<run_name>/loss_curve.png   # total + component loss curves
```

### 2. Inference on a trained run

All inference scripts take `--run <name>` and `--mode {last,best,<epoch int>}`
to pick which snapshot to load.

```bash
# RGB gif rollout for all 5 scenarios
python scripts/infer_gif.py --run mass_loss_pool --mode last --t-final 300
# -> MEMORY_LENIA/mass_loss_pool/gifs/lenia_mass_loss_pool_ep350_*.gif

# Grid of the creature channel across every saved snapshot
python scripts/infer_epoch_grid.py --run mass_loss_pool
# -> MEMORY_LENIA/mass_loss_pool/epoch_grid.png

# Mass vs. time (contact vs. cue2_contact)
python scripts/infer_mass_curve.py --run mass_loss_pool --mode best --t-infer 500
# -> MEMORY_LENIA/mass_loss_pool/mass_vs_time_ep<epoch>.png

# Final mass vs. how long the cue was present before removal
python scripts/infer_cue_removal_curve.py --run mass_loss_pool
# -> MEMORY_LENIA/mass_loss_pool/mass_vs_cue_removal_ep<epoch>.png

# Cue-removal x cue-reinsertion heatmap (4 panels)
python scripts/infer_heatmap.py --run mass_loss_pool
# -> MEMORY_LENIA/mass_loss_pool/cue_reinsertion_heatmap_ep<epoch>.png
```

## The six runs

| run name                     | loss | pool | cue removal |
|-------------------------------|------|------|--------------|
| `mass_loss_no_pool`           | mass | off  | off          |
| `mass_loss_no_pool_cue_off`   | mass | off  | on           |
| `mass_loss_pool`               | mass | on   | off          |
| `mass_loss_pool_cue_off`      | mass | on   | on           |
| `l2_loss_pool`                 | L2   | on   | off          |
| `l2_loss_pool_cue_off`        | L2   | on   | on           |

All six share: `SIZE=64`, `T_FINAL=80`, `CUE_OFF_AT=50`, `OPT_ITERS=350`,
`LR=3e-4` (creature bank `p11`), `LR_CUE=1e-3` (cue banks `p01`/`p21`),
3 kernels per bank, and a fixed hardcoded bank initialization
(`lenia5_init_20260630_121003`). See `src/memory_lenia/config.py` for the
full defaults and `src/memory_lenia/lenia.py::default_fixed_banks` for the
init values.

## Notes / caveats carried over from the notebook

- `dt` is fixed at `0.1` everywhere (`memory_lenia.lenia.DT_FIXED`).
- Only the creature channel (index 1) evolves; cue channels (0 and 2) are
  static unless explicitly cleared or reinjected during inference sweeps.
- The mass-loss formula differs slightly with/without the pool: without
  the pool there's no batch dimension to average over (single rollout),
  with the pool it's a mean over the sampled batch. `training.py`
  reproduces both branches exactly as in the original notebook.
- This refactor has **not** been run end-to-end here (no GPU/torch in this
  environment) — it's a careful structural port of the notebook logic.
  Please do a first training run on your machine and sanity-check the
  early loss curve against the original notebook's before trusting a full
  350-iteration run.

## Some simulations ...

image.png

