# Rollout generation

This directory separates reusable, side-effect-free code from executable entry
points. Multiprocessing workers import `rollout_data.py`; only guarded CLI files
start process pools or open user interfaces.

## Entry points

Run these commands from the repository root:

```bash
# Collect episode files in parallel
.venv/bin/python 1-Rollouts/collect.py --episodes 128 --steps 1000

# Merge collected episodes
.venv/bin/python 1-Rollouts/merge.py

# Or perform both stages
.venv/bin/python 1-Rollouts/run_pipeline.py --episodes 128 --steps 1000

# Inspect preprocessing or play a merged dataset
.venv/bin/python 1-Rollouts/preview_environment.py
.venv/bin/python 1-Rollouts/visualize.py car_racing_data_128.h5
```

Use `--help` on any entry point for its options. Temporary episode files are
kept by default; pass `--delete-sources` to `merge.py` or `run_pipeline.py` to
remove them after a successful merge.

Rollout files and merged datasets store each 96×96 frame as single-channel
8-bit grayscale. The PyTorch loader returns frame tensors with shape
`(1, 96, 96)`.

## Modules

- `rollout_data.py`: observation preprocessing and spawn-safe parallel collection
- `merge_data.py`: validation and HDF5 consolidation
- `dataset.py`: process- and thread-safe lazy PyTorch dataset access

The directory name contains a hyphen, so it is intentionally used as a script
directory rather than imported as a Python package. In a notebook, add the
directory to `sys.path` or run the entry-point scripts directly.
