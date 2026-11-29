"""Merge per-episode rollout files into one HDF5 dataset."""

from pathlib import Path

import h5py
from tqdm import tqdm


def merge_episode_files(
    episodes_dir="temp_episodes_data",
    output_file="car_racing_data.h5",
    env_name="CarRacing-v3",
    expected_steps=1000,
    delete_sources=False,
):
    """Validate and merge rollout files.

    Source files are retained unless ``delete_sources`` is explicitly true.
    """
    episodes_path = Path(episodes_dir)
    episode_files = sorted(
        path
        for path in episodes_path.iterdir()
        if path.suffix.lower() in {".h5", ".hdf5"}
    )
    if not episode_files:
        raise ValueError(f"No HDF5 episode files found in: {episodes_path}")

    image_shape = (expected_steps, 96, 96)
    for path in episode_files:
        with h5py.File(path, "r") as episode:
            missing = {"images", "actions", "rewards", "dones"} - set(episode)
            if missing:
                raise ValueError(f"{path} is missing datasets: {sorted(missing)}")
            shape = episode["images"].shape
            if shape != image_shape:
                raise ValueError(f"{path} has an unexpected image shape: {shape}")
            if episode["actions"].shape[0] != expected_steps:
                raise ValueError(
                    f"{path} has {episode['actions'].shape[0]} steps; "
                    f"expected {expected_steps}"
                )

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = len(episode_files)
    with h5py.File(output_path, "w") as merged:
        merged.attrs["environment"] = env_name
        merged.create_dataset(
            "images", (count, *image_shape), dtype="uint8",
            chunks=(1, *image_shape),
        )
        merged.create_dataset(
            "actions", (count, expected_steps, 3), dtype="float32",
            chunks=(1, expected_steps, 3),
        )
        merged.create_dataset(
            "rewards", (count, expected_steps), dtype="float32",
            chunks=(1, expected_steps),
        )
        merged.create_dataset(
            "dones", (count, expected_steps), dtype="bool",
            chunks=(1, expected_steps),
        )

        for index, path in enumerate(tqdm(episode_files, desc="Merging episodes")):
            with h5py.File(path, "r") as episode:
                for name in ("images", "actions", "rewards", "dones"):
                    merged[name][index] = episode[name][:]

    if delete_sources:
        for path in episode_files:
            path.unlink()

    return output_path
