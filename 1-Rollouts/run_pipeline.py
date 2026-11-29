"""Collect and merge rollouts in one command."""

import argparse

from merge_data import merge_episode_files
from rollout_data import collect_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="CarRacing-v3")
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--temp-dir", default="temp_episodes_data")
    parser.add_argument("--output", default="car_racing_data_128.h5")
    parser.add_argument("--delete-sources", action="store_true")
    args = parser.parse_args()

    collect_data(
        env_name=args.env,
        num_episodes=args.episodes,
        max_steps=args.steps,
        output_dir=args.temp_dir,
        num_workers=args.workers,
    )
    output = merge_episode_files(
        episodes_dir=args.temp_dir,
        output_file=args.output,
        env_name=args.env,
        expected_steps=args.steps,
        delete_sources=args.delete_sources,
    )
    print(f"Pipeline complete: {output}")


if __name__ == "__main__":
    main()
