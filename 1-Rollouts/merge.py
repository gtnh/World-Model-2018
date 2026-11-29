"""Command-line entry point for merging rollout files."""

import argparse

from merge_data import merge_episode_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-dir", default="temp_episodes_data")
    parser.add_argument("--output", default="car_racing_data_128.h5")
    parser.add_argument("--env", default="CarRacing-v3")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--delete-sources", action="store_true")
    args = parser.parse_args()
    output = merge_episode_files(
        episodes_dir=args.episodes_dir,
        output_file=args.output,
        env_name=args.env,
        expected_steps=args.steps,
        delete_sources=args.delete_sources,
    )
    print(f"Merged dataset written to {output}")


if __name__ == "__main__":
    main()
