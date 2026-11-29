"""Command-line entry point for parallel rollout collection."""

import argparse

from rollout_data import collect_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="CarRacing-v3")
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output-dir", default="temp_episodes_data")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    collect_data(
        env_name=args.env,
        num_episodes=args.episodes,
        max_steps=args.steps,
        output_dir=args.output_dir,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
