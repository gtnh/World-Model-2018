"""Side-effect-free rollout collection helpers.

The functions here live in a real module (instead of a notebook cell) on
purpose: multiprocessing workers are pickled by qualified name, and with the
``spawn`` start method (default on macOS and Windows) the child re-imports
``__main__``. A notebook's ``__main__`` is the kernel launcher, which does not
define notebook cell functions, so a worker defined in a cell can never be
unpickled. Importing from a module makes the workers resolvable everywhere.
"""

import gc
import os

import gymnasium as gym
import h5py
import numpy as np
from PIL import Image
from multiprocessing import cpu_count, get_context


def resize_obs(image, target_size=(96, 96)):
    """
    Crop the observation image and resize it to target_size.

    Args:
        image: Raw observation image from environment
        target_size: Desired output dimensions as (width, height)

    Returns:
        numpy.ndarray: Processed single-channel grayscale image
    """
    image_cropped = image[:-12, :, :]  # Remove bottom info bar
    img = Image.fromarray(image_cropped).convert("L")
    img = img.resize(target_size, Image.Resampling.LANCZOS)  # High-quality downsampling
    return np.array(img)


def random_action(t):
    """
    Generate pseudo-random actions based on the current time step (t).

    Args:
        t: Current time step in the episode

    Returns:
        numpy.ndarray: Action vector [steering, acceleration, brake]
    """
    if t < 20:
        return np.array([-.1, 1, 0])

    actions = [
        np.array([0, np.random.random(), 0]),    # Random Accelerate
        np.array([-np.random.random(), 0, 0]),   # Random Turn Left
        np.array([np.random.random(), 0, 0]),    # Random Turn Right
        np.array([0, 0, np.random.random()]),    # Random Brake
    ]
    probabilities = [.35, .3, .3, .05]  # Probabilities for each action

    # Select a random action based on the defined probabilities
    selected_action = np.random.choice(len(actions), p=probabilities)
    return actions[selected_action]


def collect_episode(env_name, max_steps, episode_id, worker_id, output_dir):
    """
    Collect data for a single episode and write it to an HDF5 file.

    Args:
        env_name (str): The Gym environment identifier
        max_steps (int): Maximum number of steps per episode
        episode_id (int): The episode's unique identifier
        worker_id (int): The worker's unique identifier
        output_dir (str): Directory to store episode files
    """
    # Initialize lists to store episode data
    episode_images = []
    episode_actions = []
    episode_rewards = []
    episode_dones = []

    env = gym.make(env_name, render_mode='rgb_array')
    obs, _ = env.reset()

    action = None
    reward = done = truncated = info = None
    resized_image = None

    for step in range(max_steps):
        # Process and store the observation
        resized_image = resize_obs(obs)
        episode_images.append(resized_image)

        # Generate action (new pseudo-random action every 20 steps)
        if step % 20 == 0:
            action = random_action(step)
        episode_actions.append(action)

        # Execute action and store results
        obs, reward, done, truncated, info = env.step(action)
        episode_rewards.append(reward)
        episode_dones.append(done or truncated)

        # Reset if episode terminates early
        if done or truncated:
            obs, _ = env.reset()

    # Convert lists to NumPy arrays
    episode_images = np.array(episode_images, dtype=np.uint8)
    episode_actions = np.array(episode_actions, dtype=np.float32)
    episode_rewards = np.array(episode_rewards, dtype=np.float32)
    episode_dones = np.array(episode_dones, dtype=bool)

    # Define the episode file path
    episode_filename = f'worker_{worker_id}_episode_{episode_id}.h5'
    episode_path = os.path.join(output_dir, episode_filename)

    # Write the episode data to an HDF5 file
    with h5py.File(episode_path, 'w') as h5f:
        h5f.create_dataset('images', data=episode_images, dtype='uint8')
        h5f.create_dataset('actions', data=episode_actions, dtype='float32')
        h5f.create_dataset('rewards', data=episode_rewards, dtype='float32')
        h5f.create_dataset('dones', data=episode_dones, dtype='bool')

    # Clean up memory
    env.close()
    del episode_images, episode_actions, episode_rewards, episode_dones
    del resized_image, action, reward, done, truncated, info, obs, env
    gc.collect()  # Explicitly trigger garbage collection


def collect_data_worker(args):
    """
    Worker function to collect multiple episodes and write each to a separate file.

    Args:
        args: Tuple containing (env_name, num_episodes, max_steps, output_dir, worker_id)
    """
    env_name, num_episodes, max_steps, output_dir, worker_id = args

    for ep in range(num_episodes):
        collect_episode(env_name, max_steps, ep, worker_id, output_dir)
        print(f"Worker {worker_id}: Episode ({ep+1}/{num_episodes}) completed")

    print(f"Worker {worker_id}: Completed {num_episodes} episodes.")


def collect_data(env_name='CarRacing-v3', num_episodes=100, max_steps=1000,
                 output_dir='episodes_data', num_workers=None):
    """
    Collect data from the environment and store each episode in a separate HDF5 file.

    Args:
        env_name (str): Name of the Gym environment
        num_episodes (int): Total number of episodes to generate
        max_steps (int): Maximum steps per episode
        output_dir (str): Directory to store episode files
        num_workers (int, optional): Number of worker processes. Defaults to CPU count - 1
    """
    if num_episodes <= 0:
        raise ValueError("num_episodes must be a positive integer")
    if max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    if num_workers is not None and num_workers <= 0:
        raise ValueError("num_workers must be a positive integer")
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)
    num_workers = max(1, min(num_workers, num_episodes))

    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Determine episodes per worker
    episodes_per_worker = num_episodes // num_workers
    remaining_episodes = num_episodes % num_workers

    # Prepare arguments for each worker
    worker_args = []
    for i in range(num_workers):
        worker_episodes = episodes_per_worker + (1 if i < remaining_episodes else 0)
        args = (env_name, worker_episodes, max_steps, output_dir, i)
        worker_args.append(args)

    # Use Pool for multiprocessing with controlled number of workers
    # Spawn has identical semantics on macOS, Windows, and Linux. Worker
    # functions live in this import-safe module so children can resolve them.
    with get_context("spawn").Pool(processes=num_workers) as pool:
        list(pool.imap_unordered(collect_data_worker, worker_args))

    print("Data collection completed.")
