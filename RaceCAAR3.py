import argparse
import os
from functools import partial

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from racecaar_env import _create_env


def enable_determinism(seed: int) -> None:
    set_random_seed(seed)
    torch.use_deterministic_algorithms(True)


def build_vec_env(
    num_envs: int = 8,
    render_mode: str | None = None,
    use_subproc: bool = True,
    fixed_seeds: list[int] | None = None,
    target_laps: int = 1,
    is_eval: bool = False,
):
    env_fns = [
        partial(
            _create_env,
            seed=100 + i,
            render_mode=render_mode,
            fixed_seeds=fixed_seeds,
            target_laps=target_laps,
            is_eval=is_eval,
        )
        for i in range(num_envs)
    ]
    vec_env = SubprocVecEnv(env_fns) if (use_subproc and num_envs > 1) else DummyVecEnv(env_fns)
    return VecMonitor(vec_env)


def train(
    total_timesteps: int = 150_000,
    num_envs: int = 8,
    watch_every: int = 0,
    use_subproc: bool = True,
    fixed_seeds: list[int] | None = None,
    model_path: str = "ppo_tire_11d",
    seed: int = 42,
) -> None:
    torch.set_num_threads(1)
    enable_determinism(seed)

    train_env = build_vec_env(
        num_envs=num_envs,
        render_mode=None,
        use_subproc=use_subproc,
        fixed_seeds=fixed_seeds,
        target_laps=2,
        is_eval=False,
    )
    print(
        f"Training started | Obs: {train_env.observation_space.shape} | "
        f"Action: {train_env.action_space.shape} | Envs: {num_envs}"
    )

    callbacks = []
    eval_env = None
    if watch_every > 0:
        eval_env = build_vec_env(
            num_envs=1,
            render_mode="human",
            use_subproc=False,
            fixed_seeds=fixed_seeds,
            target_laps=1,
            is_eval=True,
        )
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path="./best_model/",
                eval_freq=max(watch_every // num_envs, 1),
                n_eval_episodes=1,
                deterministic=True,
                render=True,
            )
        )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        seed=seed,
        device="cpu",
        verbose=1,
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=callbacks)
    except KeyboardInterrupt:
        print("\nTraining interrupted early — saving current weights...")
    finally:
        model.save(model_path)
        print(f"Saved model to {os.path.abspath(model_path + '.zip')}")
        train_env.close()
        if eval_env is not None:
            eval_env.close()


def evaluate(
    model_path: str = "ppo_tire_11d",
    fixed_seeds: list[int] | None = None,
    episodes: int = 1,
    target_laps: int = 3,
    seed: int = 42,
) -> None:
    enable_determinism(seed)

    vec_env = build_vec_env(
        num_envs=1,
        render_mode="human",
        use_subproc=False,
        fixed_seeds=fixed_seeds,
        target_laps=target_laps,
        is_eval=True,
    )
    model = PPO.load(model_path, device="cpu")
    print(f"Loaded: {os.path.abspath(model_path + '.zip')} | Model obs shape: {model.observation_space.shape}")

    try:
        for ep in range(1, episodes + 1):
            obs = vec_env.reset()
            total_reward = 0.0
            steps = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, rewards, dones, _ = vec_env.step(action)
                total_reward += float(rewards[0])
                steps += 1
                if dones[0]:
                    print(f"Episode {ep} ({target_laps} laps) | Steps: {steps} | Total Reward: {total_reward:.2f}")
                    break
    finally:
        vec_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RaceCAAR 11-D Tire-Aware PPO")
    parser.add_argument("--eval", action="store_true", help="Watch the trained car drive.")
    parser.add_argument("--steps", type=int, default=150_000, help="Total training agent steps.")
    parser.add_argument("--envs", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--watch-every", type=int, default=0, help="Render 1 episode every N steps (0 = headless).")
    parser.add_argument("--laps", type=int, default=3, help="Number of laps per eval episode.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Fixed track seed(s).")
    parser.add_argument("--random-tracks", action="store_true", help="Train on random tracks every episode.")
    parser.add_argument("--fast-start", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv.")
    parser.add_argument("--model", type=str, default="ppo_tire_11d", help="Model path without .zip.")
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    args = parser.parse_args()

    track_seeds = None if args.random_tracks else args.seeds

    if args.eval:
        evaluate(model_path=args.model, fixed_seeds=track_seeds, target_laps=args.laps, seed=args.seed)
    else:
        train(
            total_timesteps=args.steps,
            num_envs=args.envs,
            watch_every=args.watch_every,
            use_subproc=not args.fast_start,
            fixed_seeds=track_seeds,
            model_path=args.model,
            seed=args.seed,
        )