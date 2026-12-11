import argparse
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor


class CarRacingPrepWrapper(gym.Wrapper):
    """
    1. Skips the 50-frame initial camera zoom-in on reset.
    2. Repeats each action `skip` times for 4x faster stepping.
    3. Truncates episodes early if the car stays off-track / stationary.
    """

    def __init__(self, env: gym.Env, skip: int = 4, zoom_frames: int = 50, max_neg_steps: int = 25):
        super().__init__(env)
        self.skip = skip
        self.zoom_frames = zoom_frames
        self.max_neg_steps = max_neg_steps
        self.neg_streak = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.neg_streak = 0
        noop = np.zeros(self.env.action_space.shape, dtype=np.float32)
        for _ in range(self.zoom_frames):
            obs, _, terminated, truncated, info = self.env.step(noop)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break

        if total_reward < 0:
            self.neg_streak += 1
        else:
            self.neg_streak = 0

        if self.neg_streak >= self.max_neg_steps:
            truncated = True

        return obs, total_reward, terminated, truncated, info


class VectorCarRacingWrapper(gym.Wrapper):
    """
    Replaces pixel observations with a 10-D kinematic + track-lookahead vector
    and simplifies the action space to 2-D [steer, throttle].
    """

    def __init__(self, env: gym.Env, fixed_seeds: list[int] | None = None):
        super().__init__(env)
        self.fixed_seeds = fixed_seeds
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)

    def reset(self, **kwargs):
        if self.fixed_seeds:
            kwargs["seed"] = int(np.random.choice(self.fixed_seeds))
        _, info = self.env.reset(**kwargs)
        return self._get_state_obs(), info

    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], -1.0, 1.0))
        # Cap initial gas slightly so the car doesn't instantly break rear traction
        gas = max(throttle, 0.0) * 0.8
        brake = max(-throttle, 0.0) * 0.5

        _, reward, terminated, truncated, info = self.env.step(
            np.array([steer, gas, brake], dtype=np.float32)
        )
        obs = self._get_state_obs()

        fwd_speed, lat_speed, _, _, lat_offset, heading_err = obs[:6]
        upcoming_curve = float(np.max(np.abs(obs[6:])))  # Sharpest turn ahead (radians)

        # Lower target speed as upcoming curvature increases
        safe_speed = max(0.25, 1.0 - 1.8 * upcoming_curve)
        overspeed_pen = 0.5 * max(0.0, fwd_speed - safe_speed)

        # Dense shaping: reward aligned forward speed, penalize off-center & sliding
        shaping = (
            0.3 * fwd_speed * np.cos(heading_err)
            - overspeed_pen
            - 0.25 * abs(lat_offset)
            - 0.1 * abs(lat_speed)
        )
        reward = float(reward) + float(shaping)

        # Road edge is ~0.67 (6.67 Box2D units / 10.0); cut off-track episodes immediately
        if abs(lat_offset) > 0.85:
            reward -= 5.0
            truncated = True

        return obs, reward, terminated, truncated, info
    
    def _get_state_obs(self) -> np.ndarray:
        car = self.env.unwrapped.car
        track = self.env.unwrapped.track
        hull = car.hull

        # Car kinematics in car-local frame
        px, py = hull.position.x, hull.position.y
        vx, vy = hull.linearVelocity.x, hull.linearVelocity.y
        angle = hull.angle
        fwd_x, fwd_y = -np.sin(angle), np.cos(angle)
        right_x, right_y = np.cos(angle), np.sin(angle)

        fwd_speed = (vx * fwd_x + vy * fwd_y) / 50.0
        lat_speed = (vx * right_x + vy * right_y) / 20.0
        ang_vel = hull.angularVelocity / 5.0
        steer_angle = car.wheels[0].joint.angle

        # Nearest track tile
        track_xy = np.array([[t[2], t[3]] for t in track], dtype=np.float32)
        dists = (track_xy[:, 0] - px) ** 2 + (track_xy[:, 1] - py) ** 2
        idx = int(np.argmin(dists))
        _, beta, tx, ty = track[idx]

        # Track alignment: heading error & signed lateral offset
        # heading_err = np.arctan2(np.sin(angle - beta), np.cos(angle - beta))
        heading_err = np.arctan2(np.sin(angle - beta), np.cos(angle - beta)) / np.pi
        dx, dy = px - tx, py - ty
        lat_offset = (dx * np.cos(beta) + dy * np.sin(beta)) / 10.0

        # Lookahead curvature at +3, +6, +10, +15 tiles
        n_tiles = len(track)
        lookaheads = []
        for step in (4, 8, 14, 22):
            future_beta = track[(idx + step) % n_tiles][1]
            # lookaheads.append(np.arctan2(np.sin(future_beta - beta), np.cos(future_beta - beta)))
            lookaheads.append(
                np.arctan2(np.sin(future_beta - beta), np.cos(future_beta - beta)) / np.pi
            )

            
        return np.array(
            [fwd_speed, lat_speed, ang_vel, steer_angle, lat_offset, heading_err, *lookaheads],
            dtype=np.float32,
        )


class MultiLapWrapper(gym.Wrapper):
    """Allows an episode to continue for `target_laps` by resetting visited tiles on each lap."""

    def __init__(self, env: gym.Env, target_laps: int = 1):
        super().__init__(env)
        self.target_laps = target_laps
        self.laps_completed = 0

    def reset(self, **kwargs):
        self.laps_completed = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated and self.target_laps > 1:
            unwrapped = self.env.unwrapped
            lap_done = unwrapped.new_lap or (
                unwrapped.tile_visited_count >= len(unwrapped.track) * unwrapped.lap_complete_percent
            )
            if lap_done:
                self.laps_completed += 1
                info["laps_completed"] = self.laps_completed

                if self.laps_completed < self.target_laps:
                    # Reset track tiles so the car can score rewards on the next lap
                    unwrapped.tile_visited_count = 0
                    unwrapped.new_lap = False
                    for tile in unwrapped.road:
                        tile.road_visited = False
                    terminated = False

        return obs, reward, terminated, truncated, info

    
def make_env(seed: int, render_mode: str | None = None, fixed_seeds: list[int] | None = None, target_laps: int = 1):
    def _init():
        env = gym.make(
            "CarRacing-v3",
            continuous=True,
            render_mode=render_mode,
            lap_complete_percent=0.95,
            domain_randomize=False,
            disable_env_checker=True,  # Silences the warning & removes per-step checker overhead
            max_episode_steps=5000 * target_laps,
        )
        # Skip offscreen 96x96 Pygame drawing during headless vector training
        if render_mode is None:
            env.unwrapped._render = lambda mode: None
        # Hook your custom stateful tire-wear wrapper directly above this line later
        env = MultiLapWrapper(env, target_laps=target_laps)
        env = CarRacingPrepWrapper(env, skip=4, zoom_frames=50, max_neg_steps=25)
        env = VectorCarRacingWrapper(env, fixed_seeds=fixed_seeds)
        env.reset(seed=seed)
        return env

    return _init


def build_vec_env(
    num_envs: int = 4,
    render_mode: str | None = None,
    use_subproc: bool = True,
    fixed_seeds: list[int] | None = None,
    target_laps: int = 1,
):
    env_fns = [make_env(seed=100 + i, render_mode=render_mode, fixed_seeds=fixed_seeds, target_laps=target_laps) for i in range(num_envs)]
    vec_env = SubprocVecEnv(env_fns) if (use_subproc and num_envs > 1) else DummyVecEnv(env_fns)
    return VecMonitor(vec_env)


def train(
    total_timesteps: int = 50_000,
    num_envs: int = 4,
    watch_every: int = 10_000,
    use_subproc: bool = True,
    fixed_seeds: list[int] | None = None,
    model_path: str = "ppo_racecaar_vec",
) -> None:
    train_env = build_vec_env(
        num_envs=num_envs, render_mode=None, use_subproc=use_subproc, fixed_seeds=fixed_seeds
    )
    print(f"Training started | Obs: {train_env.observation_space.shape} | Action: {train_env.action_space.shape} | Envs: {num_envs}")

    callbacks = []
    eval_env = None
    if watch_every > 0:
        eval_env = build_vec_env(
            num_envs=1, render_mode="human", use_subproc=False, fixed_seeds=fixed_seeds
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

    # For a tiny 10-D MLP, CPU avoids GPU transfer overhead and trains faster than CUDA
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,          # Keeps steering exploration active without SDE bias
        device="cpu",
        verbose=1,
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=callbacks)
        model.save(model_path)
        print(f"Saved final model to {model_path}.zip")
    finally:
        train_env.close()
        if eval_env is not None:
            eval_env.close()


def evaluate(model_path: str = "ppo_racecaar_vec", fixed_seeds: list[int] | None = None, episodes: int = 1, target_laps: int = 3) -> None:
    vec_env = build_vec_env(num_envs=1, render_mode="human", use_subproc=False, fixed_seeds=fixed_seeds, target_laps=target_laps)
    model = PPO.load(model_path, device="cpu")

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
    parser = argparse.ArgumentParser(description="RaceCAAR Fast State-Vector PPO Baseline")
    parser.add_argument("--eval", action="store_true", help="Watch the trained car drive.")
    parser.add_argument("--steps", type=int, default=50_000, help="Total training agent steps.")
    parser.add_argument("--envs", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--watch-every", type=int, default=10_000, help="Render 1 episode every N steps (0 = headless).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Fixed track seed(s) for fast convergence.")
    parser.add_argument("--random-tracks", action="store_true", help="Train on random tracks every episode.")
    parser.add_argument("--fast-start", action="store_true", help="Use DummyVecEnv (no multiprocessing spawn delay).")
    parser.add_argument("--model", type=str, default="ppo_racecaar_vec", help="Model path without .zip.")
    parser.add_argument("--laps", type=int, default=3, help="Number of laps per eval episode.")
    args = parser.parse_args()

    track_seeds = None if args.random_tracks else args.seeds

    if args.eval:
        evaluate(model_path=args.model, fixed_seeds=track_seeds)
    else:
        train(
            total_timesteps=args.steps,
            num_envs=args.envs,
            watch_every=args.watch_every,
            use_subproc=not args.fast_start,
            fixed_seeds=track_seeds,
            model_path=args.model,
        )