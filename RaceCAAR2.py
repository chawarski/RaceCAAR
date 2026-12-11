import argparse
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
import pygame
from gymnasium.envs.box2d.car_racing import WINDOW_H, WINDOW_W


class StaticTopDownRenderWrapper(gym.Wrapper):
    """Locks the CarRacing-v3 camera to a static, zoomed-out full-track view."""

    def __init__(self, env: gym.Env, margin: float = 25.0):
        super().__init__(env)
        self.margin = margin
        self._zoom = 1.0
        self._trans = (WINDOW_W / 2.0, WINDOW_H / 2.0)

        # Override the internal Pygame renderer on the unwrapped env
        self.env.unwrapped._render = self._static_render

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._compute_track_camera()
        return obs, info

    def _compute_track_camera(self) -> None:
        track = self.env.unwrapped.track
        xs = [t[2] for t in track]
        ys = [t[3] for t in track]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0

        span_x = (max_x - min_x) + 2.0 * self.margin
        span_y = (max_y - min_y) + 2.0 * self.margin

        self._zoom = min(WINDOW_W / span_x, WINDOW_H / span_y)
        self._trans = (
            WINDOW_W / 2.0 - cx * self._zoom,
            WINDOW_H / 2.0 - cy * self._zoom,
        )

    def _static_render(self, mode: str):
        unwrapped = self.env.unwrapped
        if unwrapped.screen is None and mode == "human":
            pygame.init()
            pygame.display.init()
            unwrapped.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        if unwrapped.clock is None:
            unwrapped.clock = pygame.time.Clock()

        unwrapped.surf = pygame.Surface((WINDOW_W, WINDOW_H))

        # Draw road + car (including skid marks) with static zoom, center, and 0 rotation
        unwrapped._render_road(self._zoom, self._trans, 0.0)
        unwrapped.car.draw(
            unwrapped.surf,
            self._zoom,
            self._trans,
            0.0,
            mode not in ["state_pixels_list", "state_pixels"],
        )
        unwrapped.surf = pygame.transform.flip(unwrapped.surf, False, True)
        unwrapped._render_indicators(WINDOW_W, WINDOW_H)

        if mode == "human":
            pygame.event.pump()
            unwrapped.clock.tick(unwrapped.metadata["render_fps"])
            unwrapped.screen.blit(unwrapped.surf, (0, 0))
            pygame.display.flip()
            return None

        return np.transpose(
            np.array(pygame.surfarray.pixels3d(unwrapped.surf)), axes=(1, 0, 2)
        )


class TireWearWrapper(gym.Wrapper):
    """
    Captures wheel skid-mark events on every Box2D physics tick and degrades
    road grip (tile.road_friction) down to `min_grip`.
    """

    def __init__(self, env: gym.Env, wear_per_wheel_skid: float = 0.0005, min_grip: float = 0.4):
        super().__init__(env)
        self.wear_per_wheel_skid = wear_per_wheel_skid
        self.min_grip = min_grip
        self.tire_health = 1.0
        self.total_skid_ticks = 0
        self._base_frictions: list[float] = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.tire_health = 1.0
        self.total_skid_ticks = 0

        # Cache each road tile's initial friction (typically 1.0)
        unwrapped = self.env.unwrapped
        self._base_frictions = [tile.road_friction for tile in unwrapped.road]
        info["tire_health"] = self.tire_health
        info["total_skid_ticks"] = self.total_skid_ticks
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        unwrapped = self.env.unwrapped

        # Count how many of the 4 wheels are currently laying down skid marks
        skidding_wheels = sum(
            1 for w in unwrapped.car.wheels if getattr(w, "skid_particle", None) is not None
        )

        if skidding_wheels > 0:
            self.total_skid_ticks += skidding_wheels
            new_health = max(self.min_grip, self.tire_health - self.wear_per_wheel_skid * skidding_wheels)

            # Only loop over road tiles when grip actually changes
            if new_health < self.tire_health:
                self.tire_health = new_health
                for tile, base_f in zip(unwrapped.road, self._base_frictions):
                    tile.road_friction = base_f * self.tire_health

        info["tire_health"] = self.tire_health
        info["total_skid_ticks"] = self.total_skid_ticks
        return obs, reward, terminated, truncated, info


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
                if self.env.render_mode == "human":
                    print(f"  -> Completed lap {self.laps_completed}/{self.target_laps}")
                info["laps_completed"] = self.laps_completed

                if self.laps_completed < self.target_laps:
                    unwrapped.tile_visited_count = 0
                    unwrapped.new_lap = False
                    for tile in unwrapped.road:
                        tile.road_visited = False
                    terminated = False

        return obs, reward, terminated, truncated, info


class CarRacingPrepWrapper(gym.Wrapper):
    """
    1. Skips the 50-frame initial camera zoom-in on reset.
    2. Repeats each action `skip` times for 4x faster stepping.
    3. Truncates episodes early during training if the car stays off-track / stationary.
    """

    def __init__(self, env: gym.Env, skip: int = 4, zoom_frames: int = 50, max_neg_steps: int | None = 25):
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

        if self.max_neg_steps is not None:
            self.neg_streak = self.neg_streak + 1 if total_reward < 0 else 0
            if self.neg_streak >= self.max_neg_steps:
                truncated = True

        return obs, total_reward, terminated, truncated, info


class VectorCarRacingWrapper(gym.Wrapper):
    """
    Replaces pixel observations with a normalized 10-D kinematic + track-lookahead vector,
    simplifies actions to 2-D [steer, throttle], and adds corner-speed reward shaping.
    """

    def __init__(self, env: gym.Env, fixed_seeds: list[int] | None = None, terminate_offtrack: bool = True):
        super().__init__(env)
        self.fixed_seeds = fixed_seeds
        self.terminate_offtrack = terminate_offtrack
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

        gas = max(throttle, 0.0) * 0.8
        # Cap brake at 0.5 to prevent wheel lockup / understeer
        brake = max(-throttle, 0.0) * 0.5

        _, reward, terminated, truncated, info = self.env.step(
            np.array([steer, gas, brake], dtype=np.float32)
        )
        obs = self._get_state_obs()

        fwd_speed, lat_speed, _, _, lat_offset, heading_err = obs[:6]
        upcoming_curve = float(np.max(np.abs(obs[6:])))

        # Reduce target speed as upcoming curvature increases (scaled for angles / pi)
        safe_speed = max(0.25, 1.0 - 1.8 * upcoming_curve)
        overspeed_pen = 0.5 * max(0.0, fwd_speed - safe_speed)

        shaping = (
            0.3 * fwd_speed * np.cos(heading_err * np.pi)
            - overspeed_pen
            - 0.25 * abs(lat_offset)
            - 0.1 * abs(lat_speed)
        )
        reward = float(reward) + float(shaping)

        # if abs(lat_offset) > 0.85:
        #     reward -= 5.0
        #     if self.terminate_offtrack:
        #         truncated = True

        # Penalize dipping onto the grass (road edge is ~0.67), but allow recovery up to 1.20
        if abs(lat_offset) > 0.70:
            reward -= 1.0 * (abs(lat_offset) - 0.70)

        if abs(lat_offset) > 1.20:
            reward -= 5.0
            if self.terminate_offtrack:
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

        # Track alignment normalized to [-1, 1]
        heading_err = np.arctan2(np.sin(angle - beta), np.cos(angle - beta)) / np.pi
        dx, dy = px - tx, py - ty
        lat_offset = (dx * np.cos(beta) + dy * np.sin(beta)) / 10.0

        # Extended lookahead curvature (+4, +8, +14, +22 tiles), normalized to [-1, 1]
        n_tiles = len(track)
        lookaheads = []
        for step in (4, 8, 14, 22):
            future_beta = track[(idx + step) % n_tiles][1]
            lookaheads.append(
                np.arctan2(np.sin(future_beta - beta), np.cos(future_beta - beta)) / np.pi
            )

        return np.array(
            [fwd_speed, lat_speed, ang_vel, steer_angle, lat_offset, heading_err, *lookaheads],
            dtype=np.float32,
        )


def make_env(
    seed: int,
    render_mode: str | None = None,
    fixed_seeds: list[int] | None = None,
    target_laps: int = 1,
    is_eval: bool = False,
):
    def _init():
        env = gym.make(
            "CarRacing-v3",
            continuous=True,
            render_mode=render_mode,
            lap_complete_percent=0.95,
            domain_randomize=False,
            disable_env_checker=True,
            max_episode_steps=2000 * target_laps,
        )
        # Skip offscreen 96x96 Pygame drawing during headless vector training
        if render_mode is None:
            env.unwrapped._render = lambda mode: None
        else:
            env = StaticTopDownRenderWrapper(env, margin=25.0)

        # Hook your custom stateful tire-wear wrapper directly above this line later
        env = MultiLapWrapper(env, target_laps=target_laps)
        env = TireWearWrapper(env, wear_per_wheel_skid=0.0001, min_grip=0.2)
        
        env = CarRacingPrepWrapper(
            env,
            skip=4,
            zoom_frames=50,
            max_neg_steps=None if is_eval else 25,
        )
        env = VectorCarRacingWrapper(
            env,
            fixed_seeds=fixed_seeds,
            terminate_offtrack=not is_eval,
        )
        env.reset(seed=seed)
        return env

    return _init


def build_vec_env(
    num_envs: int = 8,
    render_mode: str | None = None,
    use_subproc: bool = True,
    fixed_seeds: list[int] | None = None,
    target_laps: int = 1,
    is_eval: bool = False,
):
    env_fns = [
        make_env(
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
    model_path: str = "ppo_racecaar_vec",
) -> None:
    torch.set_num_threads(1)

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


def evaluate(
    model_path: str = "ppo_racecaar_vec",
    fixed_seeds: list[int] | None = None,
    episodes: int = 1,
    target_laps: int = 3,
) -> None:
    vec_env = build_vec_env(
        num_envs=1,
        render_mode="human",
        use_subproc=False,
        fixed_seeds=fixed_seeds,
        target_laps=target_laps,
        is_eval=True,
    )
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
    parser.add_argument("--steps", type=int, default=150_000, help="Total training agent steps.")
    parser.add_argument("--envs", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--watch-every", type=int, default=0, help="Render 1 episode every N steps (0 = headless).")
    parser.add_argument("--laps", type=int, default=3, help="Number of laps per eval episode.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Fixed track seed(s) for fast convergence.")
    parser.add_argument("--random-tracks", action="store_true", help="Train on random tracks every episode.")
    parser.add_argument("--fast-start", action="store_true", help="Use DummyVecEnv (no multiprocessing spawn delay).")
    parser.add_argument("--model", type=str, default="ppo_racecaar_vec", help="Model path without .zip.")
    args = parser.parse_args()

    track_seeds = None if args.random_tracks else args.seeds

    if args.eval:
        evaluate(model_path=args.model, fixed_seeds=track_seeds, target_laps=args.laps)
    else:
        train(
            total_timesteps=args.steps,
            num_envs=args.envs,
            watch_every=args.watch_every,
            use_subproc=not args.fast_start,
            fixed_seeds=track_seeds,
            model_path=args.model,
        )