import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces
from gymnasium.envs.box2d.car_racing import WINDOW_H, WINDOW_W


class StaticTopDownRenderWrapper(gym.Wrapper):
    """Locks the CarRacing-v3 camera to a static, zoomed-out full-track view with a Tire Life HUD."""

    def __init__(self, env: gym.Env, margin: float = 25.0):
        super().__init__(env)
        self.margin = margin
        self._zoom = 1.0
        self._trans = (WINDOW_W / 2.0, WINDOW_H / 2.0)
        self._font = None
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

    def _render_tire_hud(self, surf: pygame.Surface) -> None:
        if self._font is None:
            self._font = pygame.font.SysFont("consolas", 18, bold=True)

        pct = float(getattr(self.env.unwrapped, "tire_life_pct", 100.0))

        if pct > 60.0:
            bar_color = (46, 204, 113)
        elif pct > 30.0:
            bar_color = (241, 196, 15)
        else:
            bar_color = (231, 76, 60)

        box_w, box_h = 190, 52
        x = WINDOW_W - box_w - 14
        y = 14
        pygame.draw.rect(surf, (20, 20, 20), (x, y, box_w, box_h), border_radius=6)
        pygame.draw.rect(surf, (90, 90, 90), (x, y, box_w, box_h), width=1, border_radius=6)

        text_surf = self._font.render(f"TIRE LIFE: {pct:5.1f}%", True, (240, 240, 240))
        surf.blit(text_surf, (x + 10, y + 6))

        bar_x, bar_y = x + 10, y + 32
        bar_w, bar_h = box_w - 20, 10
        pygame.draw.rect(surf, (60, 60, 60), (bar_x, bar_y, bar_w, bar_h), border_radius=3)
        fill_w = int(bar_w * (pct / 100.0))
        if fill_w > 0:
            pygame.draw.rect(surf, bar_color, (bar_x, bar_y, fill_w, bar_h), border_radius=3)

    def _static_render(self, mode: str):
        unwrapped = self.env.unwrapped
        if unwrapped.screen is None and mode == "human":
            pygame.init()
            pygame.display.init()
            unwrapped.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        if unwrapped.clock is None:
            unwrapped.clock = pygame.time.Clock()

        unwrapped.surf = pygame.Surface((WINDOW_W, WINDOW_H))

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
        self._render_tire_hud(unwrapped.surf)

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
    """Captures wheel skid-mark events on every Box2D tick and degrades road grip down to `min_grip`."""

    def __init__(self, env: gym.Env, wear_per_wheel_skid: float = 0.0006, min_grip: float = 0.2):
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

        unwrapped = self.env.unwrapped
        unwrapped.tire_health = 1.0
        unwrapped.step_skids = 0
        self._update_tire_pct()

        self._base_frictions = [tile.road_friction for tile in unwrapped.road]
        info["tire_health"] = self.tire_health
        info["total_skid_ticks"] = self.total_skid_ticks
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        unwrapped = self.env.unwrapped

        skidding_wheels = sum(
            1 for w in unwrapped.car.wheels if getattr(w, "skid_particle", None) is not None
        )

        if skidding_wheels > 0:
            self.total_skid_ticks += skidding_wheels
            new_health = max(self.min_grip, self.tire_health - self.wear_per_wheel_skid * skidding_wheels)

            if new_health < self.tire_health:
                self.tire_health = new_health
                self._update_tire_pct()
                for tile, base_f in zip(unwrapped.road, self._base_frictions):
                    tile.road_friction = base_f * self.tire_health

        unwrapped.tire_health = self.tire_health
        unwrapped.step_skids = getattr(unwrapped, "step_skids", 0) + skidding_wheels

        info["tire_health"] = self.tire_health
        info["total_skid_ticks"] = self.total_skid_ticks
        return obs, reward, terminated, truncated, info

    def _update_tire_pct(self) -> float:
        span = max(1.0 - self.min_grip, 1e-6)
        pct = ((self.tire_health - self.min_grip) / span) * 100.0
        pct = float(np.clip(pct, 0.0, 100.0))
        self.env.unwrapped.tire_life_pct = pct
        return pct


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
    """Skips initial zoom frames, repeats actions `skip` times, and optionally truncates off-track stalls."""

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
    Replaces pixel observations with an 11-D kinematic + track-lookahead + tire_health vector,
    simplifies actions to 2-D [steer, throttle], and adds corner-speed + skid reward shaping.
    """

    def __init__(self, env: gym.Env, fixed_seeds: list[int] | None = None, terminate_offtrack: bool = True):
        super().__init__(env)
        self.fixed_seeds = fixed_seeds
        self.terminate_offtrack = terminate_offtrack
        self._seed_idx = 0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)

    def reset(self, **kwargs):
        if self.fixed_seeds:
            kwargs["seed"] = self.fixed_seeds[self._seed_idx % len(self.fixed_seeds)]
            self._seed_idx += 1
        _, info = self.env.reset(**kwargs)
        return self._get_state_obs(), info

    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], -1.0, 1.0))

        gas = max(throttle, 0.0) * 0.8
        brake = max(-throttle, 0.0) * 0.5

        _, reward, terminated, truncated, info = self.env.step(
            np.array([steer, gas, brake], dtype=np.float32)
        )
        obs = self._get_state_obs()

        fwd_speed, lat_speed, _, _, lat_offset, heading_err = obs[:6]
        upcoming_curve = float(np.max(np.abs(obs[6:10])))

        safe_speed = max(0.25, 1.0 - 1.8 * upcoming_curve)
        overspeed_pen = 0.5 * max(0.0, fwd_speed - safe_speed)

        shaping = (
            0.3 * fwd_speed * np.cos(heading_err * np.pi)
            - overspeed_pen
            - 0.25 * abs(lat_offset)
            - 0.1 * abs(lat_speed)
        )
        reward = float(reward) + float(shaping)

        if abs(lat_offset) > 0.70:
            reward -= 1.0 * (abs(lat_offset) - 0.70)

        if abs(lat_offset) > 1.20:
            reward -= 5.0
            if self.terminate_offtrack:
                truncated = True

        step_skids = int(getattr(self.env.unwrapped, "step_skids", 0))
        self.env.unwrapped.step_skids = 0
        reward -= 0.02 * step_skids

        return obs, reward, terminated, truncated, info

    def _get_state_obs(self) -> np.ndarray:
        car = self.env.unwrapped.car
        track = self.env.unwrapped.track
        hull = car.hull

        px, py = hull.position.x, hull.position.y
        vx, vy = hull.linearVelocity.x, hull.linearVelocity.y
        angle = hull.angle
        fwd_x, fwd_y = -np.sin(angle), np.cos(angle)
        right_x, right_y = np.cos(angle), np.sin(angle)

        fwd_speed = (vx * fwd_x + vy * fwd_y) / 50.0
        lat_speed = (vx * right_x + vy * right_y) / 20.0
        ang_vel = hull.angularVelocity / 5.0
        steer_angle = car.wheels[0].joint.angle

        track_xy = np.array([[t[2], t[3]] for t in track], dtype=np.float32)
        dists = (track_xy[:, 0] - px) ** 2 + (track_xy[:, 1] - py) ** 2
        idx = int(np.argmin(dists))
        _, beta, tx, ty = track[idx]

        heading_err = np.arctan2(np.sin(angle - beta), np.cos(angle - beta)) / np.pi
        dx, dy = px - tx, py - ty
        lat_offset = (dx * np.cos(beta) + dy * np.sin(beta)) / 10.0

        n_tiles = len(track)
        lookaheads = []
        for step in (4, 8, 14, 22):
            future_beta = track[(idx + step) % n_tiles][1]
            lookaheads.append(
                np.arctan2(np.sin(future_beta - beta), np.cos(future_beta - beta)) / np.pi
            )

        tire_health = float(getattr(self.env.unwrapped, "tire_health", 1.0))
        return np.array(
            [fwd_speed, lat_speed, ang_vel, steer_angle, lat_offset, heading_err, *lookaheads, tire_health],
            dtype=np.float32,
        )


def _create_env(
    seed: int,
    render_mode: str | None = None,
    fixed_seeds: list[int] | None = None,
    target_laps: int = 1,
    is_eval: bool = False,
):
    env = gym.make(
        "CarRacing-v3",
        continuous=True,
        render_mode=render_mode,
        lap_complete_percent=0.95,
        domain_randomize=False,
        disable_env_checker=True,
        max_episode_steps=2000 * target_laps,
    )
    if render_mode is None:
        env.unwrapped._render = lambda mode: None
    else:
        env = StaticTopDownRenderWrapper(env, margin=25.0)

    env = MultiLapWrapper(env, target_laps=target_laps)
    env = TireWearWrapper(env, wear_per_wheel_skid=0.0006, min_grip=0.2)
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