import math
import pygame
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class RacingEnv(gym.Env):

    metadata = {"render_modes": ["human", None], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()

        pygame.init()

        self.render_mode = render_mode

        # Window
        self.WIDTH = 800
        self.HEIGHT = 600

        # Track envelope (outer safe area the S-curve lives inside)
        self.TRACK_LEFT = 150
        self.TRACK_RIGHT = 650
        self.TRACK_TOP = 50
        self.TRACK_BOTTOM = 540

        # S-curve shape parameters
        self.TRACK_WIDTH = 110          # width of the drivable ribbon
        self.TRACK_MID_X = (self.TRACK_LEFT + self.TRACK_RIGHT) / 2
        self.TRACK_AMPLITUDE = 120      # how far the S bends left/right
        self.N_SAMPLES = 300            # resolution of the centerline

        # Car
        self.CAR_W = 26
        self.CAR_H = 42
        self.CAR_SPEED = 5

        # Colours
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (220, 50, 50)
        self.DARK_RED = (150, 25, 25)
        self.GREEN = (50, 200, 50)
        self.GRASS = (46, 125, 50)
        self.GRASS_DARK = (39, 110, 43)
        self.ASPHALT = (70, 70, 78)
        self.ASPHALT_LINE = (230, 200, 60)
        self.CURB_RED = (200, 40, 40)
        self.CURB_WHITE = (240, 240, 240)
        self.CHECKPOINT_COLOR = (80, 200, 255)
        self.GREY = (180, 180, 180)
        self.WINDOW_COLOR = (150, 220, 255)
        self.HEADLIGHT_COLOR = (255, 250, 200)

        # Reward shaping constants
        self.PROGRESS_REWARD_SCALE = 0.6
        self.OFFSET_PENALTY_SCALE = 0.08
        self.TIME_PENALTY = 0.05
        self.OFFTRACK_PENALTY = 15.0
        self.CHECKPOINT_REWARD = 10.0
        self.FINISH_REWARD = 250.0
        self.NUM_CHECKPOINTS = 8

        self.MAX_STEPS = 350
        self.STUCK_LIMIT = 30

        # Gym Spaces
        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=-1000,
            high=1000,
            shape=(5,),
            dtype=np.float32
        )

        # Display
        self.screen = None
        self.clock = None
        self.font = None

        if self.render_mode == "human":
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Racing Environment")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 18)

        # Outer safety walls (car is clamped inside this envelope, kept
        # around in case anything relies on colliding with them directly)
        self.left_wall = pygame.Rect(
            0,
            0,
            self.TRACK_LEFT,
            self.HEIGHT
        )

        self.right_wall = pygame.Rect(
            self.TRACK_RIGHT,
            0,
            self.WIDTH - self.TRACK_RIGHT,
            self.HEIGHT
        )

        # Build the S-shaped centerline + arc-length table + checkpoints
        self._build_track()

        # Finish line sits at the very end of the centerline
        finish_x = self.centerline[-1][0]
        self.finish_line = pygame.Rect(
            int(finish_x - self.TRACK_WIDTH / 2),
            self.TRACK_BOTTOM - 10,
            self.TRACK_WIDTH,
            10
        )

        self.reset()

    # ------------------------------------------------------------------
    # Track construction helpers
    # ------------------------------------------------------------------
    def _build_track(self):
       

        points = []
        for i in range(self.N_SAMPLES):
            t = i / (self.N_SAMPLES - 1)
            y = self.TRACK_TOP + t * (self.TRACK_BOTTOM - self.TRACK_TOP)
            x = self.TRACK_MID_X + self.TRACK_AMPLITUDE * math.sin(2 * math.pi * t)
            points.append((x, y))

        self.centerline = points

        cum_len = [0.0]
        for i in range(1, len(points)):
            dx = points[i][0] - points[i - 1][0]
            dy = points[i][1] - points[i - 1][1]
            cum_len.append(cum_len[-1] + math.hypot(dx, dy))

        self.cum_len = cum_len
        self.total_length = cum_len[-1]

        # Checkpoints: evenly spaced arc-length thresholds, last one == finish
        self.checkpoints = [
            self.total_length * (i / self.NUM_CHECKPOINTS)
            for i in range(1, self.NUM_CHECKPOINTS + 1)
        ]

    def _project_to_centerline(self, point):


        px, py = point
        best_dist2 = None
        best_progress = 0.0
        best_offset = 0.0
        best_angle = 0.0

        pts = self.centerline
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            segx, segy = bx - ax, by - ay
            seg_len2 = segx * segx + segy * segy
            if seg_len2 == 0:
                continue

            t = ((px - ax) * segx + (py - ay) * segy) / seg_len2
            t_clamped = max(0.0, min(1.0, t))

            proj_x = ax + t_clamped * segx
            proj_y = ay + t_clamped * segy

            dx, dy = px - proj_x, py - proj_y
            dist2 = dx * dx + dy * dy

            if best_dist2 is None or dist2 < best_dist2:
                best_dist2 = dist2
                seg_len = math.sqrt(seg_len2)
                best_progress = self.cum_len[i] + t_clamped * seg_len

                # signed lateral offset via 2D cross product
                cross = segx * dy - segy * dx
                best_offset = -cross / seg_len
                best_angle = math.atan2(segx, segy)

        return best_progress, best_offset, best_angle

    def _point_at_arclength(self, s):
       
        s = max(0.0, min(self.total_length, s))
        pts = self.centerline
        for i in range(len(pts) - 1):
            if self.cum_len[i + 1] >= s:
                seg_len = self.cum_len[i + 1] - self.cum_len[i]
                t = 0.0 if seg_len == 0 else (s - self.cum_len[i]) / seg_len
                ax, ay = pts[i]
                bx, by = pts[i + 1]
                x = ax + t * (bx - ax)
                y = ay + t * (by - ay)
                angle = math.atan2(bx - ax, by - ay)
                return (x, y), angle

        return pts[-1], 0.0

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        start_x, start_y = self.centerline[0]
        self.car_x = start_x - self.CAR_W / 2
        self.car_y = self.TRACK_TOP + 10

        self.prev_y = self.car_y

        car_center = (self.car_x + self.CAR_W / 2, self.car_y + self.CAR_H / 2)
        progress, _, _ = self._project_to_centerline(car_center)
        self.prev_progress = progress
        self.next_checkpoint_idx = 0
        self.steps = 0
        self.stuck_steps = 0

        return self.get_state(), {}

    def get_state(self):

        car_center = (self.car_x + self.CAR_W / 2, self.car_y + self.CAR_H / 2)
        progress, lateral_offset, tangent_angle = self._project_to_centerline(car_center)

        progress_normalized = progress / self.total_length
        lateral_offset_normalized = lateral_offset / (self.TRACK_WIDTH / 2)
        tangent_angle_normalized = tangent_angle / math.pi

        if self.next_checkpoint_idx < len(self.checkpoints):
            next_cp = self.checkpoints[self.next_checkpoint_idx]
            segment_len = self.total_length / self.NUM_CHECKPOINTS
            dist_to_next_checkpoint = (next_cp - progress) / max(segment_len, 1e-6)
        else:
            dist_to_next_checkpoint = 0.0

        checkpoints_remaining_normalized = (
            (self.NUM_CHECKPOINTS - self.next_checkpoint_idx) / self.NUM_CHECKPOINTS
        )

        return np.array([
            lateral_offset_normalized,
            progress_normalized,
            dist_to_next_checkpoint,
            tangent_angle_normalized,
            checkpoints_remaining_normalized
        ], dtype=np.float32)

    def get_reward(self):

        car_center = (self.car_x + self.CAR_W / 2, self.car_y + self.CAR_H / 2)
        progress, lateral_offset, _ = self._project_to_centerline(car_center)

        progress_delta = progress - self.prev_progress
        self.prev_progress = progress

        reward = progress_delta * self.PROGRESS_REWARD_SCALE

        offset_ratio = abs(lateral_offset) / (self.TRACK_WIDTH / 2)
        reward -= self.OFFSET_PENALTY_SCALE * offset_ratio

        reward -= self.TIME_PENALTY

        if progress_delta < 0.5:
            reward -= 0.5
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0

        # Checkpoint bonus
        if self.next_checkpoint_idx < len(self.checkpoints):
            next_cp = self.checkpoints[self.next_checkpoint_idx]
            if progress >= next_cp:
                reward += self.CHECKPOINT_REWARD
                self.next_checkpoint_idx += 1

        # Extra penalty if the car ended up off the track surface
        if offset_ratio > 1.0:
            reward -= self.OFFTRACK_PENALTY

        return reward

    def step(self, action):

        old_x = self.car_x
        old_y = self.car_y

        if action == 0:
            self.car_x -= self.CAR_SPEED

        elif action == 1:
            self.car_x += self.CAR_SPEED

        elif action == 2:
            self.car_y -= self.CAR_SPEED

        elif action == 3:
            self.car_y += self.CAR_SPEED

        # Keep inside the overall play area
        self.car_x = max(
            self.TRACK_LEFT,
            min(self.car_x, self.TRACK_RIGHT - self.CAR_W)
        )

        self.car_y = max(
            self.TRACK_TOP,
            min(self.car_y, self.TRACK_BOTTOM - self.CAR_H)
        )

        car = pygame.Rect(
            self.car_x,
            self.car_y,
            self.CAR_W,
            self.CAR_H
        )

        # Collision with outer safety walls
        if car.colliderect(self.left_wall) or car.colliderect(self.right_wall):
            self.car_x = old_x
            self.car_y = old_y

        # Collision with the S-track edges (grass / off-track)
        car_center = (self.car_x + self.CAR_W / 2, self.car_y + self.CAR_H / 2)
        _, lateral_offset, _ = self._project_to_centerline(car_center)

        if abs(lateral_offset) > self.TRACK_WIDTH / 2:
            self.car_x = old_x
            self.car_y = old_y

        car = pygame.Rect(
            self.car_x,
            self.car_y,
            self.CAR_W,
            self.CAR_H
        )

        self.steps += 1

        reward = self.get_reward()

        terminated = False
        truncated = False

        if car.colliderect(self.finish_line):
            terminated = True
            reward += self.FINISH_REWARD

        if self.stuck_steps >= self.STUCK_LIMIT:
            terminated = True
            reward -= 50

        if self.steps >= self.MAX_STEPS:
            truncated = True

        return self.get_state(), reward, terminated, truncated, {}

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _track_edges(self):
       

        half_w = self.TRACK_WIDTH / 2
        left_edge = []
        right_edge = []
        pts = self.centerline

        for i in range(len(pts)):
            if i == 0:
                dx = pts[1][0] - pts[0][0]
                dy = pts[1][1] - pts[0][1]
            elif i == len(pts) - 1:
                dx = pts[i][0] - pts[i - 1][0]
                dy = pts[i][1] - pts[i - 1][1]
            else:
                dx = pts[i + 1][0] - pts[i - 1][0]
                dy = pts[i + 1][1] - pts[i - 1][1]

            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length, dx / length

            px, py = pts[i]
            left_edge.append((px + nx * half_w, py + ny * half_w))
            right_edge.append((px - nx * half_w, py - ny * half_w))

        return left_edge, right_edge

    def _draw_car(self, surface, x, y, lean=0):
        

        w, h = self.CAR_W, self.CAR_H
        cx = x + w / 2

        # Wheels
        wheel_w, wheel_h = 6, 12
        pygame.draw.rect(surface, self.BLACK, (x - 2, y + 4, wheel_w, wheel_h), border_radius=2)
        pygame.draw.rect(surface, self.BLACK, (x + w - wheel_w + 2, y + 4, wheel_w, wheel_h), border_radius=2)
        pygame.draw.rect(surface, self.BLACK, (x - 2, y + h - wheel_h - 4, wheel_w, wheel_h), border_radius=2)
        pygame.draw.rect(surface, self.BLACK, (x + w - wheel_w + 2, y + h - wheel_h - 4, wheel_w, wheel_h), border_radius=2)

        # Body (rounded rect with a slight lean for visual flair)
        body_rect = pygame.Rect(int(x + lean), int(y), w, h)
        pygame.draw.rect(surface, self.RED, body_rect, border_radius=8)
        pygame.draw.rect(surface, self.DARK_RED, body_rect, width=2, border_radius=8)

        # Windshield / cabin
        cabin = [
            (cx + lean - w * 0.28, y + h * 0.35),
            (cx + lean + w * 0.28, y + h * 0.35),
            (cx + lean + w * 0.20, y + h * 0.62),
            (cx + lean - w * 0.20, y + h * 0.62),
        ]
        pygame.draw.polygon(surface, self.WINDOW_COLOR, cabin)

        # Racing stripe
        pygame.draw.rect(surface, self.WHITE, (cx + lean - 3, y + 2, 6, h - 4))

        # Headlights
        pygame.draw.circle(surface, self.HEADLIGHT_COLOR, (int(x + lean + 5), int(y + 4)), 3)
        pygame.draw.circle(surface, self.HEADLIGHT_COLOR, (int(x + lean + w - 5), int(y + 4)), 3)

    def render(self):

        if self.render_mode != "human":
            return

        self.clock.tick(60)

        # Grass background with a subtle two-tone pattern
        self.screen.fill(self.GRASS)
        for stripe in range(0, self.HEIGHT, 40):
            pygame.draw.rect(self.screen, self.GRASS_DARK, (0, stripe, self.WIDTH, 20))

        left_edge, right_edge = self._track_edges()

        # Asphalt ribbon
        pygame.draw.polygon(self.screen, self.ASPHALT, left_edge + right_edge[::-1])

        # Curb stripes along both edges
        curb_spacing = 6
        for i in range(0, len(left_edge) - 1, curb_spacing):
            colour = self.CURB_RED if (i // curb_spacing) % 2 == 0 else self.CURB_WHITE
            pygame.draw.line(self.screen, colour, left_edge[i], left_edge[min(i + curb_spacing, len(left_edge) - 1)], 6)
            pygame.draw.line(self.screen, colour, right_edge[i], right_edge[min(i + curb_spacing, len(right_edge) - 1)], 6)

        # Dashed centerline
        for i in range(0, len(self.centerline) - 1, 10):
            pygame.draw.line(
                self.screen,
                self.ASPHALT_LINE,
                self.centerline[i],
                self.centerline[min(i + 5, len(self.centerline) - 1)],
                3
            )

        # Checkpoint gates
        half_w = self.TRACK_WIDTH / 2
        for idx, cp_len in enumerate(self.checkpoints[:-1]):
            (px, py), angle = self._point_at_arclength(cp_len)
            nx, ny = math.cos(angle), -math.sin(angle)
            p1 = (px + nx * half_w, py + ny * half_w)
            p2 = (px - nx * half_w, py - ny * half_w)

            colour = self.CHECKPOINT_COLOR if idx >= self.next_checkpoint_idx else self.GREEN
            pygame.draw.line(self.screen, colour, p1, p2, 3)

            if self.font:
                label = self.font.render(str(idx + 1), True, self.WHITE)
                self.screen.blit(label, (px - label.get_width() / 2, py - 10))

        # Checkered finish line
        square = 10
        for i, sx in enumerate(range(self.finish_line.left, self.finish_line.right, square)):
            colour = self.WHITE if i % 2 == 0 else self.BLACK
            pygame.draw.rect(self.screen, colour, (sx, self.finish_line.top, square, square))

        # Car
        lean = 0
        self._draw_car(self.screen, self.car_x, self.car_y, lean=lean)

        # HUD
        if self.font:
            progress_pct = int(100 * self.prev_progress / self.total_length)
            hud_text = f"Progress: {progress_pct}%   Checkpoint: {self.next_checkpoint_idx}/{self.NUM_CHECKPOINTS}"
            hud = self.font.render(hud_text, True, self.WHITE)
            self.screen.blit(hud, (10, 10))

        pygame.display.flip()

    def close(self):
        pygame.quit()