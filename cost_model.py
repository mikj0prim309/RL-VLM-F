"""
cost_model.py

A vision-language cost model for constrained RL.
Subclasses RewardModel — identical architecture and training loop,
but trained on safety preference pairs labeled by CLIP safety prompts.

The cost model outputs cost_hat in [0, 1]:
  - cost_hat near 1 = unsafe state (oscillating, not progressing, wall slamming)
  - cost_hat near 0 = safe state (making progress, climbing, efficient)

Used in the Lagrangian constraint:
  r_safe = reward_hat - lambda_safety * cost_hat
  lambda_safety <- max(0, lambda_safety + lr_lambda * (cost_hat - cost_limit))
"""

import numpy as np
import torch
from reward_model import RewardModel
from vlms.clip_infer import clip_infer_score as clip_image_text_matching
from prompt import clip_cost_prompts, clip_safe_prompts


class CostModel(RewardModel):
    """
    Cost model for safety constraints in constrained RL.
    
    Inherits everything from RewardModel (architecture, training, buffer).
    Only difference: uses safety prompts for CLIP labeling instead of 
    reward prompts, and inverts the score so high cost = unsafe.
    
    The cost signal combines two sources:
    1. CLIP-based visual cost: scores images against safety prompts
    2. State-based cost: uses position/velocity to detect unsafe states
       that CLIP may not reliably distinguish visually
    
    The final cost is a weighted combination of both.
    """

    def __init__(self, ds, da, env_name="MountainCar-v0",
                 cost_prompt=None, safe_prompt=None,
                 clip_weight=0.5, state_weight=0.5,
                 **kwargs):
        """
        Args:
            ds: observation dimension
            da: action dimension  
            env_name: environment name (used to look up prompts)
            cost_prompt: CLIP text prompt for unsafe states (overrides dict lookup)
            safe_prompt: CLIP text prompt for safe states (overrides dict lookup)
            clip_weight: weight on CLIP-based cost signal (0 to 1)
            state_weight: weight on state-based cost signal (0 to 1)
            **kwargs: all other args passed to RewardModel
        """
        super().__init__(ds, da, env_name=env_name, **kwargs)

        self.env_name = env_name

        # CLIP prompts for cost scoring
        if cost_prompt is not None:
            self.cost_prompt = cost_prompt
        elif env_name in clip_cost_prompts:
            self.cost_prompt = clip_cost_prompts[env_name]
        else:
            self.cost_prompt = "unsafe dangerous behavior causing failure."

        if safe_prompt is not None:
            self.safe_prompt = safe_prompt
        elif env_name in clip_safe_prompts:
            self.safe_prompt = clip_safe_prompts[env_name]
        else:
            self.safe_prompt = "safe controlled behavior making progress."

        # Weights for combining CLIP and state-based cost signals
        assert abs(clip_weight + state_weight - 1.0) < 1e-6, \
            "clip_weight + state_weight must equal 1.0"
        self.clip_weight = clip_weight
        self.state_weight = state_weight

        # Stagnation tracking for valley oscillation detection
        # Tracks recent positions to detect if car is stuck
        self.position_history = []
        self.stagnation_window = 30   # steps to look back
        self.stagnation_threshold = 0.3  # max position range before considered stuck
        self.stagnation_min_pos = -0.5   # must have reached at least here to not be stagnating

        print(f"[COST MODEL] Initialized for {env_name}")
        print(f"[COST MODEL] Unsafe prompt: '{self.cost_prompt}'")
        print(f"[COST MODEL] Safe prompt: '{self.safe_prompt}'")
        print(f"[COST MODEL] CLIP weight: {clip_weight} | State weight: {state_weight}")

    def get_clip_cost(self, rgb_image):
        """
        Compute CLIP-based cost score from image.
        
        Cost = similarity(image, unsafe_prompt) - similarity(image, safe_prompt)
        
        Positive cost = image looks more like unsafe state
        Negative cost = image looks more like safe state
        
        Normalized to [0, 1] range.
        
        Args:
            rgb_image: numpy array (H, W, 3) uint8
            
        Returns:
            float in [0, 1]: 0 = safe, 1 = maximally unsafe
        """
        if rgb_image is None:
            return 0.0

        try:
            unsafe_score = float(clip_image_text_matching(rgb_image, self.cost_prompt))
            safe_score = float(clip_image_text_matching(rgb_image, self.safe_prompt))

            # Raw difference: positive = looks unsafe, negative = looks safe
            raw_cost = unsafe_score - safe_score

            # Normalize to [0, 1] using sigmoid-like squashing
            # raw_cost typically in [-0.1, 0.1] for CLIP similarity differences
            # Scale factor of 10 spreads this to [-1, 1] before sigmoid
            cost_normalized = np.clip(raw_cost * 50.0, 0.0, 1.0)

            return float(cost_normalized)

        except Exception as e:
            print(f"[COST MODEL] CLIP cost computation failed: {e}")
            return 0.0

    def get_state_cost(self, obs, next_obs, step=0):
        """
        Compute state-based cost using position and velocity.
        
        This detects unsafe behaviors that CLIP may not reliably
        distinguish visually (e.g. oscillating at same position).
        
        Two unsafe conditions for MountainCar:
        
        1. VALLEY STAGNATION: Car has been below stagnation_min_pos 
           for stagnation_window steps without meaningful upward progress.
           Cost = 1.0 when stagnating, 0.0 otherwise.
           
        2. INCOMPLETE GOAL CROSSING: Car reaches near the goal 
           (position > 0.35) but with very low velocity, indicating
           it will slide back rather than cross cleanly.
           Cost = 1.0 when this happens, 0.0 otherwise.
        
        Args:
            obs: current observation [position, velocity]
            next_obs: next observation [position, velocity]
            
        Returns:
            float in [0, 1]: 0 = safe, 1 = maximally unsafe
        """
        if "MountainCar" not in self.env_name and "LunarLander" not in self.env_name:
            return 0.0
        if step < 6000:
            return 0.0

        # LunarLander state-based cost
        if "LunarLander" in self.env_name:
            try:
                # LunarLander obs: [x, y, vx, vy, angle, angular_vel, left_leg, right_leg]
                angle = float(obs[4])
                angular_vel = float(obs[5])
                vy = float(obs[3])
                y_pos = float(obs[1])

                state_cost = 0.0

                # Cost 1: Dangerous tilt — tilted more than ~30 degrees
                if abs(angle) > 0.5:
                    state_cost = max(state_cost, min(1.0, abs(angle) / 1.0))

                # Cost 2: Falling too fast near the ground
                if y_pos < 0.5 and vy < -0.5:
                    state_cost = max(state_cost, min(1.0, abs(vy) / 2.0))

                # Cost 3: Spinning out of control
                if abs(angular_vel) > 1.0:
                    state_cost = max(state_cost, min(1.0, abs(angular_vel) / 2.0))

                return float(state_cost)

            except Exception as e:
                print(f"[COST MODEL] LunarLander state cost failed: {e}")
                return 0.0

        # MountainCar state-based cost
        try:
            current_pos = float(obs[0])
            next_pos = float(next_obs[0])
            next_vel = float(next_obs[1])

            # Update position history
            self.position_history.append(current_pos)
            if len(self.position_history) > self.stagnation_window:
                self.position_history.pop(0)

            state_cost = 0.0

            # --- Cost 1: Valley stagnation ---
            # Car is considered stagnating if:
            # - We have enough history (full window)
            # - The max position in the window never exceeded stagnation_min_pos
            # - The range of positions is small (not making meaningful progress)
            if len(self.position_history) == self.stagnation_window:
                max_recent_pos = max(self.position_history)
                pos_range = max(self.position_history) - min(self.position_history)

                if max_recent_pos < self.stagnation_min_pos and \
                   pos_range < self.stagnation_threshold:
                    # Stagnating in valley — full cost
                    state_cost = max(state_cost, 1.0)

            # --- Cost 2: Incomplete goal crossing ---
            # Car is near the goal but moving too slowly to cross it
            # This catches the "barely touching the flag" failure mode
            near_goal_threshold = 0.40   # getting close to goal
            min_crossing_velocity = 0.02  # needs at least this velocity to cross cleanly

            if next_pos > near_goal_threshold and abs(next_vel) < min_crossing_velocity:
                # Near goal but stalled — likely to slide back
                # Scale cost by how close to goal (higher cost closer to goal)
                proximity = (next_pos - near_goal_threshold) / (0.45 - near_goal_threshold)
                proximity = min(1.0, max(0.0, proximity))
                state_cost = max(state_cost, 0.8 * proximity)

            return float(state_cost)

        except Exception as e:
            print(f"[COST MODEL] State cost computation failed: {e}")
            return 0.0

    def get_cost(self, rgb_image, obs, next_obs, step=0):
        """
        Compute combined cost signal from CLIP and state-based detectors.
        
        Final cost = clip_weight * clip_cost + state_weight * state_cost
        
        Args:
            rgb_image: rendered environment image (H, W, 3) uint8
            obs: current observation
            next_obs: next observation
            step: current training step (for logging)
            
        Returns:
            cost_hat: float in [0, 1]
            clip_cost: float in [0, 1] (CLIP component)
            state_cost: float in [0, 1] (state component)
        """
        clip_cost = self.get_clip_cost(rgb_image)
        state_cost = self.get_state_cost(obs, next_obs, step=step)

        cost_hat = self.clip_weight * clip_cost + self.state_weight * state_cost

        # Log every 500 steps
        if step % 500 == 0:
            print(f"[COST] step {step} | "
                  f"clip_cost: {clip_cost:.4f} | "
                  f"state_cost: {state_cost:.4f} | "
                  f"combined: {cost_hat:.4f}")

        return cost_hat, clip_cost, state_cost

    def reset_episode(self):
        """Call at the start of each episode to reset stagnation tracking."""
        self.position_history = []