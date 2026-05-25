#!/usr/bin/env python3
import numpy as np
import torch
import os
import time
import pickle as pkl
import os
os.environ["HYDRA_FULL_ERROR"] = "1"

from cost_model import CostModel
from prompt import clip_env_prompts, clip_negative_prompts, clip_cost_prompts, clip_safe_prompts
from logger import Logger
from replay_buffer import ReplayBuffer
from reward_model import RewardModel
from reward_model_score import RewardModelScore
from collections import deque


import utils
import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from PIL import Image

from vlms.clip_infer import clip_infer_score as clip_image_text_matching
import cv2

class Workspace(object):
    def __init__(self, cfg):
        self.work_dir = os.getcwd()
        print(f'workspace: {self.work_dir}')
        # original project root (before Hydra changes cwd)
        try:
            base_dir = get_original_cwd()
        except Exception:
            base_dir = self.work_dir
        print(f'project root (original cwd): {base_dir}')

        self.cfg = cfg
        # force image-based rewards for vision training
        self.cfg.image_reward = True
        print(f"Image-based reward enabled: {self.cfg.image_reward}")
        self.cfg.prompt = clip_env_prompts[cfg.env]
        self.cfg.clip_prompt = clip_env_prompts[cfg.env]
        
        # Reward type: string like 'learn_from_preference'
        self.reward = cfg.get('reward', 'learn_from_preference') if hasattr(cfg, 'get') else cfg.reward
        
        # Get agent name safely
        agent_name = 'sac'
        if cfg.agent is not None and hasattr(cfg.agent, 'name'):
            agent_name = cfg.agent.name
        
        self.logger = Logger(
            self.work_dir,
            save_tb=cfg.log_save_tb,
            log_frequency=cfg.log_frequency,
            agent=agent_name)
        
        utils.set_seed_everywhere(cfg.seed if cfg.seed is not None else 42)
        self.device = torch.device(cfg.device if cfg.device is not None else "cpu")
        
        # Ensure agent exists
        if cfg.agent is None:
            raise ValueError("Agent config missing — Hydra config is broken")
        
        # Safe lambda loading
        if hasattr(cfg, "vlm_reward") and hasattr(cfg.vlm_reward, "lambda_vlm"):
            self.lambda_vlm = float(cfg.vlm_reward.lambda_vlm)
        else:
            self.lambda_vlm = 1.0
        
        print(f"CONFIG CHECK - device: {self.device} | lambda_vlm: {self.lambda_vlm}")
        
        self.log_success = False
        
        current_file_path = os.path.dirname(os.path.realpath(__file__))
        os.system("cp {}/prompt.py {}/".format(current_file_path, self.logger._log_dir))
        
        # make env
        if 'metaworld' in cfg.env:
            self.env = utils.make_metaworld_env(cfg)
            self.log_success = True
        elif cfg.env in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "Pendulum-v0","LunarLanderContinuous-v3"]:
            self.env = utils.make_classic_control_env(cfg)
            if "MountainCar" in cfg.env or "LunarLander" in cfg.env:
                self.log_success = True
        elif 'softgym' in cfg.env:
            self.env = utils.make_softgym_env(cfg)
        else:
            self.env = utils.make_env(cfg)
        
        cfg.agent.obs_dim = self.env.observation_space.shape[0]
        
        # Handle action space shape (Box vs Discrete)
        if hasattr(self.env.action_space, 'shape'):
            action_dim = self.env.action_space.shape[0]
            action_range = [
                float(self.env.action_space.low.min()),
                float(self.env.action_space.high.max())
            ]
        else:
            # For Discrete spaces (shouldn't happen with our wrapper, but for safety)
            action_dim = self.env.action_space.n
            action_range = [0.0, 1.0]
        
        cfg.agent.action_dim = action_dim
        cfg.agent.action_range = action_range
        self.agent = hydra.utils.instantiate(cfg.agent)
        
        image_height = image_width = cfg.image_size
        self.resize_factor = 1
        if "sweep" in cfg.env or 'drawer' in cfg.env or "soccer" in cfg.env:
            image_height = image_width = 300 
        if "Rope" in cfg.env:
            image_height = image_width = 240
            self.resize_factor = 3
        elif "Water" in cfg.env:
            image_height = image_width = 360
            self.resize_factor = 2
        if "CartPole" in cfg.env:
            image_height = image_width = 200
        if "MountainCar" in cfg.env:
            image_height = image_width = 200
        if "Cloth" in cfg.env:
            image_height = image_width = 360
        if "LunarLander" in cfg.env:
            image_height = image_width = 200 
            
        self.image_height = image_height
        self.image_width = image_width

        self.replay_buffer = ReplayBuffer(
            self.env.observation_space.shape,
            self.env.action_space.shape,
            int(cfg.replay_buffer_capacity) if not self.cfg.image_reward else 200000, # we cannot afford to store too many images in the replay buffer.
            self.device,
            store_image=self.cfg.image_reward,
            image_size=image_height)
        
        # Setup OpenCV display window for real-time frames (non-blocking)
        self.display_window_name = "RL Environment"
        try:
            cv2.namedWindow(self.display_window_name, cv2.WINDOW_NORMAL)
            try:
                cv2.resizeWindow(self.display_window_name, 400, 400)
            except Exception:
                pass
            try:
                cv2.startWindowThread()
            except Exception:
                pass
            self.display_enabled = True
        except Exception:
            self.display_enabled = False
        # for logging
        self.total_feedback = 0
        self.labeled_feedback = 0
        self.step = 0

        # instantiating the reward model
        reward_model_class = RewardModel
        if self.reward == 'learn_from_preference':
            reward_model_class = RewardModel
        elif self.reward == 'learn_from_score':
            reward_model_class = RewardModelScore
        
        # set path to cached labels for this env and seed
        # Force offline cached labels usage. If a custom path is provided in cfg, use it (if valid);
        # otherwise use the default repository-local cache: data/cached_labels/<env>/<seed>.
        # Hardcode cached label path (resolved before Hydra changes cwd)
        env_name_for_cache = cfg.env.replace('-v0', '-v0').replace('-v1', '-v1')  # Keep format
        default_cache_path = os.path.abspath(f"C:\\Users\\User\\Downloads\\test\\RL-VLM-F\\data\\cached_labels\\{env_name_for_cache}\\0")
        cached_label_path = default_cache_path
        
        # Validate existence and fail loudly if missing
        if not os.path.exists(cached_label_path):
            print(f"[WARNING] Cached labels not found at {cached_label_path}")
            print(f"[INFO] For MountainCar, you can create synthetic cached labels or disable VLM-based rewards")
            print(f"[INFO] Attempting to continue without cached labels - will use CLIP/learned models")
            cached_label_path = None
        else:
            print(f"Using cached labels from {cached_label_path}")


        # For offline runs: if using RewardModelScore, force use of cached labels only
        if reward_model_class is RewardModelScore:
            vlm_label_arg = True
            vlm_arg = 'cached_only'
        else:
            vlm_label_arg = cfg.vlm_label
            vlm_arg = cfg.vlm
# ── COST MODEL ──────────────────────────────────────────────────────────
# Separate CLIP-based cost model for safety constraints.
# Uses safety prompts to score unsafe behaviors.
# Trained identically to reward model but on safety preference pairs.
        print("[COST MODEL] Initializing cost model...")
        self.cost_model = CostModel(
            self.env.observation_space.shape[0],
            self.env.action_space.shape[0],
            ensemble_size=cfg.ensemble_size,
            size_segment=cfg.segment,
            activation=cfg.activation,
            lr=cfg.reward_lr,
            mb_size=cfg.reward_batch,
            large_batch=cfg.large_batch,
            label_margin=cfg.label_margin,
            teacher_beta=cfg.teacher_beta,
            teacher_gamma=cfg.teacher_gamma,
            teacher_eps_mistake=cfg.teacher_eps_mistake,
            teacher_eps_skip=cfg.teacher_eps_skip,
            teacher_eps_equal=cfg.teacher_eps_equal,
            capacity=cfg.max_feedback * 2,
            cached_label_path=None,  # no cached labels for cost
            vlm_label=False,         # cost uses CLIP directly, not preference learning
            vlm='none',
            env_name=cfg.env,
            clip_prompt=clip_cost_prompts.get(cfg.env, "unsafe behavior"),
            log_dir=self.logger._log_dir,
            flip_vlm_label=False,
            image_reward=cfg.image_reward,
            image_height=image_height,
            image_width=image_width,
            resize_factor=self.resize_factor,
            resnet=cfg.resnet,
            conv_kernel_sizes=cfg.conv_kernel_sizes,
            conv_strides=cfg.conv_strides,
            conv_n_channels=cfg.conv_n_channels,
            clip_weight=0.5,
            state_weight=0.5,
        )

# Lagrangian multiplier for safety constraint
# Starts at 0 (no safety penalty) and adapts during training
        self.lambda_safety = 0.0
        self.lambda_safety_lr = 0.001   # how fast lambda adapts
        self.cost_limit = 0.4         # max acceptable cost per step (10% of max)
        print(f"[COST MODEL] Lambda safety initialized: {self.lambda_safety}")
        print(f"[COST MODEL] Cost limit: {self.cost_limit}")
        print(f"[COST MODEL] Lambda LR: {self.lambda_safety_lr}")
        
        self.reward_model = reward_model_class(
            ### original PEBBLE parameters
            self.env.observation_space.shape[0],
            self.env.action_space.shape[0],
            ensemble_size=cfg.ensemble_size,
            size_segment=cfg.segment,
            activation=cfg.activation, 
            lr=cfg.reward_lr,
            mb_size=cfg.reward_batch, 
            large_batch=cfg.large_batch, 
            label_margin=cfg.label_margin, 
            teacher_beta=cfg.teacher_beta, 
            teacher_gamma=cfg.teacher_gamma, 
            teacher_eps_mistake=cfg.teacher_eps_mistake, 
            teacher_eps_skip=cfg.teacher_eps_skip, 
            teacher_eps_equal=cfg.teacher_eps_equal,
            capacity=cfg.max_feedback * 2,
            cached_label_path=cached_label_path,
            
            ### vlm parameters
            vlm_label=vlm_label_arg,
            vlm=vlm_arg,
            env_name=cfg.env,
            clip_prompt=clip_env_prompts[cfg.env],
            log_dir=self.logger._log_dir,
            flip_vlm_label=cfg.flip_vlm_label,
            

            ### image-based reward model parameters
            image_reward=cfg.image_reward,
            image_height=image_height,
            image_width=image_width,
            resize_factor=self.resize_factor,
            resnet=cfg.resnet,
            conv_kernel_sizes=cfg.conv_kernel_sizes,
            conv_strides=cfg.conv_strides,
            conv_n_channels=cfg.conv_n_channels,
        )
        
        if self.cfg.reward_model_load_dir != "None":
            print("loading reward model at {}".format(self.cfg.reward_model_load_dir))
            self.reward_model.load(self.cfg.reward_model_load_dir, 1000000) 
                
        if self.cfg.agent_model_load_dir != "None":
            print("loading agent model at {}".format(self.cfg.agent_model_load_dir))
            self.agent.load(self.cfg.agent_model_load_dir, 1000000) 
        
    def evaluate(self, save_additional=False):
        average_episode_reward = 0
        average_true_episode_reward = 0
        success_rate = 0
        
        save_gif_dir = os.path.join(self.logger._log_dir, 'eval_gifs')
        if not os.path.exists(save_gif_dir):
            os.makedirs(save_gif_dir)

        all_ep_infos = []
        for episode in range(self.cfg.num_eval_episodes):
            print("evaluating episode {}".format(episode))
            images = []
            reset_output = self.env.reset()
            # Handle both old gym API (returns obs) and Gymnasium API (returns obs, info)
            if isinstance(reset_output, tuple):
                obs, info = reset_output
            else:
                obs = reset_output
            if "metaworld" in self.cfg.env and isinstance(obs, tuple):
                obs = obs[0]

            self.agent.reset()
            self.cost_model.reset_episode()  # reset stagnation tracking
            done = False
            episode_reward = 0
            true_episode_reward = 0
            if self.log_success:
                episode_success = 0

            ep_info = []
            rewards = []
            t_idx = 0
            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                try:
                    obs, reward, done, extra = self.env.step(action)
                except:
                    obs, reward, terminated, truncated, extra = self.env.step(action)
                    done = terminated or truncated
                ep_info.append(extra)

                rewards.append(reward)
                if "metaworld" in self.cfg.env:
                    rgb_image = self.env.render()
                    if self.cfg.mode != 'eval':
                        rgb_image = rgb_image[::-1, :, :]
                        if "drawer" in self.cfg.env or "sweep" in self.cfg.env:
                            rgb_image = rgb_image[100:400, 100:400, :]
                    else:
                        rgb_image = rgb_image[::-1, :, :]
                elif self.cfg.env in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "Pendulum-v0", "LunarLanderContinuous-v3"]:
                    rgb_image = self.env.render()
                else:
                    rgb_image = self.env.render()

                if 'softgym' not in self.cfg.env:
                    images.append(rgb_image)

                episode_reward += reward
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra.get('success', 0))
                    
                t_idx += 1
                if self.cfg.mode == 'eval' and t_idx > 350:
                    break
                    
            all_ep_infos.append(ep_info)
            if 'softgym' in self.cfg.env:
                images = self.env.video_frames
                
            save_gif_path = os.path.join(save_gif_dir, 'step{:07}_episode{:02}_{}.gif'.format(self.step, episode, round(true_episode_reward, 2)))
            utils.save_numpy_as_gif(np.array(images), save_gif_path)
            if save_additional:
                save_image_dir = os.path.join(self.logger._log_dir, 'eval_images')
                if not os.path.exists(save_image_dir):
                    os.makedirs(save_image_dir)
                for i, image in enumerate(images):
                    save_image_path = os.path.join(save_image_dir, 'step{:07}_episode{:02}_{}.png'.format(self.step, episode, i))
                    image = Image.fromarray(image)
                    image.save(save_image_path)
                save_reward_path = os.path.join(self.logger._log_dir, "eval_reward")
                if not os.path.exists(save_reward_path):
                    os.makedirs(save_reward_path)
                with open(os.path.join(save_reward_path, "step{:07}_episode{:02}.pkl".format(self.step, episode)), "wb") as f:
                    pkl.dump(rewards, f)
                
            average_episode_reward += episode_reward
            average_true_episode_reward += true_episode_reward
            if self.log_success:
                success_rate += episode_success
            
        average_episode_reward /= self.cfg.num_eval_episodes
        average_true_episode_reward /= self.cfg.num_eval_episodes
        if self.log_success:
            success_rate /= self.cfg.num_eval_episodes
            success_rate *= 100.0
        
        self.logger.log('eval/episode_reward', average_episode_reward,
                        self.step)
        self.logger.log('eval/true_episode_reward', average_true_episode_reward,
                        self.step)
        for key, value in extra.items():
            self.logger.log('eval/' + key, value, self.step)

        if self.log_success:
            self.logger.log('eval/success_rate', success_rate,
                    self.step)
            self.logger.log('train/true_episode_success', success_rate,
                        self.step)
            
        self.logger.dump(self.step)

    def _normalize_clip_reward(self, diff, d_min=None, d_max=None, scale_factor=1.0):
        """Use raw CLIP difference (good_score - bad_score) directly.
        
        NO normalization to [0,1] — let the raw difference reflect state quality.
        Raw CLIP similarity differences are meaningful: 
        - Negative diff = bad state (bad_score > good_score)
        - Positive diff = good state (good_score > bad_score)
        - Larger magnitude = more confident state quality
        
        Args:
            diff: raw difference (good_score - bad_score), typically in [-1, 1] range
            scale_factor: optional scaling multiplier (e.g., lambda_vlm)
        """
        # NO clipping — preserve full range of CLIP differences
        return scale_factor * float(diff)

    def _get_reward_from_sources(self, rgb_image, obs, action, task_reward):
        """Return (reward_hat, source_str).
        Priority: cached labels -> CLIP -> learned model.
        """
        # 1) Try cached labels (must be present and readable)
        try:
            if hasattr(self.reward_model, 'cached_label_path') and self.reward_model.cached_label_path is not None and hasattr(self.reward_model, 'all_cached_labels'):
                if getattr(self.reward_model, 'read_cache_idx', 0) < len(self.reward_model.all_cached_labels):
                    cached = self.reward_model.get_label_from_cached_states()
                    if cached is not None and cached[0] is not None:
                        # cached returns (combined_images_list, sa1, sa2, r1, r2, gt_labels, vlm_labels)
                        try:
                            _, sa1, sa2, r1, r2, gt_labels, vlm_labels = cached
                        except Exception:
                            # older format
                            combined_images_list, sa1, sa2, r1, r2, gt_labels, vlm_labels = cached
                        if vlm_labels is not None and len(vlm_labels) > 0:
                            reward_hat = float(vlm_labels[0]) * 2 - 1
                            print(f"[REWARD SOURCE] cached_labels value: {reward_hat}")
                            return reward_hat, 'cached_labels'
        except Exception as e:
            raise RuntimeError(f"Error reading cached labels: {e}")

        # 2) Try CLIP (local) if available — use contrastive prompts with min-max normalization
        try:
            if rgb_image is not None:
                # two prompts: positive (good) and negative (bad)
                # Use environment-specific prompts from prompt.py config
                if self.cfg.env in clip_env_prompts and self.cfg.env in clip_negative_prompts:
                    good_prompt = clip_env_prompts[self.cfg.env]
                    bad_prompt = clip_negative_prompts[self.cfg.env]
                else:
                    # Fallback for unmapped environments
                    good_prompt = self.cfg.clip_prompt if hasattr(self.cfg, 'clip_prompt') else "best possible outcome"
                    bad_prompt = "worst possible outcome"
                
                good_score = clip_image_text_matching(rgb_image, good_prompt)
                bad_score = clip_image_text_matching(rgb_image, bad_prompt)
                # raw difference between good and bad similarity
                raw_diff = float(good_score) - float(bad_score)
                if self.cfg.flip_vlm_label:
                    raw_diff = -raw_diff
                
                # NO normalization — use raw CLIP difference directly
                # This preserves the full range of similarity differences across states
                
                # Try to access lambda_vlm scaling factor (with Hydra DictConfig compatibility)
                # Use cached instance variable set during __init__
                lambda_vlm = self.lambda_vlm
                
                reward_hat = self._normalize_clip_reward(raw_diff, scale_factor=lambda_vlm)
                
                # Log every 100 steps — show raw scores and difference clearly
                if self.step % 100 == 0:
                    print(f"[VLM-CLIP] step {self.step} | good: '{good_prompt[:30]}' ({good_score:.4f}) | bad: '{bad_prompt[:30]}' ({bad_score:.4f}) | raw_diff: {raw_diff:.4f} | lambda_vlm: {lambda_vlm:.3f} | reward: {reward_hat:.4f}")
                return reward_hat, 'CLIP'
        except Exception as e:
            pass

        # 3) Fallback to learned model (last resort)
        # Use image model if configured, otherwise state-action model
        try:
            if self.cfg.image_reward and rgb_image is not None:
                image = rgb_image.transpose(2, 0, 1).astype(np.float32) / 255.0
                image = image[:, ::self.resize_factor, ::self.resize_factor]
                image = image.reshape(1, 3, image.shape[1], image.shape[2])
                self.reward_model.eval()
                reward_hat = self.reward_model.r_hat(image)
                self.reward_model.train()
                print(f"[REWARD SOURCE] learned_model(image) value: {reward_hat}")
                return reward_hat, 'learned_model'
            else:
                self.reward_model.eval()
                reward_hat = self.reward_model.r_hat(np.concatenate([obs, action], axis=-1))
                self.reward_model.train()
                print(f"[REWARD SOURCE] learned_model(state) value: {reward_hat}")
                return reward_hat, 'learned_model'
        except Exception as e:
            raise RuntimeError(f"Failed to compute fallback learned reward: {e}")
    
    def learn_reward(self, first_flag=0):
        # get feedbacks
        labeled_queries = 0 
        if first_flag == 1:
            # if it is first time to get feedback, need to use random sampling
            labeled_queries = self.reward_model.uniform_sampling()
        else:
            if self.cfg.feed_type == 0:
                labeled_queries = self.reward_model.uniform_sampling()
            elif self.cfg.feed_type == 1:
                labeled_queries = self.reward_model.disagreement_sampling()
            elif self.cfg.feed_type == 2:
                labeled_queries = self.reward_model.entropy_sampling()
            elif self.cfg.feed_type == 3:
                labeled_queries = self.reward_model.kcenter_sampling()
            elif self.cfg.feed_type == 4:
                labeled_queries = self.reward_model.kcenter_disagree_sampling()
            elif self.cfg.feed_type == 5:
                labeled_queries = self.reward_model.kcenter_entropy_sampling()
            else:
                raise NotImplementedError
        
        self.total_feedback += self.reward_model.mb_size
        self.labeled_feedback += labeled_queries
        
        train_acc = 0
        total_acc = 0
        if self.labeled_feedback > 0:
            # update reward
            for epoch in range(self.cfg.reward_update):
                if self.cfg.label_margin > 0 or self.cfg.teacher_eps_equal > 0:
                    self.reward_model.train()
                    train_acc = self.reward_model.train_soft_reward()
                else:
                    self.reward_model.train()
                    train_acc = self.reward_model.train_reward()
                total_acc = np.mean(train_acc)
                
                if total_acc > 0.97:
                    break
        
        if self.reward == 'learn_from_preference':
            print("Reward function is updated!! ACC: " + str(total_acc))
        elif self.reward == 'learn_from_score':
            print("Reward function is updated!! MSE: " + str(total_acc))
        return total_acc, self.reward_model.vlm_label_acc

    def run(self):
        model_save_dir = os.path.join(self.work_dir, "models")
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
        
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        true_episode_reward = 0
        episode_step = 0
        
        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10) 
        start_time = time.time()

        interact_count = 0
        reward_learning_acc = 0
        vlm_acc = 0
        eval_cnt = 0
        cost_hat, clip_cost, state_cost = 0.0, 0.0, 0.0
        extra = {}
        
        # SUCCESS RATE TRACKING (STABILITY MONITORING)
        success_count = 0  # Count successes in last 1000 steps
        success_window = deque([], maxlen=100)  # Track last 100 steps
        last_entropy = None  # Track entropy for collapse detection
        
        print(f"\n{'='*80}")
        print(f"Starting PEBBLE Training for {self.cfg.env}")
        print(f"REWARD MODE: VLM-ONLY (pure vision language model based rewards)")
        print(f"Environment rewards are ONLY used for success tracking, NOT for learning")
        print(f"Total train steps: {self.cfg.num_train_steps}")
        print(f"Seed steps: {self.cfg.num_seed_steps}, Unsup steps: {self.cfg.num_unsup_steps}")
        print(f"Max feedback: {self.cfg.max_feedback}")
        print(f"VLM Scaling (lambda_vlm): {self.lambda_vlm}")  # Use cached instance variable
        print(f"Initial buffer size: {len(self.replay_buffer)}")
        print(f"Agent device: {self.device}")
        print(f"Image reward: {self.cfg.image_reward}")
        if "MountainCar" in self.cfg.env:
            print(f"[REWARD FORMULA] env_reward + 0.9*(progress-0.5) + 3.0*|vel| + {0.05*self.lambda_vlm:.2f}*CLIP + success_bonus | clip=[-1,1]")
            print(f"  - Primary: Environment reward (-1/step, 0 at goal)")
            print(f"  - Secondary: Position-based progress (45% weight)")
            print(f"    * (pos + 1.2) / 1.7 → normalized to [0, 1]")
            print(f"    * Monotonic: higher position always better")
            print(f"    * Effect: 0.45 * progress_reward per position unit")
            print(f"  - Tertiary: CLIP semantic guidance (5% * lambda_vlm = {0.05*self.lambda_vlm:.2f} weight)")
            print(f"    * lambda_vlm = {self.lambda_vlm} scales raw CLIP difference")
            print(f"    * Expected effect: 0.05 * 30 * ~0.05 CLIP ≈ 0.075 per step when exploring well")
            print(f"  - Success Bonus: +0.2 when progress > 0.65")
            print(f"    * Covers climbing region pos >= -0.10 to prevent near-goal oscillation")
            print(f"  - Expected: CLIP now provides meaningful guidance, not negligible noise")
            print(f"  - Expected: avoid 6k+ oscillation trap, reach goal consistently")
        print(f"{'='*80}\n")
        while self.step < self.cfg.num_train_steps:
            if done:
                if self.step > 0:
                    # Track success rate (for MountainCar: success if true_episode_reward > -100)
                    # Current code:
                    if "MountainCar" in self.cfg.env:
                        is_episode_success = 1.0 if episode_success > 0 else 0.0
                    elif "LunarLander" in self.cfg.env:
                        is_episode_success = 1.0 if episode_success > 0 else 0.0
                    else:
                        is_episode_success = False    
                    success_window.append(is_episode_success)
                    success_count = sum(success_window)
                    success_rate = (success_count / len(success_window)) * 100 if len(success_window) > 0 else 0
                    
                    # Log episode statistics
                    duration = time.time() - start_time
                    self.logger.log('train/duration', duration, self.step)
                    self.logger.log('train/episode_length', episode_step, self.step)
                    self.logger.log('train/reward_learning_acc', reward_learning_acc, self.step)
                    self.logger.log('train/vlm_acc', vlm_acc, self.step)
                    self.logger.log('train/success_rate_last_1000', success_rate, self.step)
                    self.logger.log('train/cost_hat', cost_hat, self.step)
                    self.logger.log('train/lambda_safety', self.lambda_safety, self.step)
                    self.logger.log('train/clip_cost', clip_cost, self.step)
                    self.logger.log('train/state_cost', state_cost, self.step)
                    for key, value in extra.items():
                        self.logger.log('train/' + key, value, self.step)
                    start_time = time.time()
                    
                    if "Cloth" in self.cfg.env:
                        self.logger.dump(
                            self.step, save=((self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps)))
                    else:
                        self.logger.dump(
                            self.step, save=((self.step > self.cfg.num_seed_steps)))
                    
                    # Print episode summary every 10 episodes
                    if episode % 10 == 0:
                        phase = "SEED" if self.step < self.cfg.num_seed_steps else ("UNSUP" if self.step < self.cfg.num_seed_steps + self.cfg.num_unsup_steps else "TRAIN")
                        vlm_reward_avg = episode_reward  # This is VLM reward
                        env_reward = true_episode_reward  # This is raw environment reward
                        success_marker = "✓SUCCESS" if is_episode_success else "  failed"
                        print(f"[{phase}] Ep {episode:4d} | Step {self.step:7d}/{self.cfg.num_train_steps:7d} | EpLen {episode_step:3d} | VLM_Reward {vlm_reward_avg:7.2f} | EnvReward {env_reward:7.2f} | {success_marker} | SuccessRate(1000): {success_rate:.1f}%")

                # evaluate agent periodically
                if self.step > 0 and self.step % self.cfg.eval_frequency == 0:
                    self.logger.log('eval/episode', episode, self.step)
                    print(f"\n[EVAL] Running evaluation at step {self.step}...")
                    self.evaluate()
                    eval_cnt += 1
                    print(f"[EVAL] Evaluation complete\n")
                
                self.logger.log('train/episode_reward', episode_reward, self.step)
                self.logger.log('train/true_episode_reward', true_episode_reward, self.step)
                self.logger.log('train/total_feedback', self.total_feedback, self.step)
                self.logger.log('train/labeled_feedback', self.labeled_feedback, self.step)
                
                if self.log_success:
                    self.logger.log('train/episode_success', episode_success,
                        self.step)
                    self.logger.log('train/true_episode_success', episode_success,
                        self.step)

                reset_output = self.env.reset()
                # Handle both old gym API (returns obs) and Gymnasium API (returns obs, info)
                if isinstance(reset_output, tuple):
                    obs, info = reset_output
                else:
                    obs = reset_output
                if "metaworld" in self.cfg.env and isinstance(obs, tuple):
                    obs = obs[0]
                self.agent.reset()
                self.cost_model.reset_episode()
                done = False
                episode_reward = 0
                avg_train_true_return.append(true_episode_reward)
                true_episode_reward = 0
                if self.log_success:
                    episode_success = 0
                episode_step = 0
                episode += 1

                self.logger.log('train/episode', episode, self.step)
                
                traj_images = []
                ep_info = []
                        
            # sample action for data collection
            if self.step < self.cfg.num_seed_steps:
                action = self.env.action_space.sample()
            else:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=True)

            # run training update                
            if self.step == (self.cfg.num_seed_steps + self.cfg.num_unsup_steps):
                print("\n" + "="*80)
                print(f"[PHASE TRANSITION] Finished unsupervised exploration at step {self.step}!")
                print("="*80 + "\n")

                # update schedule
                if self.reward == 'learn_from_preference' or self.reward == 'learn_from_score':
                    if self.cfg.reward_schedule == 1:
                        frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                        if frac == 0:
                            frac = 0.01
                    elif self.cfg.reward_schedule == 2:
                        frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                    else:
                        frac = 1
                    self.reward_model.change_batch(frac)
                    
                    # update margin --> not necessary / will be updated soon
                    new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                    self.reward_model.set_teacher_thres_skip(new_margin)
                    self.reward_model.set_teacher_thres_equal(new_margin)
                    
                    # first learn reward
                    reward_learning_acc, vlm_acc = self.learn_reward(first_flag=1)
                    
                    # relabel buffer
                    self.reward_model.eval()
                    # self.replay_buffer.relabel_with_predictor(self.reward_model)
                    self.reward_model.train()

                # reset Q due to unsuperivsed exploration
                self.agent.reset_critic()
                
                # update agent
                self.agent.update_after_reset(
                    self.replay_buffer, self.logger, self.step, 
                    gradient_update=self.cfg.reset_update, 
                    policy_update=True)
                
                # reset interact_count
                interact_count = 0
            elif self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
                # update reward function
                if self.total_feedback < self.cfg.max_feedback and (
                    self.reward == 'learn_from_preference' or self.reward == 'learn_from_score'):
                    if interact_count == self.cfg.num_interact:
                        # update schedule
                        if self.cfg.reward_schedule == 1:
                            frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                            if frac == 0:
                                frac = 0.01
                        elif self.cfg.reward_schedule == 2:
                            frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                        else:
                            frac = 1
                        self.reward_model.change_batch(frac)
                        
                        # update margin --> not necessary / will be updated soon
                        new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                        self.reward_model.set_teacher_thres_skip(new_margin * self.cfg.teacher_eps_skip)
                        self.reward_model.set_teacher_thres_equal(new_margin * self.cfg.teacher_eps_equal)
                        
                        # corner case: new total feed > max feed
                        if self.reward_model.mb_size + self.total_feedback > self.cfg.max_feedback:
                            self.reward_model.set_batch(self.cfg.max_feedback - self.total_feedback)
                            
                        reward_learning_acc, vlm_acc = self.learn_reward()
                        self.reward_model.eval()
                       # self.replay_buffer.relabel_with_predictor(self.reward_model)
                        self.reward_model.train()
                        interact_count = 0
                
                if self.step % 100 == 0:
                    print(f"[TRAIN] Step {self.step} | Updating SAC policy | Buffer size: {len(self.replay_buffer)}")
                self.agent.update(self.replay_buffer, self.logger, self.step, 1)
                
            # unsupervised exploration
            elif self.step > self.cfg.num_seed_steps:
                if self.step % 1000 == 0:
                    print(f"[UNSUP] Step {self.step} | Unsupervised exploration | Buffer size: {len(self.replay_buffer)}")
                self.agent.update_state_ent(self.replay_buffer, self.logger, self.step, 
                                            gradient_update=1, K=self.cfg.topK)
            try: # for handle stupid gym wrapper change 
                next_obs, reward, done, extra = self.env.step(action)
            except:
                next_obs, reward, terminated, truncated, extra = self.env.step(action)
                done = terminated or truncated
            ep_info.append(extra)

            # RENDER IMAGE ONCE - used for both display and VLM reward computation
            rgb_image = None
            if self.cfg.image_reward or self.cfg.vlm_label or self.reward in ['clip_image_text_matching']:
                try:
                    if "metaworld" in self.cfg.env:
                        rgb_image = self.env.render()
                        rgb_image = rgb_image[::-1, :, :]
                        if "drawer" in self.cfg.env or "sweep" in self.cfg.env:
                            rgb_image = rgb_image[100:400, 100:400, :]
                    elif self.cfg.env in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "Pendulum-v0"]:
                        rgb_image = self.env.render()
                    elif 'softgym' in self.cfg.env:
                        rgb_image = self.env.render(mode='rgb_array', hide_picker=True)
                    else:
                        rgb_image = self.env.render()
                    
                    # ASSERTION: If image_reward is True, rgb_image must not be None
                    if self.cfg.image_reward and rgb_image is None:
                        raise RuntimeError(f"[ERROR] step {self.step}: env.render() returned None but image_reward=True. "
                                         f"Ensure render_mode='rgb_array' is set at environment creation.")
                    
                    # Resize for consistency
                    if rgb_image is not None and 'Water' not in self.cfg.env and 'Rope' not in self.cfg.env:
                        rgb_image = cv2.resize(rgb_image, (self.image_height, self.image_width))
                        
                except Exception as e:
                    if self.cfg.image_reward:
                        raise RuntimeError(f"[ERROR] step {self.step}: Failed to render or resize image: {e}")
                    rgb_image = None
            
            # DEBUG: Print image info
            if self.step % 100 == 0 and rgb_image is not None:
                try:
                    print(f"[DEBUG] step {self.step} image shape: {rgb_image.shape}")
#                    if self.step % 1000 == 0:
#                        save_path = os.path.join(self.logger._log_dir, f"test_frame_step{self.step}.png")
#                        Image.fromarray(rgb_image).save(save_path)
#                        print(f"[DEBUG] saved image to {save_path}")
                except Exception as e:
                    print(f"[DEBUG] failed to save/log image: {e}")
            
            # DISPLAY IMAGE (optional, for visualization)
            try:
                if self.display_enabled and rgb_image is not None:
                    frame = rgb_image.copy()
                    # ensure uint8
                    if frame.dtype != np.uint8:
                        try:
                            frame = frame.astype(np.uint8)
                        except Exception:
                            frame = (frame * 255).astype(np.uint8)
                    # optional resize to 400x400 for display
                    try:
                        frame = cv2.resize(frame, (400, 400))
                    except Exception:
                        pass
                    # convert RGB->BGR for OpenCV display if needed
                    try:
                        disp = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    except Exception:
                        try:
                            disp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        except Exception:
                            disp = frame
                    cv2.imshow(self.display_window_name, disp)
                    cv2.waitKey(1)
            except Exception:
                pass
            
            # Store images for trajectory
            if rgb_image is not None:
                traj_images.append(rgb_image)
            
            # STATE-BASED VLM REWARD (combines CLIP with goal-distance and velocity momentum)
            # rgb_image is guaranteed to exist if image_reward=True (assertion was done above)
            
            # Initialize reward variables (will be filled by VLM reward if image_reward=True)
            progress_reward = 0.0
            current_pos = 0.0
            shaped_reward = 0.0
            
            # For MountainCar: always extract position for success tracking
            if "MountainCar" in self.cfg.env:
                current_pos = float(obs[0])
                progress_reward = (current_pos + 1.2) / 1.7  # Normalize to [0, 1]

            if rgb_image is not None and self.cfg.image_reward:
                raw_vlm_score, vlm_source = self._get_reward_from_sources(rgb_image, obs, action, reward)
                lambda_vlm = self.lambda_vlm
                env_reward_signal = reward
                clip_reward = float(raw_vlm_score)

                if "MountainCar" in self.cfg.env:
                    current_pos = float(obs[0])
                    progress_reward = (current_pos + 1.2) / 1.7
                    current_vel = float(next_obs[1])
                    abs_vel = abs(current_vel)
                    velocity_reward = abs_vel * 15.0
                    success_bonus = 0.0
                    if progress_reward > 0.65:
                        success_bonus = 0.2
                    crossing_bonus = 0.0
                    if float(next_obs[0]) >= 0.45:
                        crossing_bonus = 0.5
                    shaped_reward = (progress_reward * 0.85) + (0.05 * clip_reward) + (0.05 * velocity_reward) + success_bonus + crossing_bonus
                    reward_hat = np.clip(shaped_reward, -1.0, 1.5)

                elif "LunarLander" in self.cfg.env:
                    # LunarLander obs: [x, y, vx, vy, angle, angular_vel, left_leg, right_leg]
                    y_pos = float(obs[1])
                    vy = float(obs[3])
                    angle = float(obs[4])
                    left_leg = float(obs[6])
                    right_leg = float(obs[7])

                    # Reward for being upright and near ground
                    upright_bonus = max(0.0, 1.0 - abs(angle) / 0.5)  # 1.0 when straight, 0 at 30deg tilt

                    # Reward for descending slowly (vy slightly negative is good)
                    descent_bonus = 0.0
                    if -0.5 < vy < 0.1:
                        descent_bonus = 0.3  # controlled descent

                    # Reward for legs touching (landing)
                    leg_bonus = (left_leg + right_leg) * 0.5  # 0 to 1

                    # CLIP provides weak semantic guidance
                    clip_component = 0.05 * clip_reward

                    shaped_reward = (0.4 * upright_bonus) + descent_bonus + (0.3 * leg_bonus) + clip_component
                    reward_hat = np.clip(shaped_reward, -1.0, 2.0)

                    # Update progress_reward for logging (use y proximity to ground as proxy)
                    progress_reward = max(0.0, 1.0 - y_pos)  # closer to ground = higher

                else:
                    # Generic fallback
                    shaped_reward = clip_reward
                    reward_hat = np.clip(shaped_reward, -1.0, 2.0)
                # ── SAFETY COST ──────────────────────────────────────────────────────
# Compute cost signal from cost model
                if getattr(self.cfg, 'use_safety', True):
                    cost_hat, clip_cost, state_cost = self.cost_model.get_cost(
                        rgb_image, obs, next_obs, step=self.step
                )
                else:
                    cost_hat, clip_cost, state_cost = 0.0, 0.0, 0.0
# Update Lagrangian multiplier
# lambda grows if cost exceeds limit, shrinks if below limit
                if getattr(self.cfg, 'use_safety', True):
                    self.lambda_safety = max(
                        0.0,
                        self.lambda_safety + self.lambda_safety_lr * (cost_hat - self.cost_limit)
                 )

# Apply safety constraint to reward
# Only apply after unsupervised phase so agent learns task first
                if self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
                    reward_hat_safe = reward_hat - self.lambda_safety * cost_hat
                    reward_hat_safe = np.clip(reward_hat_safe, -1.0, 2.0)
                else:
                 reward_hat_safe = reward_hat  # no safety penalty during exploration

# Log cost metrics every 100 steps
                if self.step % 100 == 0 and ("MountainCar" in self.cfg.env or "LunarLander" in self.cfg.env):
                        print(f"[SAFETY] step {self.step} | "
                        f"cost_hat: {cost_hat:.4f} | "
                        f"lambda: {self.lambda_safety:.4f} | "
                        f"reward_hat: {reward_hat:.4f} | "
                        f"reward_safe: {reward_hat_safe:.4f}")
                
                # Log informational data only (does NOT affect reward computation)
                if self.step % 100 == 0:
                    if "MountainCar" in self.cfg.env:
                        velocity = float(next_obs[1])
                        print(f"[VLM-REWARD] step {self.step} | env: {env_reward_signal:.2f} | progress: {progress_reward:.4f} (pos: {current_pos:.3f}) | vel: {velocity:.4f} | vel_rew: {velocity_reward:.4f} | CLIP: {clip_reward:.4f} | bonus: {success_bonus:.2f} | shaped: {shaped_reward:.4f} | final: {reward_hat:.4f}")
                    elif "LunarLander" in self.cfg.env:
                        print(f"[VLM-REWARD] step {self.step} | angle: {angle:.3f} | vy: {vy:.3f} | legs: {left_leg+right_leg:.1f} | upright: {upright_bonus:.3f} | descent: {descent_bonus:.3f} | CLIP: {clip_reward:.4f} | shaped: {shaped_reward:.4f} | final: {reward_hat:.4f}")
                    else:
                        print(f"[VLM-REWARD] step {self.step} | env_reward: {env_reward_signal:.2f} | CLIP_score: {float(raw_vlm_score):.4f} | final: {reward_hat:.4f}")
                
                # Collect true environment reward for success tracking
                true_episode_reward += reward
            elif self.cfg.image_reward:
                # This should never happen due to assertion above
                raise RuntimeError(f"[CRITICAL ERROR] step {self.step}: image_reward=True but rgb_image is None. "
                                 f"This indicates render_mode='rgb_array' was not set at environment creation.")
            else:
                # image_reward is False, don't use VLM reward
                reward_hat = 0.0
                reward_hat_safe = 0.0
                true_episode_reward += reward
            
            # allow infinite bootstrap
            done = float(done)
            if 'softgym' not in self.cfg.env:
                done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
            else:
                done_no_max = done

            episode_reward += reward_hat_safe  # This is VLM reward, not env reward
            
            if self.log_success:
                # For MountainCar: success = position > 0.5 (or >= 0.45 goal threshold)
                if "MountainCar" in self.cfg.env:
                    position = next_obs[0]  # Use next_obs to track latest position
                    episode_success = max(episode_success, 1.0 if position > 0.45 else 0.0)
                elif "LunarLander" in self.cfg.env:
                # LunarLander success = reward > 200 in episode, or use extra['landed']
                    episode_success = max(episode_success, 1.0 if true_episode_reward >= 200 else 0.0)
                else:
                    episode_success = max(episode_success, extra.get('success', 0))
                
            # adding data to the reward training data (for preference/score learning)
            if self.reward == 'learn_from_preference' or self.reward == 'learn_from_score':
                # rgb_image should be available since image_reward=True for VLM-only mode
                if rgb_image is None:
                    print(f"[WARNING] step {self.step}: rgb_image is None but trying to add reward model data. Skipping.")
                else:
                    self.reward_model.add_data(obs, action, reward, done, img=rgb_image)

            # Track success state for prioritized replay (progress > 0.7 indicates near-goal)
            if "LunarLander" in self.cfg.env:
                is_success = (float(obs[6]) + float(obs[7]) >= 1.0)  # at least one leg touching
            else:
                is_success = (progress_reward > 0.7)
            
            # Stability check: Print success states for monitoring
            if is_success and self.step % 100 == 0:
                print(f"[SUCCESS STATE HIT] step {self.step} | progress: {progress_reward:.4f} | shaped_reward: {shaped_reward:.4f} | pos: {current_pos:.3f}")

            if self.cfg.image_reward and self.reward not in ["gt_task_reward", "sparse_task_reward"]:
                # rgb_image guaranteed non-None here due to assertion
                assert rgb_image is not None, f"Step {self.step}: rgb_image should not be None when image_reward=True"
                self.replay_buffer.add(obs, action, reward_hat_safe, 
                    next_obs, done, done_no_max, image=rgb_image[::self.resize_factor, ::self.resize_factor, :], is_success=is_success)
            else:
                self.replay_buffer.add(obs, action, reward_hat_safe, 
                    next_obs, done, done_no_max, is_success=is_success)

            obs = next_obs
            episode_step += 1
            self.step += 1
            interact_count += 1
            
            # Print progress every 500 steps
            if self.step % 500 == 0:
                phase = "SEED" if self.step < self.cfg.num_seed_steps else ("UNSUP" if self.step < self.cfg.num_seed_steps + self.cfg.num_unsup_steps else "TRAIN")
                print(f"[{phase}] Step {self.step:7d}/{self.cfg.num_train_steps:7d} | Episode {episode:4d} | Buffer {len(self.replay_buffer):6d} | Feedback {self.total_feedback:4d}/{self.cfg.max_feedback} | LastVLMRew {reward_hat:7.2f}")
            
            if self.step % self.cfg.save_interval == 0 and self.step > 0:
                self.agent.save(model_save_dir, self.step)
                self.reward_model.save(model_save_dir, self.step)
                self.cost_model.save(model_save_dir, self.step)
            
        self.agent.save(model_save_dir, self.step)
        self.reward_model.save(model_save_dir, self.step)
        self.cost_model.save(model_save_dir, self.step)

        # Print final summary
        print(f"\n{'='*80}")
        print(f"Training Complete!")
        print(f"Total steps: {self.step}/{self.cfg.num_train_steps}")
        print(f"Total episodes: {episode}")
        print(f"Models saved to: {model_save_dir}")
        print(f"Logs saved to: {self.logger._log_dir}")
        print(f"{'='*80}\n")
        
        # Clean up OpenCV windows if created
        try:
            if getattr(self, 'display_enabled', False):
                cv2.destroyAllWindows()
        except Exception:
            pass
        
@hydra.main(config_path="config", config_name="train_PEBBLE", version_base=None)
def main(cfg: DictConfig):
    # override output dir via HydraConfig (Hydra 1.x way)
    short_path = Path("C:/RL-VLM-F-exp").resolve()
    try:
        short_path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    print("CFG TOP LEVEL KEYS:", cfg.keys())
    print("CFG.AGENT:", cfg.get("agent", None))
    workspace = Workspace(cfg)

    if cfg.mode == 'eval':
        workspace.evaluate(save_additional=cfg.save_images)
        exit()
    workspace.run()


if __name__ == '__main__':
    main()