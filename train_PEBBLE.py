#!/usr/bin/env python3
import numpy as np
import torch
import os
import time
import pickle as pkl

from logger import Logger
from replay_buffer import ReplayBuffer
from reward_model import RewardModel
from reward_model_score import RewardModelScore
from collections import deque
from prompt import clip_env_prompts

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
        self.reward = self.cfg.reward # what types of reward to use
        self.logger = Logger(
            self.work_dir,
            save_tb=cfg.log_save_tb,
            log_frequency=cfg.log_frequency,
            agent=cfg.agent.name)
        
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        self.log_success = False
        
        current_file_path = os.path.dirname(os.path.realpath(__file__))
        os.system("cp {}/prompt.py {}/".format(current_file_path, self.logger._log_dir))
        
        # make env
        if 'metaworld' in cfg.env:
            self.env = utils.make_metaworld_env(cfg)
            self.log_success = True
        elif cfg.env in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "Pendulum-v0"]:
            self.env = utils.make_classic_control_env(cfg)
        elif 'softgym' in cfg.env:
            self.env = utils.make_softgym_env(cfg)
        else:
            self.env = utils.make_env(cfg)
        
        cfg.agent.params.obs_dim = self.env.observation_space.shape[0]
        cfg.agent.params.action_dim = self.env.action_space.shape[0]
        cfg.agent.params.action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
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
        if "Cloth" in cfg.env:
            image_height = image_width = 360
            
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
        cached_label_path = os.path.abspath(r"C:\Users\User\Downloads\test\RL-VLM-F\data\cached_labels\CartPole-v1\0")
        # Validate existence and fail loudly if missing
        if not os.path.exists(cached_label_path):
            raise RuntimeError(f"Cached labels not found at {cached_label_path}. Aborting as cached labels are required for vision-based reward.")
        print(f"Using cached labels from {cached_label_path}")


        # For offline runs: if using RewardModelScore, force use of cached labels only
        if reward_model_class is RewardModelScore:
            vlm_label_arg = True
            vlm_arg = 'cached_only'
        else:
            vlm_label_arg = cfg.vlm_label
            vlm_arg = cfg.vlm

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
            obs = self.env.reset()
            if "metaworld" in self.cfg.env:
                obs = obs[0]

            self.agent.reset()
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
                elif self.cfg.env in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "Pendulum-v0"]:
                    rgb_image = self.env.render(mode='rgb_array')
                else:
                    rgb_image = self.env.render(mode='rgb_array')

                if 'softgym' not in self.cfg.env:
                    images.append(rgb_image)

                episode_reward += reward
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])
                    
                t_idx += 1
                if self.cfg.mode == 'eval' and t_idx > 50:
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

    def _normalize_clip_reward(self, diff, d_min=-0.05, d_max=0.05, scale_factor=1.0):
        """Min-max normalization for CLIP difference to [0, 1] scale.
        Maps worst-case (d_min) to 0, best-case (d_max) to 1.
        """
        reward_norm = (diff - d_min) / (d_max - d_min)
        # Clip to ensure stability
        reward_norm = max(0.0, min(1.0, reward_norm))
        return scale_factor * reward_norm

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
                good_prompt = "a cartpole balanced upright"
                bad_prompt = "a cartpole falling down"
                good_score = clip_image_text_matching(rgb_image, good_prompt)
                bad_score = clip_image_text_matching(rgb_image, bad_prompt)
                # raw difference between good and bad similarity
                raw_diff = float(good_score) - float(bad_score)
                if self.cfg.flip_vlm_label:
                    raw_diff = -raw_diff
                # Apply min-max normalization: map [-0.05, 0.05] to [0, 1]
                # Expected: falling poles → near 0, upright poles → near 1
                reward_hat = self._normalize_clip_reward(raw_diff, d_min=-0.05, d_max=0.05, scale_factor=1.0)
                print(f"[REWARD SOURCE] CLIP good: {good_score:.4f} bad: {bad_score:.4f} raw_diff: {raw_diff:.4f} normalized: {reward_hat:.4f}")
                return reward_hat, 'CLIP'
        except Exception:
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
        
        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10) 
        start_time = time.time()

        interact_count = 0
        reward_learning_acc = 0
        vlm_acc = 0
        eval_cnt = 0
        while self.step < self.cfg.num_train_steps:
            if done:
                if self.step > 0:
                    self.logger.log('train/duration', time.time() - start_time, self.step)
                    self.logger.log('train/reward_learning_acc', reward_learning_acc, self.step)
                    self.logger.log('train/vlm_acc', vlm_acc, self.step)
                    for key, value in extra.items():
                        self.logger.log('train/' + key, value, self.step)
                    start_time = time.time()
                    
                    if "Cloth" in self.cfg.env:
                        self.logger.dump(
                            self.step, save=((self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps)))
                    else:
                        self.logger.dump(
                            self.step, save=((self.step > self.cfg.num_seed_steps)))

                # evaluate agent periodically
                if self.step > 0 and self.step % self.cfg.eval_frequency == 0:
                    self.logger.log('eval/episode', episode, self.step)
                    self.evaluate()
                    eval_cnt += 1
                
                self.logger.log('train/episode_reward', episode_reward, self.step)
                self.logger.log('train/true_episode_reward', true_episode_reward, self.step)
                self.logger.log('train/total_feedback', self.total_feedback, self.step)
                self.logger.log('train/labeled_feedback', self.labeled_feedback, self.step)
                
                if self.log_success:
                    self.logger.log('train/episode_success', episode_success,
                        self.step)
                    self.logger.log('train/true_episode_success', episode_success,
                        self.step)

                obs = self.env.reset()
                if "metaworld" in self.cfg.env:
                    obs = obs[0]
                self.agent.reset()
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
                print("finished unsupervised exploration!!")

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
                    self.replay_buffer.relabel_with_predictor(self.reward_model)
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
                        self.replay_buffer.relabel_with_predictor(self.reward_model)
                        self.reward_model.train()
                        interact_count = 0
                        
                self.agent.update(self.replay_buffer, self.logger, self.step, 1)
                
            # unsupervised exploration
            elif self.step > self.cfg.num_seed_steps:
                if self.step % 1000 == 0:
                    print("unsupervised exploration!!")
                self.agent.update_state_ent(self.replay_buffer, self.logger, self.step, 
                                            gradient_update=1, K=self.cfg.topK)
            try: # for handle stupid gym wrapper change 
                next_obs, reward, done, extra = self.env.step(action)
            except:
                next_obs, reward, terminated, truncated, extra = self.env.step(action)
                done = terminated or truncated
            ep_info.append(extra)

            # Only consider image-based rewards or cached VLM labels (BLIP/GPT online calls disabled)
            if self.cfg.vlm_label or self.reward in ['clip_image_text_matching'] or (self.cfg.image_reward and self.reward not in ["gt_task_reward", "sparse_task_reward"]):
                if "metaworld" in self.cfg.env:
                    rgb_image = self.env.render()
                    rgb_image = rgb_image[::-1, :, :]
                    if "drawer" in self.cfg.env or "sweep" in self.cfg.env:
                        rgb_image = rgb_image[100:400, 100:400, :]
                elif self.cfg.env in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "Pendulum-v0"]:
                    rgb_image = self.env.render(mode='rgb_array')
                elif 'softgym' in self.cfg.env:
                    rgb_image = self.env.render(mode='rgb_array', hide_picker=True)
                else:
                    rgb_image = self.env.render(mode='rgb_array')

                if self.cfg.image_reward and \
                    'Water' not in self.cfg.env and \
                        'Rope' not in self.cfg.env:
                    rgb_image = cv2.resize(rgb_image, (self.image_height, self.image_width)) # NOTE: resize image here
                    # debug print image shape occasionally
                    if self.step % 100 == 0:
                        try:
                            print(f"[DEBUG] step {self.step} image shape: {rgb_image.shape}")
                            # save a debug image to the run log directory for quick inspection
                            try:
                                save_path = os.path.join(self.logger._log_dir, f"test_frame_step{self.step}.png")
                                Image.fromarray(rgb_image).save(save_path)
                                print(f"[DEBUG] saved image to {save_path}")
                            except Exception as e:
                                print(f"[DEBUG] failed to save image: {e}")
                        except Exception:
                            print(f"[DEBUG] step {self.step} image shape: None")
                # real-time display via OpenCV (replace MoviePy)
                try:
                    if self.display_enabled:
                        frame = rgb_image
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
                traj_images.append(rgb_image)

            else:
                rgb_image = None

            # Compute reward using enforced priority: cached labels -> CLIP -> learned model
            if self.reward in ['learn_from_preference', 'learn_from_score', 'clip_image_text_matching'] and (self.cfg.image_reward or self.cfg.vlm_label or self.reward == 'clip_image_text_matching'):
                raw_reward_hat, reward_source = self._get_reward_from_sources(rgb_image, obs, action, reward)
                # Mix CLIP / cached label signals (now in [0, 1] after min-max normalization) with environment reward
                try:
                    alpha = float(self.cfg.reward.alpha)
                except Exception:
                    alpha = 0.05
                try:
                    scale = float(self.cfg.reward.scale_factor)
                except Exception:
                    scale = 1.0

                if reward_source in ('CLIP', 'cached_labels'):
                    # raw_reward_hat is already in [0, 1] from min-max normalization
                    # Simply add it scaled to the task reward
                    clip_bonus = float(raw_reward_hat) * scale * alpha
                    reward_hat = float(reward) + clip_bonus
                    if self.step % 100 == 0:
                        print(f"[REWARD] step {self.step} source: {reward_source} clip_norm:{raw_reward_hat:.4f} bonus:{clip_bonus:.4f} final:{reward_hat:.4f} (task:{reward:.4f})")
                else:
                    reward_hat = raw_reward_hat
                    if self.step % 100 == 0:
                        print(f"[REWARD] step {self.step} source: {reward_source} value: {reward_hat}")
            elif self.reward == 'gt_task_reward':
                reward_hat = reward
            elif self.reward == 'sparse_task_reward':
                reward_hat = extra['success']
            else:
                reward_hat = reward

            # allow infinite bootstrap
            done = float(done)
            if 'softgym' not in self.cfg.env:
                done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
            else:
                done_no_max = done

            episode_reward += reward_hat
            true_episode_reward += reward
            
            if self.log_success:
                episode_success = max(episode_success, extra['success'])
                
            # adding data to the reward training data
            if self.reward == 'learn_from_preference' or self.reward == 'learn_from_score':
                self.reward_model.add_data(obs, action, reward, done, img=rgb_image)

            if self.cfg.image_reward and self.reward not in ["gt_task_reward", "sparse_task_reward"]:
                self.replay_buffer.add(obs, action, reward_hat, 
                    next_obs, done, done_no_max, image=rgb_image[::self.resize_factor, ::self.resize_factor, :])
            else:
                self.replay_buffer.add(obs, action, reward_hat, 
                    next_obs, done, done_no_max)

            obs = next_obs
            episode_step += 1
            self.step += 1
            interact_count += 1
            
            if self.step % self.cfg.save_interval == 0 and self.step > 0:
                self.agent.save(model_save_dir, self.step)
                self.reward_model.save(model_save_dir, self.step)
            
        self.agent.save(model_save_dir, self.step)
        self.reward_model.save(model_save_dir, self.step)
        # Clean up OpenCV windows if created
        try:
            if getattr(self, 'display_enabled', False):
                cv2.destroyAllWindows()
        except Exception:
            pass
        
@hydra.main(config_path='config/train_PEBBLE.yaml', strict=True)
def main(cfg: DictConfig):
    # override Hydra's default output dir to a short path
    short_path = Path("C:/RL-VLM-F-exp").resolve()
    try:
        short_path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    # Try to set hydra run dir if present in cfg; otherwise fallback to changing cwd
    try:
        cfg.hydra.run.dir = str(short_path)
        cfg.hydra.job.name = "run0"
    except Exception:
        try:
            os.chdir(str(short_path))
        except Exception:
            pass

    workspace = Workspace(cfg)

    if cfg.mode == 'eval':
        workspace.evaluate(save_additional=cfg.save_images)
        exit()
    workspace.run()

if __name__ == '__main__':
    main()