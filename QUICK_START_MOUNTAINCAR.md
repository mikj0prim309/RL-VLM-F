# Quick Start: Running MountainCar with RL-VLM-F

## Files Modified

✅ `utils.py` - Added `DiscreteToBoxActionWrapper` and MountainCar support  
✅ `prompt.py` - Added MountainCar CLIP prompts  
✅ `train_PEBBLE.py` - Dynamic action space handling, image size, CLIP prompts  
✅ NEW: `config/train_MountainCar.yaml` - Optimized hyperparameters  
✅ NEW: `MOUNTAINCAR_ADAPTATION.md` - Full technical documentation

---

## Quick Start Commands

### Option 1: Minimal Command (Use defaults)
```bash
python train_PEBBLE.py env=MountainCar-v0 image_reward=1
```

### Option 2: Use MountainCar Config (Recommended)
```bash
python train_PEBBLE.py --config-name train_MountainCar
```

### Option 3: Custom Settings
```bash
python train_PEBBLE.py \
  env=MountainCar-v0 \
  image_reward=1 \
  num_train_steps=5e5 \
  clip_prompt="a car reaching the top of a hill" \
  reward.scale_factor=1.0 \
  reward.alpha=0.1
```

---

## Configuration Checklist

### REQUIRED Settings

- [ ] `env: MountainCar-v0`
- [ ] `image_reward: 1` (needed for CLIP)
- [ ] `image_size: 200`

### RECOMMENDED Hyperparameters

- [ ] `num_train_steps: 5e5` (shorter than CartPole)
- [ ] `num_seed_steps: 500` (less random exploration needed)
- [ ] `num_unsup_steps: 2000`
- [ ] `max_feedback: 500` (fewer labels needed)

### CLIP Reward Settings

- [ ] `reward.alpha: 0.1` (blend factor with task reward)
- [ ] `reward.scale_factor: 1.0`
- [ ] `clip_prompt: "a car reaching the top of a hill"`

### OPTIONAL: Disable Online VLM (faster)

- [ ] `vlm_label: 0` (don't query VLM online)
- [ ] `vlm: cached_only` (use cached labels only)

---

## How It Works: MountainCar Flow

```
1. Agent (SAC) outputs continuous action [-1, 1]
   ↓
2. DiscreteToBoxActionWrapper converts to discrete:
   - action < -0.33 → 0 (go left)
   - action ≥ -0.33 and < 0.33 → 1 (no-op)
   - action ≥ 0.33 → 2 (go right)
   ↓
3. MountainCar environment steps with discrete action
   ↓
4. Render RGB image (600×400 → resized to 200×200)
   ↓
5. COMPUTE REWARD:
   a) Check cached labels (not available for MountainCar)
   b) Compute CLIP scores:
      - good: "a car reaching the top of a hill"
      - bad: "a car stuck at the bottom of a valley"
      - reward = normalize(clip_score_good - clip_score_bad)
   c) Fallback to learned model if CLIP fails
   ↓
6. Store in replay buffer with image
   ↓
7. Train reward model & agent using PEBBLE
```

---

## Expected Results

| Metric | Expected | Notes |
|--------|----------|-------|
| **Episode length** | ~200 steps | MountainCar horizon is 200 |
| **Reward range** | [-200, 0] | Environment reward is ≤0 |
| **Success criteria** | Position > 0.5 | Reaching the flag on the right |
| **Training time** | ~1-2 hours | Depends on GPU |
| **Convergence** | ~100k steps | Should reach flag consistently |

---

## Debugging

### "Observation dimension mismatch"
```
Error: obs_dim should be 2 for MountainCar
Solution: This should be automatic. Check:
  cfg.agent.params.obs_dim = self.env.observation_space.shape[0]
```

### "Action shape error"
```
Error: Expected action shape (1,), got (3,)
Solution: DiscreteToBoxActionWrapper should handle this.
  Check: env.action_space.shape == (1,)
```

### "CLIP scoring failing"
```
Error: RuntimeError from clip_infer
Solution: Ensure CLIP is installed:
  pip install clip-vision torch torchvision
  
If still failing, disable CLIP and use learned model only:
  - Set large negative rewards to task reward instead
```

### "No cached labels"
```
Warning: Cached labels not found
Solution: This is EXPECTED and OK!
  - CLIP will handle it
  - Learned model will take over after initial phase
  - No need to pre-cache labels for MountainCar
```

---

## GPU Memory Requirements

- **Minimum:** 4GB VRAM
- **Recommended:** 8GB VRAM
- **For efficient training:** 16GB VRAM

If OOM:
```bash
python train_PEBBLE.py \
  env=MountainCar-v0 \
  device=cpu  # Fall back to CPU
  # OR reduce batch sizes
  reward_batch=32 \
  replay_buffer_capacity=100000
```

---

## Monitoring Training

### TensorBoard
```bash
tensorboard --logdir C:/RL-VLM-F-exp-mountaincar
```

### Key Metrics to Watch
- `train/episode_reward` - Should increase over time
- `train/true_episode_reward` - Task reward (should approach 0)
- `train/labeled_feedback` - Number of labeled comparisons
- `eval/episode_reward` - Evaluation performance

### Expected Learning Curve
- First 500 steps: Random exploration, low rewards
- 500-2500 steps: Unsupervised learning (state entropy)
- 2500+ steps: PEBBLE reward learning kicks in
- 50k+ steps: Should start reaching the goal consistently

---

## Key Differences from CartPole

| Aspect | CartPole | MountainCar | Impact |
|--------|----------|-------------|--------|
| **Episode length** | 100 steps | 200 steps | Set num_unsup_steps higher |
| **Observation** | 4D (x, v, θ, ω) | 2D (pos, vel) | Smaller input to reward model |
| **Action space** | Box(-1, 1) | Discrete(3) | Wrapped with converter |
| **Reward signal** | Continuous | Sparse (-1 per step) | CLIP reward crucial |
| **Goal** | Balance pole | Reach top | Different CLIP prompts |

---

## Summary Checklist Before Running

- [ ] Modified files are in place (utils.py, prompt.py, train_PEBBLE.py)
- [ ] CLIP/vision models installed
- [ ] Config file ready (use train_MountainCar.yaml)
- [ ] Output directory path valid (or use Hydra default)
- [ ] GPU available (or set device=cpu)
- [ ] Environment variable CUDA_VISIBLE_DEVICES set if needed

---

## Full Minimal Config

```yaml
# train_PEBBLE.py env=MountainCar-v0 --config-name train_MountainCar

env: MountainCar-v0
image_reward: 1
image_size: 200
num_train_steps: 5e5
num_seed_steps: 500
num_unsup_steps: 2000
reward.alpha: 0.1
clip_prompt: "a car reaching the top of a hill"
device: cuda
```

---

**You're ready to train MountainCar! Start with:**
```bash
python train_PEBBLE.py --config-name train_MountainCar
```
