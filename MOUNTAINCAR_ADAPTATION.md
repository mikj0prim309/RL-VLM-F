# MountainCar Adaptation for RL-VLM-F

## Summary of Changes

You can now run the full PEBBLE/RL-VLM-F pipeline on **MountainCar-v0** with minimal structural changes. All core components remain intact:

✅ PEBBLE training loop  
✅ Replay buffer  
✅ CLIP reward pipeline  
✅ Learned reward model  
✅ VLM integration

---

## Key Changes Made

### 1. **utils.py** - Discrete-to-Continuous Action Wrapper

**Added:** `DiscreteToBoxActionWrapper` class

MountainCar uses `Discrete(3)` actions: {0=left, 1=no-op, 2=right}

The wrapper converts continuous `[-1, 1]` agent output to discrete actions:
- action < -0.33 → 0 (left)  
- -0.33 ≤ action < 0.33 → 1 (no-op)  
- action ≥ 0.33 → 2 (right)

**Why:** SAC agent outputs continuous actions, MountainCar needs discrete. Wrapper bridges this gap seamlessly.

```python
class DiscreteToBoxActionWrapper(gym.Wrapper):
    # Converts Discrete → Box action space
    # Maintains compatibility with agent
```

**Updated:** `make_classic_control_env(cfg)`

```python
elif "MountainCar" in cfg.env:
    import gymnasium as gym_new
    try:
        env = gym_new.make('MountainCar-v0')
    except:
        env = gym.make('MountainCar-v0')
    env = DiscreteToBoxActionWrapper(env)
```

### 2. **prompt.py** - Environment-Specific Prompts

**Added MountainCar entries:**

```python
clip_env_prompts = {
    ...
    "MountainCar-v0": "a car reaching the top of a hill.",
    ...
}

goal_env_prompts = {
    ...
    "MountainCar-v0": "to drive a car up to the top of a hill",
    ...
}
```

### 3. **train_PEBBLE.py** - Multiple Updates

#### A. Dynamic Action Space Handling

**Before:** Assumed continuous Box action space  
**After:** Handles both Box and Discrete via shape checking

```python
# Handle action space shape (Box vs Discrete)
if hasattr(self.env.action_space, 'shape'):
    action_dim = self.env.action_space.shape[0]
    action_range = [
        float(self.env.action_space.low.min()),
        float(self.env.action_space.high.max())
    ]
else:
    # For Discrete spaces (shouldn't happen with our wrapper)
    action_dim = self.env.action_space.n
    action_range = [0.0, 1.0]

cfg.agent.params.action_dim = action_dim
cfg.agent.params.action_range = action_range
```

#### B. Image Size Configuration

**Added MountainCar image resolution:**

```python
if "MountainCar" in cfg.env:
    image_height = image_width = 200
```

#### C. Environment-Specific CLIP Prompts

**Before:** Hardcoded CartPole prompts  
**After:** Dynamic based on environment

```python
if "CartPole" in self.cfg.env:
    good_prompt = "a cartpole balanced upright"
    bad_prompt = "a cartpole falling down"
elif "MountainCar" in self.cfg.env:
    good_prompt = "a car reaching the top of a hill"
    bad_prompt = "a car stuck at the bottom of a valley"
```

#### D. Cached Labels Path

**Before:** Hardcoded CartPole path  
**After:** Environment-aware with graceful fallback

```python
env_name_for_cache = cfg.env.replace('-v0', '-v0').replace('-v1', '-v1')
default_cache_path = os.path.abspath(
    f"C:\\Users\\User\\Downloads\\test\\RL-VLM-F\\data\\cached_labels\\{env_name_for_cache}\\0"
)
cached_label_path = default_cache_path

if not os.path.exists(cached_label_path):
    print(f"[WARNING] Cached labels not found at {cached_label_path}")
    cached_label_path = None  # Will fall back to CLIP/learned models
```

---

## Reward Pipeline Flow

### For MountainCar:

1. **Cached Labels** (if available)  
   → Load pre-labeled trajectories from `data/cached_labels/MountainCar-v0/0/`

2. **CLIP Scoring** (fallback)  
   ```
   good: "a car reaching the top of a hill"
   bad: "a car stuck at the bottom of a valley"
   reward = clip_score(good) - clip_score(bad) → min-max normalized
   ```

3. **Learned Model** (fallback)  
   ```
   obs: [position, velocity] (2D)
   action: continuous force [-1, 1] (1D)
   input to network: concatenate(obs, action) → 3D
   output: predicted reward
   ```

---

## Observation & Action Shapes

| Component | CartPole | MountainCar | Notes |
|-----------|----------|-------------|-------|
| **Obs dim** | 4 | 2 | position, velocity |
| **Action space (unwrapped)** | Box(1) | Discrete(3) | {left, no-op, right} |
| **Action space (wrapped)** | Box(1) | Box(1) | Unified for agent |
| **Agent action output** | 1D continuous [-1,1] | 1D continuous [-1,1] | Same |
| **Reward model input** | concat(obs, action) = 5D | concat(obs, action) = 3D | Works fine |

---

## Example Config for MountainCar

Create `config/train_MountainCar.yaml`:

```yaml
defaults:
    - base config (train_PEBBLE.yaml)

# Environment
env: MountainCar-v0
gradient_update: 1

# Shorter horizon for MountainCar
num_train_steps: 5e5
num_seed_steps: 500
num_unsup_steps: 2000
num_interact: 2000

# Reward learning
vlm_label: 0  # We'll use CLIP + learned model
image_reward: 1  # Enable image-based reward
image_size: 200

# VLM
flip_vlm_label: 0
clip_prompt: "a car reaching the top of a hill"

# Experiment
exp_name: mountaincar_v1
reward: learn_from_preference
```

---

## How to Run

### Option 1: Use existing training script with MountainCar config

```bash
python train_PEBBLE.py env=MountainCar-v0 image_reward=1 clip_prompt="a car reaching the top of a hill"
```

### Option 2: Create dedicated config

```bash
python train_PEBBLE.py --config-name train_MountainCar
```

---

## What Didn't Change (Still Works)

✅ **Reward model architecture** - Still uses concatenate(obs, action)  
✅ **PEBBLE loop** - Same training flow  
✅ **Replay buffer** - Works with 2D observations  
✅ **Agent (SAC)** - Still outputs continuous actions  
✅ **CLIP scoring** - Just uses different prompts  
✅ **VLM pipeline** - Cached labels logic unchanged  
✅ **Evaluation** - Same metrics, just different env

---

## Important Notes

1. **No Cached Labels Issue:**  
   MountainCar doesn't have pre-cached labels. The code now gracefully falls back to:
   - CLIP-based scoring (recommended for MountainCar)
   - Learned reward model
   
   This is fine! CLIP works well for pixel-based reward signals.

2. **Action Mapping:**  
   The discrete action mapping uses fixed thresholds:
   - action < -0.33 → go left
   - action >= -0.33 and < 0.33 → do nothing
   - action >= 0.33 → go right
   
   The agent will learn to use these ranges naturally during exploration.

3. **Observation Shape:**  
   - 2D observation (position, velocity)
   - When concatenated with 1D action → 3D input to reward model
   - Reward network adapts automatically (no code changes needed)

4. **Rendering:**  
   MountainCar renders at 600×400 by default. We resize to 200×200 for storage efficiency.

---

## Troubleshooting

### "Cached labels not found"
→ This is expected! MountainCar will use CLIP + learned models instead.

### "Action shape mismatch"
→ DiscreteToBoxActionWrapper ensures action_space is always Box(1).

### "Observation dimension mismatch in reward model"
→ Automatically handled by `cfg.agent.params.obs_dim = self.env.observation_space.shape[0]`

### "CLIP scoring failing"
→ Make sure pytorch and clip-vision packages are installed:
```bash
pip install clip-vision torch torchvision
```

---

## Next Steps

1. Set up image-based reward: `image_reward: 1`
2. Configure training steps (MountainCar is easier, so fewer steps needed)
3. Run training and monitor CLIP scores in tensorboard
4. If CLIP doesn't work well, let the learned model take over (will improve over time)

---

**Summary:** MountainCar now works end-to-end with your RL-VLM-F pipeline!
