# MountainCar Adaptation Validation Checklist

## Before You Start Training

Run this checklist to ensure everything is set up correctly.

---

## ✓ Code Modifications

- [ ] **utils.py** - DiscreteToBoxActionWrapper class exists
  ```bash
  grep -n "class DiscreteToBoxActionWrapper" utils.py
  # Should show: DiscreteToBoxActionWrapper defined around line 21
  ```

- [ ] **utils.py** - make_classic_control_env handles MountainCar
  ```bash
  grep -n "MountainCar" utils.py
  # Should show: MountainCar import and wrapping around line 91-96
  ```

- [ ] **prompt.py** - MountainCar prompts added
  ```bash
  grep -n "MountainCar" prompt.py
  # Should show 2 occurrences: clip_env_prompts and goal_env_prompts
  ```

- [ ] **train_PEBBLE.py** - Dynamic action space handling
  ```bash
  grep -n "hasattr(self.env.action_space, 'shape')" train_PEBBLE.py
  # Should show: action space shape handling around line 67-78
  ```

- [ ] **train_PEBBLE.py** - CLIP prompts are dynamic
  ```bash
  grep -n "if \"MountainCar\" in self.cfg.env:" train_PEBBLE.py
  # Should show: MountainCar-specific CLIP prompts in _get_reward_from_sources
  ```

- [ ] **config/train_MountainCar.yaml** - Config file exists
  ```bash
  ls -la config/train_MountainCar.yaml
  # Should exist with MountainCar settings
  ```

---

## ✓ Python Environment

- [ ] Python version is 3.8+
  ```bash
  python --version
  # Expected: Python 3.8.x or higher
  ```

- [ ] Gym/Gymnasium is installed
  ```bash
  pip list | grep gym
  # Expected: gym and/or gymnasium listed
  ```

- [ ] PyTorch is installed
  ```bash
  python -c "import torch; print(torch.__version__)"
  # Expected: 1.9.0+ output
  ```

- [ ] CLIP vision is available
  ```bash
  python -c "from vlms.clip_infer import clip_infer_score; print('CLIP OK')"
  # Expected: CLIP OK
  ```

- [ ] Hydra is installed
  ```bash
  python -c "import hydra; print(hydra.__version__)"
  # Expected: hydra version
  ```

---

## ✓ Environment Setup

- [ ] MountainCar environment loads
  ```bash
  python -c "import gymnasium as gym; env = gym.make('MountainCar-v0'); print('MountainCar OK')"
  # Expected: MountainCar OK (no errors)
  ```

- [ ] Wrapper works
  ```python
  import gym
  import gymnasium as gym_new
  from utils import DiscreteToBoxActionWrapper
  
  env = gym_new.make('MountainCar-v0')
  env = DiscreteToBoxActionWrapper(env)
  print(f"Action space: {env.action_space}")  # Box(1)
  print(f"Observation space: {env.observation_space}")  # Box(2)
  
  obs, info = env.reset()
  action = [[0.5]]
  obs_next, reward, done, _, info = env.step(action)
  print(f"Obs shape: {obs_next.shape}")  # (2,)
  print("Wrapper OK")
  ```

---

## ✓ Configuration

- [ ] Config file is valid YAML
  ```bash
  python -c "import yaml; yaml.safe_load(open('config/train_MountainCar.yaml'))"
  # Should parse without errors
  ```

- [ ] Key hyperparameters are set
  ```bash
  grep "env: MountainCar" config/train_MountainCar.yaml
  grep "image_reward: 1" config/train_MountainCar.yaml
  grep "num_train_steps:" config/train_MountainCar.yaml
  # All three should have output
  ```

- [ ] Output directory path is valid
  ```bash
  python -c "import os; os.makedirs('C:/RL-VLM-F-exp-mountaincar', exist_ok=True); print('Output dir OK')"
  # Should created directory without errors
  ```

---

## ✓ Data Setup

- [ ] Cached labels directory (optional, will fallback)
  ```bash
  ls -la data/cached_labels/
  # MountainCar labels are NOT expected, CLIP will be used instead
  ```

- [ ] Image size is set
  ```bash
  grep "image_size:" config/train_MountainCar.yaml
  # Expected: image_size: 200
  ```

---

## ✓ GPU Setup (if using CUDA)

- [ ] GPU is available
  ```bash
  python -c "import torch; print(torch.cuda.is_available())"
  # Expected: True
  ```

- [ ] CUDA device is accessible
  ```bash
  python -c "import torch; print(torch.cuda.get_device_name(0))"
  # Expected: GPU name (e.g., 'NVIDIA A100')
  ```

- [ ] PyTorch can allocate GPU memory
  ```bash
  python -c "import torch; x = torch.zeros(1000, 1000).cuda(); print(f'Allocated {x.element_size() * x.nelement() / 1e6:.1f} MB')"
  # Expected: MBs allocated without CUDA Out Of Memory error
  ```

---

## ✓ Quick Integration Test

Run this Python script to test the full pipeline:

```python
#!/usr/bin/env python3
import sys
sys.path.insert(0, '.')

print("=" * 60)
print("MOUNTAINCAR INTEGRATION TEST")
print("=" * 60)

# Test 1: Imports
print("\n[1] Testing imports...")
try:
    import gymnasium as gym_new
    import gym
    from utils import DiscreteToBoxActionWrapper
    from prompt import clip_env_prompts, goal_env_prompts
    import torch
    from vlms.clip_infer import clip_infer_score
    print("✓ All imports successful")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Test 2: Environment creation
print("\n[2] Testing environment creation...")
try:
    env = gym_new.make('MountainCar-v0')
    print(f"✓ MountainCar created: {env}")
except Exception as e:
    print(f"✗ Environment creation failed: {e}")
    sys.exit(1)

# Test 3: Wrapper
print("\n[3] Testing DiscreteToBoxActionWrapper...")
try:
    env = DiscreteToBoxActionWrapper(env)
    print(f"✓ Wrapper applied")
    print(f"  - Action space: {env.action_space}")
    print(f"  - Observation space: {env.observation_space}")
    assert env.action_space.shape == (1,), "Action space shape should be (1,)"
    assert env.observation_space.shape == (2,), "Obs space shape should be (2,)"
    print("✓ Action/observation spaces correct")
except Exception as e:
    print(f"✗ Wrapper test failed: {e}")
    sys.exit(1)

# Test 4: Reset/step
print("\n[4] Testing environment step...")
try:
    obs, info = env.reset(seed=42)
    print(f"✓ Reset: obs shape {obs.shape}, info {type(info)}")
    assert obs.shape == (2,), f"Obs should be (2,), got {obs.shape}"
    
    action = [0.5]
    obs_next, reward, done, _, info = env.step(action)
    print(f"✓ Step: obs shape {obs_next.shape}, reward {reward:.3f}, done {done}")
    assert obs_next.shape == (2,), f"Obs should be (2,), got {obs_next.shape}"
except Exception as e:
    print(f"✗ Step test failed: {e}")
    sys.exit(1)

# Test 5: Prompts
print("\n[5] Testing MountainCar prompts...")
try:
    assert "MountainCar-v0" in clip_env_prompts, "MountainCar not in clip_env_prompts"
    assert "MountainCar-v0" in goal_env_prompts, "MountainCar not in goal_env_prompts"
    print(f"✓ clip_prompt: '{clip_env_prompts['MountainCar-v0']}'")
    print(f"✓ goal_prompt: '{goal_env_prompts['MountainCar-v0']}'")
except Exception as e:
    print(f"✗ Prompts test failed: {e}")
    sys.exit(1)

# Test 6: Action mapping
print("\n[6] Testing action mapping...")
try:
    test_cases = [
        (-0.9, 0, "Left"),
        (-0.33, 1, "No-op"),
        (0.0, 1, "No-op"),
        (0.33, 2, "Right"),
        (0.9, 2, "Right"),
    ]
    for action_val, expected_discrete, label in test_cases:
        discrete = env._continuous_to_discrete(action_val)
        status = "✓" if discrete == expected_discrete else "✗"
        print(f"  {status} {action_val:6.2f} → {discrete} ({label})")
        assert discrete == expected_discrete
    print("✓ Action mapping correct")
except Exception as e:
    print(f"✗ Action mapping test failed: {e}")
    sys.exit(1)

# Test 7: GPU
print("\n[7] Testing GPU...")
try:
    if torch.cuda.is_available():
        print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
        x = torch.zeros(100, 100).cuda()
        print(f"✓ GPU memory allocation successful")
    else:
        print("⚠ GPU not available, will use CPU")
except Exception as e:
    print(f"✗ GPU test failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ ALL TESTS PASSED - Ready to train!")
print("=" * 60)
print("\nQuick start command:")
print("  python train_PEBBLE.py --config-name train_MountainCar")
```

Save as `test_mountaincar_setup.py` and run:
```bash
python test_mountaincar_setup.py
```

Expected output:
```
============================================================
MOUNTAINCAR INTEGRATION TEST
============================================================

[1] Testing imports...
✓ All imports successful

[2] Testing environment creation...
✓ MountainCar created: <TimeLimit<MountainCarEnv ...>>

[3] Testing DiscreteToBoxActionWrapper...
✓ Wrapper applied
  - Action space: Box([-1.], [1.], (1,), float32)
  - Observation space: Box([-0.6 -0.07], [0.6  0.07], (2,), float32)
✓ Action/observation spaces correct

[4] Testing environment step...
✓ Reset: obs shape (2,), info <class 'dict'>
✓ Step: obs shape (2,), reward -1.000, done False

[5] Testing MountainCar prompts...
✓ clip_prompt: 'a car reaching the top of a hill.'
✓ goal_prompt: 'to drive a car up to the top of a hill'

[6] Testing action mapping...
  ✓ -0.90 → 0 (Left)
  ✓ -0.33 → 1 (No-op)
  ✓  0.00 → 1 (No-op)
  ✓  0.33 → 2 (Right)
  ✓  0.90 → 2 (Right)
✓ Action mapping correct

[7] Testing GPU...
✓ GPU available: NVIDIA RTX 3090
✓ GPU memory allocation successful

============================================================
✓ ALL TESTS PASSED - Ready to train!
============================================================

Quick start command:
  python train_PEBBLE.py --config-name train_MountainCar
```

---

## ✓ Common Issues & Solutions

| Issue | Check | Solution |
|-------|-------|----------|
| **ModuleNotFoundError: No module named 'gymnasium'** | `pip list \| grep gym` | `pip install gymnasium` |
| **CUDA out of memory** | `nvidia-smi` | Reduce `reward_batch` or use `device=cpu` |
| **Action space shape mismatch** | `env.action_space` | Check DiscreteToBoxActionWrapper is applied |
| **Obs dimension mismatch** | `env.observation_space` | Should be (2,) for MountainCar |
| **CLIP not found** | Python imports | Install CLIP: `pip install clip-vision` |
| **Config not found** | File exists | Use `--config-name train_MountainCar` |
| **Cached labels missing** | No error expected | Will use CLIP instead, that's fine! |

---

## ✓ You're Ready When:

- [x] All code modifications in-place
- [x] Environment loads and wraps correctly
- [x] Action space is (1,) and obs space is (2,)  
- [x] MountainCar prompts are in prompt.py
- [x] Config file exists
- [x] Integration test passes
- [x] GPU is available (or set `device=cpu`)

---

## Next Steps

1. **Run integration test:** `python test_mountaincar_setup.py`
2. **Start training:** `python train_PEBBLE.py --config-name train_MountainCar`
3. **Monitor progress:** `tensorboard --logdir C:/RL-VLM-F-exp-mountaincar`
4. **Watch for success:** Agent should reach the goal around step 50k-100k

---

## Success Indicators

After 10k-20k training steps, look for:
- ✓ Episode rewards increasing
- ✓ CLIP scores showing "car reaching hill" signals
- ✓ Agent occasionally reaching position > 0.5
- ✓ No crashes or errors in logs

**Happy training! 🚗⛰️**
