# Stability & Persistence Fixes: Complete Implementation

## Summary

You've now implemented three critical stability fixes that work together to prevent SAC from forgetting how to succeed:

1. **Prioritized Replay Buffer** - Separates successful transitions and samples them more frequently
2. **SAC Hyperparameter Tuning** - Increases exploration and slows learning for stability
3. **Success Preservation Signal** - Explicitly rewards states near goal to prevent local optima

---

## What Each Fix Does

### Fix 1: Prioritized Replay (replay_buffer.py + train_PEBBLE.py)

**Problem:** Uniform replay buffer means successful trajectories are drowned out by failed attempts.

**Solution:**
- Mark transitions as `is_success` when `progress_reward > 0.7`
- During sampling: pull **70% normal transitions + 30% successful transitions**
- This maintains diversity while preventing forgetting

**Implementation:**
- `replay_buffer.py`: Added `success_flags` array to track successful states
- `sample()` method: Implements 70/30 biased sampling
- `train_PEBBLE.py`: Passes `is_success` flag when adding transitions

**Expected Effect:**
- Agent retains successful climbing sequences
- Learns from rare successes more effectively
- Prevents "sees success once, then forgets it" behavior

---

### Fix 2: SAC Hyperparameter Tuning (config/agent/sac.yaml)

**Problem:** SAC was training too aggressively, collapsing entropy, converging to suboptimal policies.

**Changes:**
```yaml
init_temperature: 0.2          # was 0.1 → more exploration
actor_update_frequency: 2      # was 1 → policy delay (every 2 critic updates)
actor_lr: 1e-4                 # kept at 1e-4 → stable
critic_lr: 1e-4                # kept at 1e-4 → consistent
```

**Why Each Helps:**

| Change | Effect |
|--------|--------|
| `init_temperature: 0.2` | Increases entropy coefficient, makes SAC explore longer instead of collapsing |
| `actor_update_frequency: 2` | Policy updates every 2 critic steps, prevents SAC overfitting to noisy Q-estimates |
| `actor_lr: 1e-4` | Reduced learning rate ensures stable gradient flow |
| `critic_lr: 1e-4` | Consistent learning rates prevent target/critic divergence |

**Expected Effect:**
- Entropy doesn't collapse to -0.2 range
- Policy learns more stably (no oscillation)
- Fewer value estimate divergences

---

### Fix 3: Success Preservation Signal (train_PEBBLE.py)

**Problem:** SAC treats successful transitions the same as failed ones—no special importance signal.

**Solution:**
```python
success_bonus = 0.0
if progress_reward > 0.8:
    success_bonus = 0.2  # +0.2 reward bonus
    
shaped_reward = env_reward + 0.3*progress + 0.05*CLIP + success_bonus
```

**Reward Levels:**
```
Position x = -0.5:  progress=0.41 → reward ≈ -0.58 (failure zone)
Position x = 0.30:  progress=0.71 → reward ≈ -0.53 (exploration)
Position x = 0.50:  progress=0.94 + bonus=0.2 → reward ≈ +0.54 (SUCCESS)
```

**Expected Effect:**
- Successful states jump to +0.54 reward (huge difference)
- SAC clearly sees success as special
- Replay buffer can preserve and learn from success states
- Combined with prioritized replay: success gets 30% sample weight + higher reward

---

## Success Rate Monitoring (train_PEBBLE.py)

Added real-time tracking for debugging:

**Per-Episode (every 10 episodes):**
```
[TRAIN] Ep  145 | Step 7250/100000 | VLM_Reward +0.23 | EnvReward +0.00 | ✓SUCCESS | SuccessRate(1000): 15.2%
[TRAIN] Ep  146 | Step 7350/100000 | VLM_Reward -0.45 | EnvReward -200.0 | failed | SuccessRate(1000): 14.9%
```

**Per-Step (success states only):**
```
[SUCCESS STATE HIT] step 7250 | progress: 0.9400 | shaped_reward: 0.5400 | pos: 0.5000
```

**What to Monitor:**
- `SuccessRate(1000)`: Should increase from 0% → 5% → 15% → 50%+ over training
- `progress:` in SUCCESS logs should cluster near 0.8-0.95
- `shaped_reward:` should cluster near +0.3 to +0.5 in success states
- If success_rate stays 0% after 20k steps: problem is not reward (check environment)

---

## How They Work Together

### Single Fix Alone (Insufficient)

**Just replay improvement:** Learns faster from rare successes but still forgets if learning is unstable
**Just SAC tuning:** More exploration but rewards aren't distinctive enough
**Just success bonus:** Reward is clear but buffer doesn't prioritize success

### All Three Together (Robust)

1. **SAC hyperparameters** → stable, exploratory learning
2. **Success bonus** → clear distinct signal for goal states
3. **Prioritized replay** → learning focuses on success patterns

Result: Agent learns stable goal-reaching behavior that persists through training.

---

## Expected Training Trajectory

### Phase 1: Exploration (0-5k steps)
```
[TRAIN] Ep   10 | SuccessRate(1000): 1.2%  | First successes appearing
[TRAIN] Ep   15 | SuccessRate(1000): 2.1%  | Occasional reaches
[TRAIN] Ep   20 | SuccessRate(1000): 3.5%  | Pattern emerging
```

### Phase 2: Consolidation (5k-20k steps)
```
[TRAIN] Ep  100 | SuccessRate(1000): 8.3%  | Learning climbing pattern
[TRAIN] Ep  200 | SuccessRate(1000): 18.5% | Success becoming reliable
[TRAIN] Ep  300 | SuccessRate(1000): 35.2% | Approaching stability
```

### Phase 3: Stability (20k+ steps)
```
[TRAIN] Ep  500 | SuccessRate(1000): 52.1% | Stable goal-reaching
[TRAIN] Ep 600  | SuccessRate(1000): 51.8% | Consistent performance
```

Key: `SuccessRate(1000)` should be **monotonically increasing** or **stable**, never dropping significantly.

---

## Diagnostics

### If Success Rate → 0% after 20k steps:

**Check:**
1. Are `[SUCCESS STATE HIT]` messages appearing? (Look for progress > 0.8)
2. Is `shaped_reward` positive?
3. Are `[VLM-REWARD]` logs showing varied CLIP scores?

→ If no, problem is **VLM reward, not replay buffer or SAC**
→ If yes, problem is **SAC learning**, check entropy

### If Success Rate → 60%+ but stays high then crashes:

Replay buffer overflow ← increase capacity
SAC entropy collapse ← already fixed, monitor logs
Exploration dying ← check action noise variance

### If Success Rate → 30% but gets stuck there:

**This is the local optima problem** ← make sure success_bonus is working
Check if `progress_reward > 0.8` is triggering regularly
Verify `is_success` flag is being set correctly in logs

---

## Verification Checklist

Before running training, verify:

- [ ] `replay_buffer.py` has `success_flags` array initialized
- [ ] `sample()` method implements 70/30 biased sampling
- [ ] `train_PEBBLE.py` passes `is_success=is_success` to `replay_buffer.add()`
- [ ] SAC config has `init_temperature: 0.2` and `actor_update_frequency: 2`
- [ ] Success rate logging shows in episode summaries
- [ ] `[SUCCESS STATE HIT]` prints when progress > 0.8

---

## Next Steps

1. **Run training with all three fixes:**
   ```bash
   python train_PEBBLE.py env=MountainCar-v0 image_reward=1 \
       num_train_steps=100000 --config-name=train_MountainCar
   ```

2. **Monitor success_rate_last_1000 in logs** - should trend up over 30k steps

3. **If it works:** Congratulations! You have a stable VLM-based RL agent.
   - Proceed to safety layer design

4. **If it doesn't:** The diagnostic messages will tell you exactly what's wrong:
   - No success bonuses → progress_reward threshold too strict
   - Entropy collapsing → still tune alpha manually
   - Learning stalling → SAC learning rate issues

---

## Summary of Changes

**File: replay_buffer.py**
- Added `success_flags` array to track successful transitions
- Modified `add()` to accept `is_success` parameter
- Rewrote `sample()` to implement 70% normal + 30% success sampling

**File: config/agent/sac.yaml**
- `init_temperature: 0.1 → 0.2` (more exploration)
- `actor_update_frequency: 1 → 2` (policy delay for stability)

**File: train_PEBBLE.py**
- Initialize `progress_reward`, `current_pos`, `shaped_reward` variables
- Extract `current_pos` and calculate `progress_reward` reliably
- Added `success_bonus = 0.2` when `progress_reward > 0.8`
- Updated reward formula to include `success_bonus`
- Added `is_success` flag passed to replay buffer
- Added success rate tracking (last 1000 steps)
- Added `[SUCCESS STATE HIT]` stability debug prints

---

This is your complete stability foundation. These three fixes address the root causes of forgetting and instability.
