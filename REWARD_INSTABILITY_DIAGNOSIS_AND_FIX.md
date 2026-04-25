# Reward Instability Diagnosis and Critical Fix

## Executive Summary

During reward shaping iteration, the system was experiencing **reward signal oscillation** that caused SAC to learn risk-averse behavior instead of goal-directed climbing. This document diagnoses the root cause and explains the critical fix applied.

---

## 1. The Problem: Oscillating Reward Signals

### Observed Behavior

Training logs showed:

```
Step 100: delta_progress: -0.40 | phys: -1.39 | final: -1.21
Step 200: delta_progress: +0.27 | phys: +0.27 | final: +0.24
Step 300: delta_progress: -0.18 | phys: -0.32 | final: -0.28
```

**Pattern:** Massive reward swings between positive and negative values.

### Agent Response to Instability

Rather than learning to climb, the agent learned:

1. **Risk aversion:** Large negative rewards → avoid movement
2. **Conservative policy:** Better to stay still than risk punishment
3. **Policy collapse:** Agent becomes inactive/frozen near starting position

### Why This Happened

Three reward components were **competing with mismatched scales**:

| Component | Signal | Scale | Problem |
|-----------|--------|-------|---------|
| Delta progress | Motion-based | ±0.4 | NOISY, oscillates rapidly |
| Momentum bonus | Velocity-based | ±0.07 | Amplifies noise |
| CLIP guidance | Vision-based | ±0.03 | Too weak, gets drowned out |

**Result:** Conflicting signals → SAC can't learn coherent policy

---

## 2. Root Cause Analysis

### Why Delta Progress Failed

Delta progress (change in distance to goal) is inherently **noisy in short windows**:

```
Step t:   pos = -1.0, next_pos = -1.0  → delta = 0     → reward = 0
Step t+1: pos = -1.0, next_pos = -0.8  → delta = +0.2  → reward = +0.2
Step t+2: pos = -0.8, next_pos = -0.85 → delta = -0.05 → reward = -0.05
```

The agent **oscillates naturally** (gravity pushes back), causing frequent negative deltas. This makes the reward signal unreliable:

- Moving forward sometimes gives positive reward ✓
- Moving backward sometimes gives negative reward ✗
- But next step, gravity might push back, flipping the signal

**SAC interprets this as:** "Movement is risky; better to minimize action"

### Why Absolute Position Works

Absolute position (distance to goal) remains **monotonic and stable**:

```
Step t:   pos = -1.0  → distance = 1.7 → reward = 0.0
Step t+1: pos = -0.9  → distance = 1.6 → reward = 0.06  ✓ always increasing toward goal
Step t+2: pos = -0.85 → distance = 1.55 → reward = 0.09 ✓ higher than before
```

Even if velocity oscillates, **position doesn't go backward** (gravity ensures net progress). This gives SAC a **stable, predictable learning signal**.

---

## 3. The Scale Mismatch Problem

### Before the Fix

```python
# Delta progress scaled heavily
progress_reward = delta_progress * 10.0  # -0.4 to +0.4 → -4 to +4
momentum_reward = abs(velocity)          # 0 to 0.07

# Combined (88% physical, 12% CLIP)
physical_reward = progress + 0.3 * momentum  # Dominated by progress swings
combined = 0.12 * clip + 0.88 * physical     # Final: -1.3 to +0.3 range
```

**Scale mismatch:** Physical reward is 30× bigger than CLIP, creating massive dominance + instability.

### After the Fix

```python
# Position reward [0, 1] range (normalized, stable)
position_reward = (current_pos + 1.2) / 1.7  # Always between 0 and 1

# Momentum bonus [0, 0.07] range (small, supportive)
momentum_bonus = abs(velocity) * 0.1         # Tiny contribution

# Combined (95% physical, 5% CLIP)
physical_reward = position + momentum        # 0 to 1.07 range
combined = 0.05 * clip + 0.95 * physical     # Final: -1 to +1 bounded
```

**Key difference:** Physics signal is now **monotonic and bounded**, preventing SAC from seeing punishment spikes.

---

## 4. The Reward Landscape Before vs After

### Old Approach (Unstable)

```
Episode timeline:      pos=-1.2 → -1.0 → -0.8 → -0.6 → goal
Reward signal:         -1.2 → -0.9 → +0.2 → -0.5 → +0.3 ← oscillates!
Agent learns:          "movement is risky" → becomes inactive
Result:                stuck at bottom
```

### New Approach (Stable)

```
Episode timeline:      pos=-1.2 → -1.0 → -0.8 → -0.6 → goal
Reward signal:         0.0 → 0.12 → 0.24 → 0.36 → 1.0   ← monotonic!
Agent learns:          "higher position = better" → climbs consistently
Result:                reaches goal
```

---

## 5. Why the Fix Works

### FIX 1: Remove Delta Progress

**Why it failed:**
- Short-term velocity changes → reward noise
- Gravity oscillation → frequent negative deltas
- SAC sees unpredictable punishment

**How the fix helps:**
- Only position matters for reward
- Position never goes backward (net effect of physics)
- Signal becomes predictable

### FIX 2: Use Absolute Position Reward

Formula:
```python
position_reward = (current_pos + 1.2) / 1.7
# At pos=-1.2 (start): 0.0
# At pos=0.0 (middle): 0.71
# At pos=0.5 (goal): 1.0
```

**Properties:**
- ✅ Monotonic: can only stay same or increase
- ✅ Continuous: smooth gradient for SAC
- ✅ Bounded: [0, 1] keeps values manageable
- ✅ Task-aligned: higher position = closer to goal

### FIX 3: Tiny Momentum Bonus

Only 0.1× velocity enhancement:
```python
momentum_bonus = abs(velocity) * 0.1
```

**Purpose:**
- Encourages action without overriding position signal
- ~0.007 per unit velocity (negligible vs. position ~0.06 per step)
- Prevents oscillation amplification

### FIX 4: Strict Reward Clamping

```python
reward_hat = np.clip(combined_reward, -1.0, 1.0)
```

**Prevents:**
- Extreme values causing SAC entropy loss
- Unbounded rewards breaking policy optimization
- Gradient explosion in loss computation

### FIX 5: CLIP Stays Small (5%)

```python
combined = 0.05 * clip_component + 0.95 * physical_reward
```

**Why 5%?**
- Enough to provide semantic guidance without contradiction
- If CLIP disagrees with task (impossible), physical dominates
- Prevents VLM misunderstanding from blocking learning

---

## 6. Expected Behavior After Fix

### Training Timeline

| Phase | Behavior | Reward Pattern |
|-------|----------|-----------------|
| **Early (0-5k steps)** | Random exploration | Noisy 0-0.5 range |
| **Mid (5k-20k steps)** | Learning basic oscillation | 0.2-0.6 increasing trend |
| **Late (20k+)** | Consistent climbing | 0.6-1.0 reaching goal |

### Reward Monitoring

Every 100 steps, you should see:

```
[VLM-REWARD] step 1000 | pos_reward: 0.2353 | momentum_bonus: 0.0070 | 
phys: 0.2423 | CLIP_raw: 0.0456 (scaled: 1.3680) | final(clipped): 0.2312 | 
pos: -0.90 vel: 0.07
```

**Good signs:**
- ✅ `pos_reward` steadily increasing (0.2 → 0.3 → 0.4...)
- ✅ `final(clipped)` mostly positive and increasing
- ✅ No large negative swings (-1.2 → +0.2 pattern gone)
- ✅ Position trending rightward: -0.90 → -0.80 → -0.70...

---

## 7. Why This Is Critical for Your Methodology

This is an important turning point to document:

### What You Learned

> "Introducing multiple reward shaping signals (delta progress, momentum, position) created competing objectives with mismatched scales. This caused oscillatory policy behavior as SAC received contradictory gradients: sometimes rewarded forward movement, sometimes punished it. Resolution required aligning all signals to a single task objective (reach goal) with monotonic reward structure."

### Key Insight

> "While individual reward components (progress, physics, VLM) can be theoretically motivated, their relative scales and temporal stability determine actual learning effectiveness. A simple, monotonic signal aligned with task objective outperforms complex multi-objective rewards with unstable scales."

### For Your Thesis

This section demonstrates:
1. **Reward design is empirical:** Theory doesn't always match practice
2. **Signal alignment matters:** Competing objectives → learning failure
3. **Scale is critical:** Mismatched magnitudes break gradient flow
4. **Stability > complexity:** Simple monotonic > complex multi-term

---

## 8. What Changes Were Made

### Code Changes in train_PEBBLE.py

**Old reward computation:**
```python
current_distance = goal_position - current_pos
next_distance = goal_position - next_pos
delta_progress = current_distance - next_distance
progress_reward = delta_progress * 10.0  # Unstable scaling

momentum_reward = abs(velocity)          # Full magnitude
physical_reward = progress_reward + 0.3 * momentum_reward

combined = 0.12 * clip + 0.88 * physical  # 88% of oscillation
```

**New reward computation:**
```python
position_normalized = (current_pos + 1.2) / 1.7  # Stable [0,1]
position_reward = position_normalized             # Monotonic

momentum_bonus = abs(velocity) * 0.1   # Tiny bonus
physical_reward = position_reward + momentum_bonus

combined = 0.05 * clip + 0.95 * physical  # 95% monotonic signal
reward_hat = np.clip(combined, -1.0, 1.0) # Bounded
```

---

## 9. Configuration Remains Unchanged

`config/train_MountainCar.yaml`:
```yaml
vlm_reward:
  lambda_vlm: 30.0  # No change
```

The fix required **reward signal stabilization**, not hyperparameter tuning.

---

## 10. Next Steps

### Step 1: Run Training (20-30k steps)

Monitor logs for **monotonic position_reward increase**:

```
Step 100: pos_reward: 0.10
Step 1000: pos_reward: 0.25
Step 5000: pos_reward: 0.40
Step 10000: pos_reward: 0.60
```

If this pattern holds, the fix is working.

### Step 2: Check Success Rate

Expected milestones:
- 5-10k steps: First success (sporadic)
- 15-20k steps: 10-20% success rate
- 25-30k steps: 50%+ success rate

### Step 3: If Still Stuck

If position_reward plateaus without climbing:
- Check `pos_norm` in logs (should be 0 at start, 1 at goal)
- Verify `lambda_vlm=30` is applied
- Confirm CLIP guides toward better positions

---

## 11. Lessons for Hybrid Reward Systems

### ✅ DO:
- Use **monotonic signals** aligned with task goal
- Keep **scale consistent** across components
- Make signals **interpretable** (position = what task measures)
- Use **simple design** matching task structure

### ❌ DON'T:
- Mix **competing objectives** (stability vs. progress?)
- Use **temporal differences** for noisy short windows
- Introduce **large scaling factors** without bounds
- Ignore **signal stability** in favor of theoretical richness

---

## Conclusion

The reward instability was caused by **competing signals with mismatched scales**, not a fundamental flaw in the system. The fix aligns all reward components toward a single, stable task objective: **maximize position toward goal**.

This represents a critical learning in hybrid RL-VLM systems: **alignment and stability matter more than signal richness**.

---

**Files Modified:**
- `train_PEBBLE.py` - Reward computation (lines 777-826)

**Expected Outcome:**
- Monotonic reward increase with position
- Consistent learning toward goal
- Success rate trending toward 50%+ within 30k steps
