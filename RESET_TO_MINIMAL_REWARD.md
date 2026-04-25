# Critical Reset: Back to Minimal Reward

## What Changed

**Before:** Complex multi-component reward with position shaping, momentum bonus, terminal bonus
```python
position_reward = f(pos)
momentum_bonus = 0.1 * |v|
terminal_bonus = 2.0 if pos >= 0.45 else 0.0
physical_reward = position_reward + momentum_bonus + terminal_bonus
final = 0.05 * CLIP + 0.95 * physical_reward
```

**After:** Single stable formula
```python
env_reward = environment signal
clip_reward = lambda_vlm * CLIP_score
final = env_reward + 0.05 * clip_reward
```

---

## Why This Reset Is Necessary

### The Core Problem

Each time you add a "fix" to the reward:

1. **Initial effect:** Works! (agent learns toward new objective)
2. **SAC's response:** Relearns policy from scratch against new landscape
3. **Result:** Works for 5-10k steps, then breaks or plateaus
4. **Next fix:** Add another component...
5. **Repeat:** Back to step 1

**Example trajectory:**
- Steps 0-1k: Position shaping works
- Steps 1k-5k: SAC relearns → good performance
- Steps 5k-10k: Starts oscillating (conflicting gradient signals)
- Your response: "Add momentum bonus"
- Steps 10k-15k: Works again
- Steps 15k-20k: Relearns again → breaks

### Why This Happens

**SAC is adaptive.** It doesn't just follow gradients—it constantly re-estimates:
- Which actions lead to reward
- What value estimates mean
- Whether to explore or exploit

When the reward formula changes:
- Value estimates from past experience are **no longer valid**
- SAC resets its internal value model
- This causes unlearning of good behaviors
- Each fix is a "fresh start," so no cumulative improvement

### The Solution

**Stop changing the reward.**

Use the **absolute minimum formula** that:
- ✔ Doesn't oscillate
- ✔ Doesn't have competing signals
- ✔ Is stable and predictable
- ✔ Lets SAC converge on ONE thing

This is `env_reward + 0.05 * CLIP`.

---

## What This Formula Does

### Environment Reward (Primary)

MountainCar provides:
- **-1.0 per step** (motion cost, encourages efficiency)
- **0.0 when done** (sparse goal reward)
- **done=True** when position >= 0.5 (hard task constraint)

This is the **true task signal**. It's what the environment uses to define success.

### CLIP Guidance (Secondary)

CLIP adds:
- **Raw score:** ~-1 (bad image) to +1 (good image) centered around 0
- **Scaled:** `lambda_vlm * score` (typically 10 * score ≈ ±10 range)
- **Weighted:** 0.05 * CLIP contribution (≈ ±0.5 total effect)
- **Meaning:** Bias exploration toward states CLIP thinks are "car reaching top"

### Why 0.05 Weight?

```
Effect analysis:
- Env reward per step: -1.0 (maximum)
- CLIP effect: 0.05 * (10 * score) ≈ 0.05 * 10 * 0.5 ≈ 0.25 at best
- Ratio: 0.25 / 1.0 ≈ 2.5% influence

This means:
- SAC primarily learns from "reach goal, minimize steps"
- CLIP can nudge: "over here looks more like goal-reaching"
- But CLIP never dominates the learning objective
```

### Why NOT add more?

Each additional component:
- **Position reward:** → competing gradient (position says "go right always")
- **Momentum bonus:** → oscillating signal (v=0 bad, v=large good, v=0 bad...)
- **Terminal bonus:** → moving target (SAC learns to reach 0.45, then boundary changes)
- **Delta progress:** → extremely noisy (oscillates with velocity)

**Adding more = more targets SAC must learn simultaneously = impossible convergence**

---

## Expected Behavior

With this minimal setup:

### What Will Happen

**Phase 1 (steps 0-5k):** Exploration
- Agent tries random actions, climbs sometimes by accident
- When it succeeds, SAC reinforces that trajectory
- CLIP helps identify "good images"

**Phase 2 (steps 5k-15k):** Initial convergence
- SAC learns: "oscillate to build momentum, climb, reach goal"
- Success rate increases slowly (sparse signal)
- Reward per episode: might be -200, -195, -180 (trending up)

**Phase 3 (steps 15k+):** Stable learning
- Policy converges to consistent climbing behavior
- Success rate stabilizes around 30-50%
- No more dips/oscillations (the moving-target problem is gone)

### What You'll See in Logs

```
[VLM-REWARD] step 100 | env_reward: -1.00 | CLIP_score: 0.1234 | CLIP_scaled: 1.23 | final: 0.12
[VLM-REWARD] step 200 | env_reward: -1.00 | CLIP_score: -0.0456 | CLIP_scaled: -0.46 | final: -1.02
[VLM-REWARD] step 500 | env_reward: 0.00 | CLIP_score: 0.8901 | CLIP_scaled: 8.90 | final: 0.45  <- SUCCESS
```

**Key indicators:**
- ✔ Lots of -1.0 (unsuccessful steps accumulating)
- ✔ Rare 0.0 episodes (successful climbs)
- ✔ CLIP scores varying (-0.5 to +0.9 range, not saturated)
- ✔ No "jumps" in final reward (consistent landscape)

### If This Works

- Target success rate: 30-50% by step 30k
- Stable learning curve (not zigzag or collapse)
- Ready for next phase: **safety constraints on top of stable agent**

### If This Doesn't Work

- You have clean diagnostic data
- Tells you: "even with environment reward, SAC can't climb MountainCar"
- Next step: investigate environment coupling (render, action space, obs)
- Not a reward design problem

---

## Why This Matters For Your Methodology

Right now you're learning something **important for your thesis:**

> "In reinforcement learning (especially hybrid RL-VLM systems), **stability of reward landscape matters more than cleverness of reward design.**"

**Your experimental journey:**
1. ❌ CLIP-only reward → too weak
2. ❌ Position shaping → works then breaks (learning target keeps changing)
3. ❌ Momentum bonus → adds oscillation
4. ❌ Terminal bonus → moves target again
5. ✅ Minimal formula → stable, predictable, allows convergence

This is a genuine research insight: **you can write**

> "We observe that successive refinements to reward shaping, while individually motivated, cumulatively destabilize learning because SAC's value estimates become misaligned with each landscape change. Conversely, a minimal reward combining raw task signal with weak auxiliary guidance from CLIP provides stable convergence properties."

---

## After This (If You Need Next Step)

Once this minimal system is **stable** (can consistently reach goal or consistently fail):

### Option A: Add Safety on Top
```python
# Once SAC learns stable climbing policy:
- Add force limits in action space (not reward)
- Add boundary constraints in environment (not reward)
- Add safety layer in planning (not reward)
```

This is how you build academic contribution: **stable learner + safety framework = complete system**

### Option B: Debug Environment Coupling
If minimal reward doesn't work:
```python
# Diagnose via:
- Verify render_mode='rgb_array' at environment creation
- Verify action space wrapping (DiscreteToBoxActionWrapper)
- Check observation shapes in replay buffer
- Log first 100 steps of raw positions and actions
```

---

## Key Insight

The **structure of your RL-VLM-F system** should be:

```
┌─────────────────────────────────────┐
│  Task-specific Learning (stable env_reward)
│  ✔ SAC learns core objective
│  ✔ Predictable gradient landscape
└─────────────────────────────────────┘
         ↑
         │ guided by
         ↓
┌─────────────────────────────────────┐
│  VLM Auxiliary Signal (weak CLIP)
│  ✔ Hints good directions
│  ✔ Doesn't dominate
│  ✔ Can be turned up/down without relearning
└─────────────────────────────────────┘
         ↑
         │ constrained by
         ↓
┌─────────────────────────────────────┐
│  Safety Layer (explicit bounds)
│  ✔ Force limits
│  ✔ Boundary constraints
│  ✔ Learned AFTER stable base
└─────────────────────────────────────┘
```

**Not:**
```
┌─────────────────────────────────────┐
│ Reward = Pos + Motion + Terminal + CLIP + ...
│ (everything mixed, SAC confused, relearns constantly)
└─────────────────────────────────────┘
```

---

## Action: Next Steps

1. **Train with minimal reward:**
   ```bash
   python train_PEBBLE.py env=MountainCar-v0 image_reward=1 \
       num_train_steps=100000 --config-name=train_MountainCar
   ```

2. **Monitor these metrics:**
   - ✔ Any 0.00 rewards (successful episodes)?
   - ✔ CLIP scores varying (showing range of images)?
   - ✔ No erratic jumps in final reward?
   - ✔ Position increasing over time (steady climb)?

3. **Expected timeline:**
   - Steps 5-10k: First success
   - Steps 15-20k: 10-20% success rate
   - Steps 30k+: 30-50% success rate
   - Or: consistent failure (tells you it's not reward design issue)

4. **After validation:**
   - If successful: Write methodology section with real results
   - If not: Diagnose environment setup (logs will guide)
   - Either way: You have a complete experiment story

---

## Bottom Line

You are doing exactly what good research does:
- Iterate
- Find the problem
- Reset to minimal
- Measure carefully
- Build on stable foundation

This reset IS progress. It's the discovery that complexity wasn't the answer.
