# Training a world model from scratch: a course outline

The point of this project is a detailed, honest tutorial on training a world model --
a video model of a game that you can play -- told as a series of short videos, one
detail each. Not just what made it work: **what makes it break**, with the
measurement that shows it. This file is the plan for that series. It grows: new ideas
go in the inbox at the bottom, then get sorted into a module.

How to read an episode:

- **Q** -- the question the episode answers.
- **Have** -- what we already measured, with its `FINDINGS.md` entry (`F12` = entry 12)
  or a `CLAUDE.md` section. These are the raw material.
- **Break it** -- the ablation that shows the failure on screen: turn the thing off
  and the model visibly breaks. Each is tagged:
  - `[measured]` we have the before/after numbers and pictures,
  - `[partial]` we saw it once, or without a clean control,
  - `[open]` not run yet; a cost estimate where we have one.

The running examples are four games, each simpler than the last to model: **dino**
(binary 48 x 128, 3 actions), the **explorer** (16 colours, top-down, 5 actions), the
**run-and-gun** (16 colours, side-scroller, 4 buttons), and a **mix** of games through
one controller.

---

## Module 0 -- The setup: a game is the data pipeline

**E0.1 Why games.** Cheap, infinite, exactly controllable, and they come with a ground
truth: the engine. Every claim about the model can be checked against the real game
with the same start and the same keys.
- Have: F1, F16, F21. Rules for engines: headless, deterministic from a seed,
  everything that matters drawn in the frame, frozen frame after game over.

**E0.2 Data generated on the fly.** Bots play inside DataLoader workers; nothing is
stored. Throughput per core decides how many workers a GPU needs.
- Have: F1 (dino 1,400 clips/s/core), CLAUDE.md (explorer ~134, run-and-gun ~73-78,
  mix ~93). A100 at width 256 eats ~360 clips/s causal.
- Break it: one shared seed for every worker -> duplicate batches `[measured, test]`.

**E0.3 Designing a game for a model.** What a game must expose: every state visible
(lives, tally, GAME OVER drawn), no hidden timers that change what a key does, a map
that is a pure function of position so coming back is checkable.
- Have: F16 (the explorer's minimap is memory the model can read), F21, F37 (the
  run-and-gun's hidden cooldown made 4 in 5 fire presses do nothing).

---

## Module 1 -- Compute: sizing a model to a chip

**E1.1 Counting the cost of a model.** Parameters, tokens per clip, FLOPs per clip;
why at 1,536 tokens most compute is attention between tokens, so width 256 costs ~2.7x
width 128 per layer, not 4x.
- Have: CLAUDE.md "DiT", `DiTConfig.flops_per_clip`; F36 table (2.0M / 14.7M / 58.2M /
  130.3M parameters at 0.034 / 0.176 / 0.527 / 1.051 TFLOP a clip).

**E1.2 Memory: a formula that predicts every peak.** Activations ~= `29 x batch x
tokens x width x 2 bytes x depth`, within 3% of every measured peak (40% more for
factorized attention). Size a run before renting a GPU.
- Have: CLAUDE.md "What actually limits the step"; F36 (27 GB at 512 x 12, 42 GB at
  768 x 12, batch 64).

**E1.3 Which chip, measured.** T4 115 clips/s, A100 816 (width 128); A100 is cheaper
*per run* than a T4. H100 2.6-2.9x the A100 on the same 512 x 12 causal model (168 ->
~490 clips/s, 88 -> ~258 TFLOPS), both at ~26-28% of their fp16 peak; the widest
model was the *fastest* run on an H100. Throughput keeps rising for the first few
thousand steps (375 -> 490), so time a run after warm-up, not in its first minute.
Per dollar (Modal list prices, Nov 2026: A100-40GB $2.10/h, H100 $3.95/h): the A100
does ~4,500 steps/$ of GPU time, the H100 ~6,200-7,000 -- **1.4-1.6x more steps per
dollar on the H100**, about the same once ~$0.5/h of CPUs for the data workers is
added to each (A100 ~3,700, H100 ~5,400-6,100). Faster *and* cheaper per step, as the
A100 was against the T4: the bigger chip wins when the model fills it.
- Have: CLAUDE.md "Measured speeds", F36, F38.

**E1.4 Where the time goes: memory-bound, not FLOP-bound.** A kernel trace: ~63% of
CUDA time in elementwise ops and copies. `torch.compile` 1.65x and 22% less memory;
flash attention only on sm80+ (part of why the A100 beats the T4 7.1x); an explicit
causal mask rules flash out (-37% at width 256 on an A100).
- Have: F4, CLAUDE.md, F55 (the 31k plan run profiled from its logs: 90% of billed time
  is steady training at 16% MFU, eval and saves 3%; "GPU busy" read 0% one window in
  six whatever the speed); F56 (a 65-step profile showed it data-bound after all: the
  loader idles the GPU 55-66% of the time -- the logs' "not data-bound" was wrong). Tool: `profile.at=<step>` in any run,
  `data wait` in every log line. Break it: a per-step `.item()` in the loop `[partial]`.

**E1.5 Width raises utilization; batch doesn't.** 128 -> 512 wide took MFU 11% ->
27%; batch 64 -> 256 moved it 35.8 -> 39.3 TFLOPS. Factorized space/time attention cut
FLOPs 1.42x but lost on efficiency from width 256 up.
- Have: CLAUDE.md "What actually limits the step"; F57 (H100, GPU-only: every shape at
  21-36% MFU, so speed follows FLOPs per clip; 768 wide 36%, 1024 wide 34%).

**E1.5b The attention kernel: a mask turns off flash.** Block-causal masks force
SDPA onto cuDNN's kernel, which scores the masked half too; FlexAttention skips it:
+10-16% at 1,536 tokens, +41% at 3,072, the same numbers (loss 1.5908 both ways after
150 steps). Plus how to benchmark honestly: synthetic data, warm windows, and dynamo's
silent fall-back to eager after 8 recompiles.
- Have: F56, F57 `[measured]`.

**E1.6 Batch size: when is bigger free?** On a saturated GPU a bigger batch is
slower per step; it only pays below the *critical batch size* (McCandlish et al.
2018), where it nearly halves the steps needed. Diffusion losses are noisy, so the
critical batch is probably large -- but measure it.
- Break it / measure: gradient noise scale on a checkpoint `[open, free locally]`.

**E1.7 Don't waste the GPU on evaluation.** Validation every 250 steps, samples every
1,000, checkpoints every 1,000 cost a few percent; thinned to ~1% for long runs, with
every checkpoint kept and scored afterwards on a laptop.
- Have: F38. Measure the overhead exactly `[open, free]`.

**E1.8 Running on a cloud GPU without losing work.** Detach or it dies with the
terminal; local code is what runs (commit before launching); keep numbered
checkpoints (a spike is only recoverable if one survives); `stop_at` to pause a run on
a long schedule; `modal app stop -y`; app-create rate limits.
- Have: F25, F36, F41, CLAUDE.md "Modal", "Gotchas". Keep the curves in the checkpoint
  (TensorBoard per lineage, `modal_board.py`): the cloud log keeps ~100 lines `[measured, F41]`.

---

## Module 2 -- The architecture

**E2.1 No VAE: tubelets of raw pixels.** 2 x 8 x 8 tubelets, lossless; a lossy
encoder would blur the one-pixel details the rules depend on. DIAMOND (2024) makes
the same argument against discrete tokenizers.
- Have: F2, F57 (what each tubelet costs: 4x8x8 or 2x8x16 doubles throughput,
  2x16x16 3.5x, 1x8x8 per-frame 0.43x). Break it: a VAE/VQ tokenizer at the same budget
  `[open]`; bigger patches at equal dollars on val loss `[measured]` (F58: 2x8x16 at 768 and 2x16x16
  at 1024 wide lose to 2x8x8 at 512 at every matched GPU-minute -- 0.219 vs 0.092 at
  ~10 min -- and both diverge; 2x8x8 becomes the best jungle model, 90/160). The lesson
  for the episode: faster per clip is not faster to a given loss.

**E2.2 Colour as bit planes.** A palette index is 4 bits, 4 +-1 channels;
thresholding gives back an exact index.
- Have: F17. Break it / alternative: the colour as RGB (`colors=rgb`, F52): near
  colours become near, and uncertainty becomes mud instead of speckle -- bits keep
  trees and shores sharp but speckled, RGB fades to flat grass and blends water into
  sand. Tiny A/B only (1.4M params, 1,500 steps): mixed, scroll 31 vs 26%, view pixels
  70 vs 75%. `[partial]` -- needs the full-size run.

**E2.3 A token wider than the model: predict data, not velocity.** `Linear(512 ->
256)` sees half the noise; predicting velocity means predicting noise it can't see,
so every frame is salt-and-pepper. Predicting the clean tubelet fixes it.
- Have: F18 (next-step pixels right 0.414 -> 0.849; noise pixels 0.456 -> 0.039).
  `[measured]` -- a great "break it" video.

**E2.4 Positions: 3D RoPE and why theta matters.** theta 10,000 barely turns across a
16 x 6 x 16 grid; 100 does. RoPE is relative, which is what lets the cache slide.
- Have: F6; toy comparison RoPE 0.689 vs learned 0.709 `[partial]`.
- Break it: theta 10,000; learned positions past the window `[open]`.

**E2.5 Causal attention: why actions only matter when the future is hidden.** A
bidirectional model reads a jump off the neighbouring frames; mask the future and the
key is the only way to know. Wrong-actions gap 0.7% -> 6.9% (16.4% at high noise).
- Have: F9 `[measured]`. Causality is per tubelet (2 frames), not per frame.

**E2.6 Rolling forward: a clean past in training.** `context_prob`: train half the
clips as a rollout step (clean prefix, left out of the loss). Why not diffusion
forcing here: the shifted schedule almost never shows a clean past (0.05% of draws
above t = 0.9).
- Have: F10. Break it: `context_prob = 0`, then roll out `[open]`.

**E2.7 Real time: an exact KV cache.** Final tubelets sit at t = 1 and never see the
future, so their keys and values never change: cache them, 860 -> 50 ms a block. A
sliding window with RoPE offsets runs forever; through the cache the model's reach is
longer than its window.
- Have: F12, F20.

**E2.8 How actions become vectors.** One learned vector per key *combination* learns
"jump" six separate times (J, JS, LJ, ...); one vector per *button*, summed, learns it
once from every frame it's down. In the sweep "right" sat 1.85 from "nothing", "jump"
0.60.
- Have: F37. Break it: combination vs button embedding, same run otherwise `[open,
  ~$1-2]`.

---

## Module 3 -- The loss: how diffusion trains here

**E3.1 Flow matching in one picture.** `x_t = (1 - t) noise + t data`, predict the
velocity, MSE. t = 0 noise, t = 1 data.
- Have: CLAUDE.md "Flow matching".

**E3.2 Where training spends its steps: the noise schedule.** Logit-normal shifted by
3 (SD3): median t = 0.25, 60% of draws below 0.3, ~0 above 0.9. With data prediction
the velocity loss weights clean-ish levels by 1/(1 - t)^2, so draws above 0.7 are 2.6%
of steps but 22% of the loss's weight.
- Have: F5, and this table (2M draws of the default schedule; loss weight for a
  data-prediction model, error x 1/(1 - t)^2):

  | t | 0-0.3 | 0.3-0.5 | 0.5-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-0.95 | 0.95-1 |
  |---|---|---|---|---|---|---|---|
  | share of draws | 60.0% | 26.4% | 11.0% | 1.9% | 0.6% | 0.05% | ~0 |
  | share of loss weight | 30.3% | 24.9% | 23.0% | 10.3% | 8.4% | 2.7% | 0.4% |

  Open question: the shift was
  sized (SD3's sqrt(size/16k) rule) for generating a whole clip; a rollout step
  generates one 12k-value tubelet after 15 clean ones, which by the same rule wants
  shift ~1 `[open]`.

**E3.3 The loss lies (sometimes).** The training loss depends on the schedule;
compare runs only on a fixed validation loss. A data-prediction model's velocity loss
is ~74% its cleanest level (weighted ~256x): look at it per level. Causal and
bidirectional runs are never comparable on validation loss.
- Have: F5, F18, F9.

**E3.4 Small things under a mean-squared error.** A 3-pixel bullet costs almost
nothing to miss; Oh et al. 2015 said exactly this of Space Invaders' bullets, DreamerV2
of the Pong ball. Measured: flipping only the fire key moved the loss <= 0.3% at every
model size; left/right 27-55%.
- Have: F35, F36. Fixes in the literature (pixel weighting, object masks, inverse
  dynamics, contrastive objectives); the general ones are the course's subject.

**E3.5 Sampling: steps, thresholds and averaging.** 4 Euler steps match 20 on dino
(thresholding hides coarse sampling; one block has nearly one answer). But the 4-step
grid's last jump is from t = 0.5: an unsure small event is an average that rounds to
nothing. 20 and 50 steps didn't bring back an unlearned shot.
- Have: CLAUDE.md "Real time", F36 (0/16 shots at 4, 20, 50 steps). `[measured]`

**E3.6 EMA: the copy you sample from.** A 0.999 EMA from step 0 holds 37% of the
untrained model at step 1,000: samples look like noise while the loss falls. Warm the
decay up. After a loss spike the EMA is the last to recover.
- Have: F3, CLAUDE.md "Gotchas" (the step-8,250 spike). `[measured]`

**E3.7 The learning-rate schedule: warmup, stable, decay.** One cooldown cut
validation 43.6%; a second from a cooled model 0.6%. Validation noise scales with
the rate (29% of the mean at 1e-3, 3% at 1e-4), so "flat" needs a different bar per
phase. Measure the peak, don't reason it (1e-3 beat the width rule's 5e-4).
- Have: F7, F8. Break it: the 768-wide model at 1e-3 spiked twice `[measured, F36]`.

**E3.8 Picking the noise schedule for the game.** The schedule decides which noise
levels get trained, and different games decide different things at different levels.
- *Dino:* 95% background, 32 near-identical frames. The layout survives heavy noise
  and is decided there, so a shift toward noise (3) puts training where the decisions
  are; finer steps near clean barely matter (4 sampling steps = 20).
- *A game of small things (bullets, a 3-pixel hop):* a few pixels are invisible under
  heavy noise; they are decided near the clean end, where shift 3 trains ~0% of the
  time and the 4-step sampler never stops (its last step jumps from t = 0.5).
- *Rollout vs whole clip:* SD3's rule sizes the shift by how much is generated
  (sqrt(values / 16k)): ~3.5 for a whole 32-frame clip, ~0.9 for one 2-frame tubelet
  after 15 clean ones. A playable model generates the latter.
- *The prediction target re-weights it:* a data-prediction model's velocity loss
  multiplies clean-end errors by 1/(1 - t)^2, so the effective weight per level is the
  schedule times that.
- How to choose instead of guess: (1) per-level validation loss shows where a model is
  still wrong; (2) a "where is it decided" probe -- noise real clips to level t,
  denoise in one step, and see from which t a bullet or a jump survives -- tells which
  levels carry a game's small events `[open, free]`; (3) sweep the shift per game.
- Have: F5, F18, the table in E3.2. Break it: shift 3 vs 1 vs 5 on dino and the
  run-and-gun, scored on the benchmarks and per level `[open, ~$1 a run]`.

**E3.9 Reading a learning-rate curve.** One curve can't say it could have gone faster:
it has no counterfactual. What it can show is the symptoms. Too high: spikes, a noisy
train loss, gradient norm at the clip, validation wandering (29% of its mean at 1e-3).
Too low: smooth, slow, gradient norm small and steady, and a cooldown that gains little.
About right: a little noise and the odd bump, and a big drop when the rate cools
(dino: -43%). The test is comparative: a short sweep from the same start, rates ~3x
apart, compared at the same step *after* each has cooled -- a hotter run sits higher
while hot even when it is learning faster. Also: wider models want less (768 spiked at
1e-3), bigger batches tolerate more, fine-tuning trades speed for forgetting.
- Have: F7, F8, F36, F40: a three-rate sweep from one checkpoint where the mid-run order
  (3e-4 well ahead at step 1,500) reversed after cooldown (1e-3 ahead, 0.326 vs 0.335),
  and 3e-3 went NaN -- `[measured]`, with a lineage chart.

---

## Module 4 -- Actions: what a key means to a model

**E4.1 The bot confound: the model learns the player, not the game.** Trained on a bot
that jumps when a rock comes, the model jumps when a rock comes -- whatever you
press; more training made it *worse*. Random keys (played on the real game, so frames
still match keys) separate keys from state: NOOP into a rock crashed 0/12 -> 10/12.
- Have: F11, CLAUDE.md "random_keys" `[measured]`. Still visible in the run-and-gun:
  with nothing pressed the hero runs in half the scenarios (the bot runs right 70%).

**E4.2 Keys that do nothing.** If a key's effect depends on something the frame
doesn't show, the label is noise. Run-and-gun B fired on 20% of the frames it was
down (65% inside a hidden cooldown); held jump hopped again on landing. Fix: buttons
act on the press, no hidden timers -> a fire press fires 80%. Then the same fix in
every other game, two days later, because it had only gone into one game's code: in
the mix a held B fired on 12-34% of frames, a tapped press now 66-92% (F54).
- Have: F36, F37, F54 `[measured]`.

**E4.3 Held vs tapped: what random keys should look like.** Holding buttons makes most
recorded presses no-ops; tapping jump too often keeps the hero airborne 59% of the
time. Tap rates matched to how long an action lasts.
- Have: F37, F54 (the controller's random keys, every game).

**E4.4 Action chunking: one action per tubelet.** The model sums a tubelet's two
actions, so "fire, nothing" and "nothing, fire" are the same input though the shot
lands a frame apart -- the best guess is half a shot in each frame. Keys now change
once per tubelet; the effect has one time it can happen. A bot asked once a tubelet
can trip on it: the explorer bot held its key into a step's second frame and walked
straight past its plan, every step (F54).
- Have: F37, F54. Break it: per-frame keys vs per-tubelet keys, same run `[open]`.

**E4.5 Combinations vs buttons.** (see E2.8) Additive button vectors generalise to
combinations never seen.

**E4.6 The press is a moment; the consequence is the game's.** A jump press shows up
in one frame; the arc that follows is physics the model must carry on regardless of
what is held next. What the model learned: stage 2 jumped on cue 11/16 after every
earlier model scored 0/16.
- Have: F37 `[measured]`.

**E4.7 Latency: how fast a key shows up when you play.** Running ahead of real time
made every key land later the longer you played; measure tap-to-response, not frame
rate. Tap 98-121 ms median vs the real game's 33-67.
- Have: F13 `[measured]`.

**E4.8 Guidance on actions.** Dropping 10% of action sequences in training enables
classifier-free guidance at sampling -- it can only amplify a difference the model
already makes.
- `[open, free locally]`.

---

## Module 5 -- Training data: what the clips must show

**E5.1 Measure coverage before training.** % of clips with each event, per game. A
mediocre bot leaves holes where good players go: the tally's second row never
appeared until clips started with a random HUD (0% -> 28%).
- Have: F24, F31 (`games.coverage`) `[measured]`; F63, the dungeon's coverage beside its
  benchmark: its zeros split into common-but-tiny (shots 67% of clips, kills 22.5%) and
  rare (gems 1.3%, deaths 2.4%, GAME OVER 0.2%, a strafe held 8+ frames 0.6%) `[measured]`.
- Have: F64, does the data follow the key? Every B press classified: no shot without a
  press, but 21% of presses fire into the wall the hero faces and vanish unseen (27% of
  random keys', who bump walls) `[measured]`.

**E5.2 Rare events: game over, crashes, deaths.** Bots that rarely die give a model
that never dies: 15 real crash situations, 0 drawn. Random-key clips crash 36.7%;
half random keys bought crashes without costing bot-play quality (val went down).
- Have: F11, CLAUDE.md "random_keys" table `[measured]`.

**E5.3 Where in the game clips come from.** Noisy bots restart a lot and pile clips
into the slow opening (late game 15% at noise 0.3 vs 35% at 0.02). Re-measure the
start-tick spread after any change.
- Have: CLAUDE.md "max_noise" `[measured]`.

**E5.4 Variety vs learnability.** Random themes (looks and physics per world) raised
the run-and-gun's validation loss ~4x and hid each world's gravity and jump speed --
the model couldn't draw a hero in flight (0-4% of frames, 60% of training frames are
airborne). Classic and then a single biome remove that.
- Have: F26, F28, F36, F37, F38. Break it: random looks vs one look, same run `[partial]`.

**E5.5 Curriculum: simplify until it works, then add back.** One biome, clean keys, a
key-free video model first, then actions. Which of the five changes made jump work
isn't separated yet.
- Have: F37, F38. Ablate each change alone `[open, ~$1 each at 4k steps]`.

**E5.6 Throughput as a data constraint.** Themed rendering cut the run-and-gun to
~73 clips/s/core; the GPU waited for data with 9 workers on random looks.
- Have: F35, CLAUDE.md.

**E5.7 Keeping the rare clips.** Rejection by the rarest event a clip shows, with
whose keys (bot or random) drawn first so the confound fix of E5.2 survives: dungeon
kills 22.5 -> 40%, deaths 2.4 -> 8.5%, gems 1.3 -> 6%, a held strafe 0.6 -> 13% (by
holding A in random keys: filtering alone reached ~2%), at 3.7 clips made per kept.
Project the shares offline from logged clips before building it.
- Have: F64 `[measured: data]`; the run that trains on it `[open]`.
- Break it: keep a setting's own product too ("strafe held" with `hold_a` on) and watch
  the other rare events starve (come back 13 -> 7%); or filter without fixing the key
  source first and watch the bot's share climb.

---

## Module 6 -- How big does the model need to be?

**E6.1 A first scaling curve.** Four sizes, same data and steps: validation at 3.5k
steps 1.82 / 1.01 / 0.73 / 0.56 for 2M / 15M / 58M / 130M parameters, about
loss ~ N^-0.28 at a fixed step. The 512 model at 4k matched the 256 model at 20k.
- Have: F36 `[measured, early]`.

**E6.2 What size buys and doesn't.** Size bought loss and running, fast -- and nothing
for few-pixel keys (jump and fire gaps <= 0.3% at every size). Capacity is not the
fix for a loss that doesn't weigh the thing.
- Have: F36 `[measured]`.

**E6.3 Width vs depth at equal parameters.** `[open]` -- e.g. 384 x 24 vs 768 x 6 vs
512 x 12; and tokens (patch size) as a third axis (DiT: smaller patches help at fixed
parameters).

**E6.4 Learning rate vs size.** One rate for all is a confound: the 768 spiked at 1e-3.
Even 512 x 12 is on a knife edge there: the jungle run spiked twice and recovered, the
dungeon run (same network) went NaN at step 5,550, and rewound to step 2,000 at 5e-4 it
never spiked again `[measured, F58, F60]`. A lower peak also shrinks what the cooldown
buys (22% under the flat-rate fit against 38%, F60). A proper curve sweeps the rate per
size `[open]`.

**E6.5 Compute-optimal: params vs steps vs data.** One budget measured (F63): at the
jungle model's 5.7e17 FLOPs, 256 x 12 (50,770 steps) against 512 x 12 (17,000). Loss says
512 by 3x (0.075 vs 0.020); the benchmark says 256 by 14 (104 vs 90, three seeds), almost
all walls. Episode: "the loss picked the wrong model". `[measured, one budget]`; the
curve needs a second budget, and 512 at 5e-4 to untangle size from the rate.

---

## Module 7 -- Evaluation: is the model right?

**E7.1 Why loss isn't enough.** Same loss, very different games: score against the
engine instead.
- Have: F19 (explorer: scroll, facing, view, minimap agreement).

**E7.2 A mechanics benchmark: did the event happen as planned?** 8 real frames, a key
plan and a control from the same start; the engine must show the event with the plan
and not the control; readers read engine and model frames with the same code; pass =
plan and control both right. Sanity: engine 100%, key-blind model fails every key
mechanic.
- Have: F32, F33 `[built]`; the dungeon's (F61), where a key-blind model scores 0/208.

**E7.3 How noisy is one score?** Sampling noise alone moves a 192-scenario score by up
to 15. Read curves, not points.
- Have: F34 `[measured]`.

**E7.4 Counterfactual loss tests.** Same clips, same noise, one key part flipped: a
model that doesn't use a key scores the same either way. The cleanest single number
for "does it use jump".
- Have: F35, F36, F37 (jump +0.3% -> +24%).

**E7.5b Monitor what you ship.** The training GIFs come from `flow.sample`: all 32
frames generated together from pure noise, no real frames, 50 Euler steps -- a whole
world invented from nothing, every tubelet at the same noise level, each seeing only
noisy versions of the ones before it. The playable model never does that: it starts
from 8 real frames and makes one tubelet at a time after a clean, committed past
(`Stream`). So the GIFs look like a shuffling world while play is steady -- the
monitor was showing a task the product never runs. Better: roll the monitor out the
way it ships, from a real prompt, beside the real continuation -- built (F39): the
world task's GIF and `val_rollout`.

**E7.5 Long rollouts and drift.** A minute of dino play stays clean; the score's
hundreds digit drifts at the carry (2/7). The explorer's world drifts from the
engine's after a few seconds while frames stay clean.
- Have: F14, F19.

---

## Module 8 -- What did it learn? Interpretability and generalisation

**E8.1 Attention maps.** Layer 1 reads furthest back and half the minimap; heads copy
the sprite and track scrolling; the model does *not* look back at ground it saw
earlier -- returning ground is redrawn from the minimap and recent frames.
- Have: F20.

**E8.2 Embedding geometry.** Distances between action vectors as a probe of what a key
means to the model (jump 0.25 -> 0.89 with size; 3.5 after stage 2).
- Have: F36, F37.

**E8.3 A game it never saw.** The explorer model given run-and-gun frames redraws them
as its own top-down world within one block. A one-game model has no notion of another.
- Have: F22.

**E8.4 Generalisable or memorised?** Unseen levels are the default here (every clip a
new seed); next: unseen combinations (buttons), unseen looks, unseen physics `[open]`.

---

## Module 9 -- Many games, one model

**E9.1 One controller for every game.** A d-pad and two buttons, the same tokens
everywhere; the game decides what a key does. Random keys press all 20 in every game so
"this button does nothing here" is learned.
- Have: F23.

**E9.2 A two-game model.** Learned the explorer, learned to run in the run-and-gun and
nothing else; trained before themes existed, so random looks are out of distribution
(val 0.40 classic vs 9.63 random).
- Have: F25, F34.

**E9.3 Does a model need to be told which game it is?** "Caption tokens" -- or is the
first frame enough? `[open]`

**E9.4 Data mixing: proportions, and does one game help another?** `[open]`

---

## Module 10 -- Shipping a playable model

**E10.1 Real time on a laptop.** Single-threaded loop, one model pass at a time
between frame deadlines; a worker thread was slower (the GIL).
- Have: F13.

**E10.2 In the browser.** ONNX Runtime Web on WebGPU, static shapes for the cache,
outputs kept on the GPU; check the runtime against the CPU (1.22.0 drew pure noise).
A 4x bigger model (the 512-wide jungle run-and-gun, 116 MB in float16) hits GitHub's
100 MB file limit: weights split into external-data files; 190 ms a block, ~10 fps.
- Have: F15, F42.

**E10.3 Precision.** Float16 bit-exact for dino; not for the explorer (dividing by
1 - t amplifies rounding).
- Have: CLAUDE.md, F18.

---

## The "break it" backlog

Ablations that would make one clear video each. Run them on the smallest setting
that shows the effect (4k steps, 512 x 12 or smaller, ~$1 each on an A100).

| # | turn this off | expected break | status |
|---|---|---|---|
| B1 | random keys (bot only) | never crashes; jumps on the bot's schedule | measured (F11) |
| B2 | causal mask (bidirectional) | ignores actions | measured (F9) |
| B3 | data prediction (velocity) on wide tokens | salt-and-pepper frames | measured (F18) |
| B4 | EMA warmup | noise samples for 1,000s of steps | measured (F3) |
| B5 | clean-prefix training (`context_prob`) | can't roll forward | open |
| B6 | random HUD | invents the tally past 22 kills | partial (F24) |
| B7 | press-to-act (hidden cooldown back) | fire unlearnable | partial (F36, F37, F54) |
| B8 | per-tubelet keys | shots blurred across two frames | open |
| B9 | button vectors (per-combination) | jump learned six times, slower | open |
| B10 | one look (random looks) | hero in flight dissolves | partial (F36) |
| B11 | key-free warm start (actions from scratch) | ? | open |
| B12 | too small (128 x 6) | ? which mechanics go first | partial (F36) |
| B13 | deep and narrow vs wide and shallow | ? | open |
| B14 | 4 vs 50 sampling steps | small uncertain events vanish | partial (F36) |
| B15 | noise shift 3 vs 1 for rollout | fine detail late | open |
| B16 | lr too high for the width | spikes, EMA wrecked, NaN | measured (F36, F60, CLAUDE.md) |
| B17 | no cooldown | 2x higher final loss | measured (F7) |
| B18 | the same shift for every game (3 vs 1 vs 5, dino vs run-and-gun) | small things lost at high shift; layout lost at low | open |

---

## A first cut of the video series

1. A world model in one picture: a game, its frames, a model that dreams the next one.
2. The game is the data pipeline (E0.1-0.3).
3. Tubelets, not a VAE (E2.1-2.2).
4. Flow matching from scratch (E3.1-3.2).
5. When the loss lies (E3.3, E3.6).
6. Watching the loss: warmup, stable, decay, and the spike (E3.7).
7. Why the model ignores your keys: causal attention (E2.5).
8. The model learned the bot (E4.1, E5.2).
9. Rolling forward and the KV cache (E2.6-2.7, E10.1).
10. Wide tokens and salt-and-pepper (E2.3).
11. Sizing a run: memory, FLOPs, chips, cost (Module 1).
12. Scoring against the engine: benchmarks (Module 7).
13. Small things don't count: bullets under MSE (E3.4-3.5).
13b. Picking the noise schedule for your game: dino vs bullets (E3.8).
14. Keys that do nothing (E4.2-4.4).
15. Simplify until it works (E5.4-5.5, the jungle).
16. How big? A scaling curve (Module 6).
17. What's inside: attention and embeddings (Module 8).
18. Many games, one controller (Module 9).
19. Shipping it: real time, browser, precision (Module 10).

---

## Inbox

New ideas land here first, then get a home above.

- (2026-11-30) Generalising to new looks: scenery carries over to unseen art styles,
  the cast doesn't -- a model that learned one hero by heart must learn to copy any
  hero from the prompt. Held-out art directions as the test set (F40).
- (2026-11-30) Warm starts that continue: carry AdamW's moments, the EMA and the rate,
  or every branch starts with a bump (F41b); and why carrying from a *young* parent
  slows the child (its second moments remember early, large gradients).
- (2026-11-30) Lower loss, worse long rollout: a key-free continuation model at 0.19
  lets its hero fade to an empty world within seconds, where the 0.29 one drifted into
  patterns. Uncertainty averaged by a few-step sampler erases small things over time;
  a 32-frame validation can't see it -- measure long horizons (F40).
- (2026-11-30) Keys last, on a key-free model: movement and walls carry to unseen art
  directions (49/160 held out, from 35), the hero survives 10 s rollouts -- but mostly
  because the model got better, not because of the keys (the same model with no keys
  keeps it too). Shots, kills and deaths never appeared: small rare events are the
  last thing learned and the first lost across styles (F43). Episode idea: separate
  "it got better" from "the change did it" with a null-input control.
- (2026-11-30) Lower loss is not better play: after a cooldown, a lower rate (-3%), a
  second warm-up (-2.4%) and twice the width (-2% more, 4x parameters) all moved
  validation and none moved a benchmark mechanic (F44). Episode: "what the loss can't
  see" -- show the three curves falling and the benchmark table frozen beside them.
  Break it: grow a model by HyperCloning, prove the outputs identical, then watch it
  trail the control for 2,000 steps before it pays.
- (2026-11-30) A reference frame: one frame of the same game at another moment, always
  clean, marked only by its RoPE position (32 steps before the window), kept in the
  KV cache forever by turning its keys in time as the window slides (F45). Episode:
  "telling the model which world it is in". Ablations: no reference; a sprite-sheet
  card instead (run, F51: ahead 13-19% on validation until a shared spike at ~2.85k hit
  it twice as hard; level with the frame run 1k steps behind at 5k; sprites from noise
  too early to judge in either); a frame from the clip itself (it would copy that
  moment); a learned tag instead of a RoPE gap. Side lesson for the episode: an A/B on
  identical batches spikes on the same step, and the spike's size can decide it.
- (2026-11-30) Curriculum as data: one plan of phases and a rate drawn point by point,
  instead of three jobs that each warm-start the last (configs/plan). Episode: "a
  training run is a schedule" -- the same curriculum, one command.
- (2026-11-30) What the loss can't see, part 2: validation is 75% the t = 0.94 level,
  which the 4-step sampler never visits (it asks at 0, 0.1, 0.25, 0.5); one missing
  hero would add 0.50 to it, yet a hero fading over 10 s of rollout barely moves it.
  Measure the thing you care about (hero reader over long rollouts).
- (2026-11-30) A still picture means GAME OVER: started from the reference alone, the
  model freezes into the banner in ~5 of 12 worlds -- the only still clips it saw were
  game-overs. Ablation: start from one real tubelet instead.
- (2026-11-30) Experiments as configs: with Hydra groups (game, task, model size) every
  "break it" ablation is one override and a sweep is `-m` -- worth an episode in
  Module 1 on organising experiments so a run is reproducible from one line.

- (2026-11-30) Compute calculator: given width, depth, tokens and chip, predict
  clips/s, memory and cost -- a small script from the formulas in E1.1-1.3, checked
  against every measured run.
- (2026-11-30) Gradient noise scale / critical batch size on a checkpoint (E1.6).
- (2026-11-30) Inverse dynamics as an auxiliary objective: predict the key from two
  frames, a general way to make few-pixel action effects matter.
- (2026-11-30) Does it generalise or memorise one game? Unseen physics and looks.
- (2026-11-30) Where this sits among DIAMOND and Oasis (read side by side): all three are
  autoregressive, action-conditioned diffusion you can play. DIAMOND: 4M-param U-Net
  over pixels, last 4 frames stacked as channels, EDM, 3 Euler steps, a separate
  reward/termination net. Oasis: ViT-VAE latents + DiT, Diffusion Forcing, "dynamic
  noising" of the context. Ours differs in exact thresholded pixels, a block-causal
  exact KV cache, a clean prefix instead of Diffusion Forcing, engines in the loop with
  random keys, and benchmarks scored against the engine. Possible related-work episode.
  Oasis 500M from its inference code (open-oasis; the etched-ai repo is gone, a fork
  remains): 360 x 640 -> ViT-VAE, patch 20 -> 18 x 32 x 16 latents (75x smaller); DiT
  patch 2 -> 144 tokens a frame, width 1024, 16 blocks, 16 heads, each block spatial
  attention then causal temporal attention (factorized: 32 frames x 144 = 4,608 tokens),
  axial RoPE in space, RoPE in time. Causal per frame, not per 2-frame block. Keys: a
  25-dim vector (23 buttons 0/1, camera x/y in [-1, 1]) through one Linear, added to the
  timestep embedding per frame -- our `ButtonEmbedding` plus continuous axes. DDPM
  v-prediction, sigmoid betas, 1,000 levels; tokens are 64 values into width 1024, so
  velocity is fine there (as our `predict="data"` finding predicts). Sampling: 1 prompt frame,
  100 DDIM steps a frame, a 32-frame sliding window recomputed every step, no cache.
- (2026-11-30) DIAMOND chose EDM over DDPM because DDPM drifted at few steps, and EDM
  predicts the clean image when noise dominates: the same argument as `predict="data"`
  (explorer model). Cite it beside JiT.
- (2026-11-30) Noise on the context (Oasis's dynamic noising, GameNGen's augmentation)
  against our clean prefix plus thresholding, for long-rollout drift. A 1 / 2 / 4 / 8-step
  sweep scored on the benchmarks, like DIAMOND's 1-vs-3-step ablation (HNS 1.96 vs 3.05).
  What Oasis's code does: every past frame is re-noised to level min(current, 30% of the
  steps) -- level 299 of 1,000, alpha_bar 0.797, SNR 3.9, which is our flow t = 0.66 at
the same SNR: a heavily noised past -- with fresh noise at every denoising step, so the model never
  sees a clean past at inference. That answers our objection to Diffusion Forcing (the
  shifted schedule rarely draws a clean past): don't use one. The cost is the cache:
  fresh context noise each step means recomputing the window. Our version that keeps the
  cache: train the prefix at a random low level `t_ctx` (we already take `t` per
  tubelet-frame), and at play noise each finished block once, at a fixed `t_ctx`, before
  caching it. Ablation: t_ctx = 1 (today) / 0.9 / 0.8 / 0.66 (Oasis's), on 300-frame explorer
  rollouts (drift per 2-s window) and the benchmarks.
- (2026-11-30) Gradient norm as the early warning: now logged (F41). Does it rise before
  the validation loss on a spike? Look at the next run that spikes, and at 768 x 12 at 1e-3.
- (2026-11-30) Do we need captions? Unconditional image diffusion works (CIFAR, FFHQ) but
  is much worse on many-mode data (unconditional vs class-conditional ImageNet; RCG, Li &
  He 2023, closes the gap by conditioning on a self-supervised embedding). Our from-noise
  styles samples blend styles the same way (F40). For a world model the prompt frames are
  the caption -- richer than any label -- so a style id should help from-noise samples
  but not rollouts. Ablation: a style-id embedding with dropout, scored both ways; and a
  cast-only vs scenery-only styles split, to show the hero failure is copying, not modes.
- (2026-12-01) Teacher, diffusion and self forcing: what the past looks like in training.
  Ours is teacher forcing (clean real past, the `context_prob` prefix) mixed 50/50 with
  whole-clip diffusion; Diffusion Forcing noises each frame independently (DDPM levels,
  uniform per frame, no SD3 shift); CausVid distils a bidirectional teacher into a
  4-step block-causal student (DMD) trained on noised real context; Self Forcing trains
  on the model's own rollouts through the KV cache -- the fix for exposure bias, which
  is what our long-rollout drift looks like. Correction to the CLAUDE.md note: the
  "0.05% of draws above t = 0.9" argument is about our shifted schedule, not Diffusion
  Forcing (uniform gives 10% a frame); uniform per-frame levels are untested here.
  Why we skip CausVid's distillation: thresholding to exact pixels already makes 4
  Euler steps match 20.
- (2026-12-01) Phase 1 (key-free, reference, from noise) per style: one 50-step clip per
  style from `gunner-ref-uncond-dit512x12` 10k, the first frame of a level as the
  reference. Common styles hold their world; cave, volcano (the rarest, weights 1.0 and
  0.7 of 17.2) and held-out city lose structure. Not the pixels: isolated pixels match
  the references (cave 2.5% vs 1.9%), off-palette pixels 0.04-3%. Guesses, in order:
  too few steps for the number of worlds (val still steep at 10k), 1e-3 spiking twice,
  a very multimodal target (no keys, half random play), position-only lookup of the
  reference (F48), black skies pulled toward GAME OVER (F47, F49). Test: per-style
  colour-histogram distance and GAME OVER rate at 4k/6k/8k/10k; then 768 x 12 against
  512 x 12, both at a 5e-4 peak with equal style weights (F36: bigger is far more
  step-efficient but spikes at 1e-3). Script: `ref_styles.py` (session scratchpad).
- (2026-12-01) Related work, multi-game: Gato (Reed et al. 2022) is one policy over 604
  tasks, not a world model -- image tokens are never predicted; prompted with a
  demonstration instead of a task id (our reference frame's idea); Atari generalist
  human-level on 23 games against 44 for the same 1.18B model on Atari alone, the
  sharing cost our mixed model shows (67 vs 111). Genie (Bruce et al. 2024) is the
  multi-game world model: VQ tokenizer (160 x 90, patch 4, 1,024 codes), a latent
  action model inferring 8 actions from pixels (no labels), an 11B MaskGIT dynamics
  model over factorized space / causal-time attention, 16 frames of memory, ~1 fps.
  Points for episodes: (a) budget -- its *smallest* dynamics model (41M) trained 200k
  steps at batch 256 (~51M clips), about 80x our phase-1 run (10k x 64); (b) actions as
  additive embeddings "improved controllability" -- what we do; (c) curation: 30k of
  244k hours kept by a learned classifier gave a better FVD at ~10% of the data;
  (d) Delta_t PSNR (inferred vs random actions) is their key-sensitivity metric, a
  cousin of our action_sensitivity gap; (e) latent actions are how to learn from game
  video without keys -- we have the keys, so we skip it.
- (2026-12-01) Why not start from a pretrained DiT? What is out there: DiT-XL/2 (675M,
  SD-VAE latents, class labels, DDPM, CC-BY-NC weights; only XL was released), SiT-XL/2
  (the same network trained with flow), JiT (pixel-space, x-prediction: the closest
  in spirit), video DiTs (Wan 2.1 1.3B, LTX-Video, CogVideoX; VAE latents, text), and
  Open-Oasis 500M (action-conditioned, Minecraft latents). Against using them: (a) size --
  the smallest is ~10x our 58M gunner model, which already plays at only ~10 fps in the
  browser; (b) inputs -- they read latents or RGB, we read palette-index bit planes, so
  the patch embedding and head start fresh and only the middle blocks carry over;
  (c) positions -- absolute 2D sin-cos in the residual stream vs our 3D RoPE inside
  attention, plus a causal mask they never saw; (d) cold starts are cheap here (clean
  frames by step 2,000, $1-4 a run) and what fails is one-pixel mechanics, key
  following and copying a hero -- none of which an ImageNet prior knows. GameNGen
  (fine-tuned SD 1.4) is the counterexample worth citing; DIAMOND, Oasis and Genie
  trained from scratch. The experiment worth one episode: the in-domain version --
  pretrain on all eight games, fine-tune on gunner, against gunner from scratch at
  equal steps, scored on the benchmark. Optional outside-prior arm: dit768x12 is
  exactly ViT-B's shape (768 x 12, 12 heads, MLP 4x), so B-sized pixel-space blocks
  (JiT-B, if its weights are out; it uses SwiGLU and RMSNorm, so it is a port, not a
  load) could seed the middle of the network.
- (2026-12-01) Loss against compute (E6.1, E6.5; F53, docs/scaling-notes): every surviving training curve on
  log-log FLOPs axes, priced at our measured ~$6 per 1e18 (Modal H100, ~200 TFLOPS,
  20% of peak). The project so far is ~1e19 FLOPs (~$60); Genie's smallest model was
  2e20. Straight lines everywhere, no floor yet (dino's validation alone bends). By
  look, world task with keys, 512 x 12: jungle 0.0102 (flat rate) < classic 0.020 <
  styles + reference 0.028 < styles 0.037 < random looks 0.108 -- the more worlds, the
  higher the loss; the jungle model's first loss on styles clips was 1.95. Fitting the
  styles runs' flat-rate stretches (L = Linf + a C^-alpha on lineage compute) puts the
  jungle's loss at ~1e19 FLOPs (~$60, 0.6 H100-days, ~270k steps) on the best curve
  (reference + QK-norm plan, alpha 0.49), $100-200 with an assumed floor of 0.004-0.007,
  and ~3x more without the reference. Falsifiable checkpoint: that fit says ~0.019 at
  3e18. Episode: "how much compute does variety cost?" -- and the honest caveat that a
  world seen once may have a higher floor than one seen a million times.
- (2026-12-01) A fix is a rule for every game, or it's a bug in the others: F37's key
  fixes lived in the run-and-gun's recorder, and the mixed stream recorded the old data
  for every other game (and the run-and-gun inside the mix) for two days. Put the rule
  where every game inherits it (base class, shared controller, one recorder) and test
  it per game: "holding a button for 30 frames gives exactly one press's frames" (F54).
  Episode material for E4.2 or a short on auditing a data pipeline.
- (2026-12-01) Wide models spike late: 2x16x16 at 1024 wide diverged at 1e-3 (step
  4,550) and at 5e-4 (step 8,000), with QK-norm, while 512 wide recovered from its spike
  (F58). An episode on stability at width: bf16 vs fp16 autocast, the lr per width, why a
  1,500-step probe can't see it. A patch-aware stem/decoder (a conv over the patch) is
  the experiment that could still make bigger tokens pay.
