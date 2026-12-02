# Findings log

A dated record of what was tried, what was measured, what surprised us and what we
changed. It is written to be turned into a tutorial on training world models, one
short video per entry, so wrong turns are kept, with the numbers that exposed them.
The reference manual with every current number is `CLAUDE.md`; the commits named
here hold the code and longer explanations.

Each entry: **what we did**, **what we saw** (measured), **the lesson**, and the
commit(s).

---

## 2026-11-28 · Part 1: a dino game and a model that dreams it

### 1. The game is the data pipeline (`a5c2571`)
- A headless dino runner draws 48 x 128 `bool` frames; bots play it inside the
  DataLoader workers, so nothing is ever written to disk. ~1,400 clips/s per core.
- **Lesson:** a world model's data is a game you can run, not a dataset you store.
  Determinism from a seed, everything visible in the frame, and a frozen frame after
  game over are the rules that make it usable.
- Gotcha found later: each DataLoader worker must get its own seed, or every worker
  plays identical games and batches fill with duplicates.

### 2. No VAE: tubelets of raw pixels (`06ebc1d`)
- 2 x 8 x 8 tubelets of +-1 pixels, 1,536 tokens per 32-frame clip; lossless.
- **Lesson:** the clips are already latent-sized; a lossy encoder would blur exactly
  the one-pixel details the rules depend on (the gap under a high bird, score digits).

### 3. Samples looked like noise for 1,000 steps -- the EMA, not the model (`b28267d`)
- With EMA decay 0.999 from step 0, samples stayed ~50% pixels on while the loss fell
  normally: the EMA still held 37% of the untrained, zero-output model at step 1,000.
- **Fix:** warm the decay up, `min(0.999, (1+n)/(10+n))`.
- **Lesson:** when samples disagree with the loss, suspect the copy you sample from.

### 4. Keep the GPU busy (`86a34b0`, `fb3fbec`)
- A per-step `.item()` stalls the CPU on the GPU every step. Running loss on device,
  fused AdamW, one `_foreach_lerp_` for the EMA. A kernel trace showed ~63% of CUDA
  time in elementwise ops: `torch.compile` gave 1.65x and 22% less memory.

### 5. Train at high noise; compare runs by validation loss only (`9211fef`)
- Logit-normal noise levels shifted toward noise by 3 (SD3's shift): 60% of steps
  below t = 0.3, where a large redundant clip's layout is decided.
- The training loss depends on the schedule, so it can't compare runs; a fixed
  validation loss (fixed clips, fixed noise, 8 levels) can. In one run they read 0.64
  vs 0.71 for the same model.

### 6. 3D RoPE, theta 100 (`b67ba4c`)
- Rotary positions over (time, row, column), 12/10/10 of a 32-dim head. theta 10,000
  barely turns across a 16 x 6 x 16 grid; 100 does. Later this is what lets the KV
  cache slide forever.

### 7. One cooldown is all there is (`4595127`)
- Warmup-stable-decay: the first cooldown cut validation 43.6%; a second, from an
  already cooled model, 0.6%. Validation noise scales with the learning rate (29% of
  the mean at 1e-3, 3% at 1e-4), so "has it flattened?" needs a different bar per
  phase. We cut a still-improving flat phase short once: wrong call.

### 8. A learning rate measured, not reasoned (CLAUDE.md, 11-28)
- At width 256: 1e-3 beat 5e-4 and 3e-4 clearly (0.073 vs 0.118 vs 0.121 after 1,500
  steps). Width-scaling rules predicted ~5e-4. Measure with a $0.40 sweep.

---

## 2026-11-28/29 · Part 2: making it a game you can play

### 9. Action conditioning barely matters -- until you hide the future (`a177c74`, `56f374a`)
- Adding the key as an embedding: the wrong-keys loss gap was only ~1.6%. A
  bidirectional model sees the frames after a jump and doesn't need the key.
- Block-causal attention (a 2-frame block sees itself and the past): gap 1.9% -> 16.4%
  at the noisiest levels, action embedding norm grew 1.67 -> 2.71.
- **Lesson:** conditioning only works if the model can't cheat around it.

### 10. Rolling forward needs a clean past in training (`a4058f9`)
- One flow time per 2-frame block; half the training clips get a clean prefix of 1-15
  blocks, left out of the loss (at t = 1 the target is unpredictable).
- Why not diffusion forcing: the shifted schedule puts 0.05% of draws above t = 0.9,
  so independent noise per block would almost never show a clean past.
- Result: JUMP onset exactly on time 14/16; arcs match the engine to the pixel.

### 11. The model learned the bot, not the game (`a4058f9`)
- Holding NOOP into a rock, the model jumped anyway 7/16 times -- on the bot's
  schedule. The bot only jumps when a rock comes, so "rock" and "jump" always
  co-occurred. Training longer made it *worse*.
- **Fix:** half the clips with random keys on a copy of the bot's game.
  NOOP into a rock: crashed 0/12 -> 10/12; false jumps 3/12 -> 0/12; validation on
  bot-only clips went *down*.
- **Lesson:** a world model trained on a competent player learns that player.

### 12. Real time: an exact KV cache, 860 ms -> 50 ms per block (`c30a379`)
- A finished block sits at t = 1 and, causally, never sees later ones, so its keys and
  values are final: cache them. 4 Euler steps behave exactly like 20 after
  thresholding. A cached 96-token pass is only ~5x cheaper than a full 1,536-token
  one on a Mac: kernel launches dominate at that size.

### 13. "It feels laggy": the frame rate hid it (`a27a69d`)
- Making blocks as fast as possible kept 30 fps, but frames piled up and every key
  landed later: 0.9 s behind after 15 s. A worker thread cost more than it saved.
- **Fix:** start each block just after the previous one's first frame shows; latch taps.
  Tap to visible jump: ~100-120 ms.
- **Lesson:** measure tap-to-response, not frames per second.

### 14. What drifts over a minute: the score's hundreds digit (CLAUDE.md)
- 60 s of play, 31/31 jumps on time, clean frames; the hundreds digit failed to
  carry 2 of 7 times -- the same rate with the slow sampler, so it's the model.
- **Lesson for later games:** a counter tests arithmetic, not the world. The explorer
  and run-and-gun use tallies of pixels instead of digits.

### 15. In the browser (`5d3adb7`, `9b44758`)
- ONNX on WebGPU, a fixed-size cache with a -1e9 bias for empty slots, outputs kept
  on the GPU. ONNX Runtime Web 1.22 computed the graph wrong and drew noise; 1.31.1
  agrees with the CPU to 1e-3. **Check a runtime against the CPU before trusting it.**

---

## 2026-11-29 · Part 3: colour, a second game, and attention

### 16. A game designed for a model: the explorer (`24d9f11`, `f46337d`, `a02387f`)
- Top-down, 16 colours, endless map as a pure function of (seed, x, y). The score was
  dropped; a minimap shows what you've seen, so memory is in the frame.
- Every clip is a new map with a random amount already explored, half random keys.

### 17. Colour as bit planes (`e60dfc1`)
- A palette index 0-15 is 4 +-1 planes; thresholding gives back an exact colour. The
  frame was sized 64 x 96 so the token grid matches dino (96 tokens a block).

### 18. Static everywhere: a token wider than the model (`98c29c0`)
- The first explorer run drew salt-and-pepper over every frame; loss stuck at ~0.57,
  ~0.6 even at t = 0.94. Each colour token has 512 values; the input layer is 256
  wide and sees only 50.2% of the noise (measured). Predicting velocity means
  predicting all of the noise -- the unseen half stays as static.
- **Fix:** predict the clean frame; velocity = (x1_hat - x_t)/(1 - t) outside the net.
- Per noise level at the end: the velocity run sat at ~0.55 everywhere (close to the
  0.498 the bottleneck predicts); the data run was 20-30x lower except at t = 0.94.
- **Lesson:** if a token has more values than the model is wide, predict the data.
  And look at samples: the loss curve looked merely "flat".

### 19. Scored against the engine (`98c29c0` and after)
- Deterministic game => every key sequence has one true future. Over 32 frames: view
  scrolled right 95.4% (was 82%), sprite exactly right 88% (was 0%), ground already
  shown 97.4%, newly revealed ground 82%. Over 10 s the frames stay clean but the
  world drifts into its own.

### 20. Attention maps -- and the cache reaches past the window (`73474d2`)
- Recomputing a step as one forward over the 16-block window *did not match* once the
  window slid (~1e-3 velocity): cached keys from layer 2 up still carry blocks that
  have left. The capture had to use the real cache.
- What heads do: some copy the sprite from the previous block (99.9%); two track the
  scroll to where content was 2 blocks back; layer 1 reads the minimap (48%). Walking
  back over ground seen 8+ blocks earlier, only ~6% of attention goes there -- the view
  on return matches the engine 76% vs 93% outbound. That explains the drift.

---

## 2026-11-29 · Part 4: more games, one model, endless variety

### 21. The run-and-gun (`7c1b7cf`)
- An original side-scroller: run, jump, shoot (12 key combinations), soldiers, bunkers,
  pits, ledges, 3 lives. Level a pure function of (seed, column).
- The bot died mostly in pits: after a step down it was already over the water.
  Pits are now 2 columns inside one segment so both banks are level -- every pit can
  be jumped, by construction.
- **Bug found:** local MPS training hung forever at the first checkpoint save. A
  `non_blocking=True` copy of an unpinned batch on MPS hung the next `.cpu()`. Async
  copies are now CUDA-only.

### 22. A model on a game it never saw (`bfab39f`)
- The explorer model, started from run-and-gun frames: it redrew the scene as its own
  top-down world within the first generated block (sky -> water, ground -> sand and
  forest, right third -> a minimap). A one-game model has no notion of another game.

### 23. One controller for every game (`4d1b776`)
- First design gave each game its own key ids (explorer 0-4, run-and-gun 5-16).
  Replaced: a general-purpose world model should get what any game gets -- a d-pad and
  buttons A, B (20 states). The same press is the same token everywhere; the game
  decides what it does (B shoots in one game, nothing in the other). Random keys press
  all 20 in both games so "this button does nothing here" is learned.

### 24. Does the data cover the game? (`a3e3d27`)
- Measured over 1,500 run-and-gun clips: every biome ~equally, shots 72%, kills 21%,
  deaths 13%, game over 10%... but the bot never passed 22 kills, so the tally's second
  row (24+) never appeared. A good player would reach it; the model would invent it.
- **Fix:** half the games start with a random HUD (0-60 kills, 1-3 lives). 28% of clips
  now show the second row. **Lesson:** measure coverage before training; a mediocre
  bot leaves holes exactly where good players go.

### 25. How long to train? (mixed run `mixed-dit256x12-causal`, finished 2026-11-29)
- Explorer from scratch: clean samples by step 2,000; validation 0.45 / 0.27 / 0.21 /
  0.153 at 2k / 5k / 10k / 30k. Dino's causal fine-tune: on-time jumps by 2,000.
- The mixed run (both games, controller keys, 12k steps, ~$2): at step 6,000, rollouts
  from real starts stay in their own game and the run-and-gun player persists (at
  1,000 it vanished). Its *unprompted* sample GIFs sometimes blend the games -- from
  pure noise nothing tells it which game it's in. Prompted play is the right test.
- **Finished:** EMA validation 1.17 / 0.76 / 0.52 / 0.44 / 0.403 at 1k / 2k / 5k / 9k /
  12k, still falling in a straight line. The cooldown (9.6k-12k) gave only -8%
  (0.437 -> 0.403), against -44% for dino's first cooldown: this model is under-trained,
  not settled. ~240 clips/s on an A100, GPU busy often 0-60%: the run-and-gun's ~71
  clips/s per core holds the data back.
- **It doesn't confuse the games when prompted.** 4 run-and-gun prompts rolled 120
  frames each: every frame stayed in the run-and-gun (no minimap, no explorer tiles).
  What goes wrong is within the game: the hero vanishes for ~16 frames after running
  off a ledge, enemies blink in and out, snow and ground textures wash out to flat
  grey. Played in the window it looked "pretty corrupted". So a game-ID token would
  fix the unprompted blends, which nobody plays, and not this.
- **Trained before themes, so it only knows the classic looks.** The run started at
  12:24; themes landed at 12:47 (`40f56b2`), and Modal ships the local code when the
  container starts. Validation split by game, same 32 clips and noise as training:

  | clips | all | explorer | run-and-gun |
  |---|---|---|---|
  | classic look (what it trained on) | **0.400** | 0.362 | 0.438 |
  | today's stream (random looks, 9 in 10) | 9.63 | 11.21 | 8.06 |

  The classic number reproduces the run's own 0.403, so the export and the clips are
  right; the 24x is the new looks. **Lesson:** a validation loss is only comparable
  while the data generator is frozen. Pin the code a run used (log the commit) and
  re-check old checkpoints when the generator changes; any run from now on trains on
  themed worlds, a much wider distribution, and will need more steps than this one.
- **It runs and jumps, but B (shoot) does almost nothing.** 16 classic prompts, each
  rolled 24 frames by the model and by the real game, once with a key held and once
  with NONE, same noise; "shot pixels" are shot-coloured pixels that appear only with
  the key (with R they also count scenery, so read them for B):

  | key held vs NONE | real game | step 4k | step 8k | step 12k |
  |---|---|---|---|---|
  | B: shot pixels | 120 | 22 | 5 | 11 |
  | B: prompts where any appear | 16/16 | 12 | 11 | 10 |
  | B: pixels changed at all | 159 | 3,074 | 717 | 284 |
  | R: pixels changed | 27,413 | 20,174 | 21,352 | 21,772 |
  | A (jump): pixels changed | 1,682 | 3,580 | 2,094 | 1,313 |

  Running and jumping move about as many pixels as the real game. Shooting never got
  going, and training pushed B toward doing *nothing*: what it changed shrank 11x from
  4k to 12k while the shots stayed at a tenth of the real count. The data was right
  (the 12:24 code maps B to shoot). Likely why: a shot is a few pixels moving 4 a
  frame, ~120 pixels over 24 frames (0.08% of the clip, against 1.8% for dino's jump,
  which already needed the causal mask to be learned); B fires only when the hidden
  cooldown allows; and in the explorer, half the data, B really does nothing.
  **Lesson:** the loss is spent where the pixels are. A rule that shows up as a few
  pixels needs a test of its own -- here, held key vs NONE against the engine -- and
  probably more weight than the plain average gives it.

### 26. Parametric art direction (`40f56b2`, `5ee144a`)
- Every world draws its look from its seed: colour roles with contrast rules, 12
  texture families, 9 skyline styles, generated people/creatures/props, HUD layout,
  and physics (gravity, jump height, speeds) -- the same rules underneath.
- The model sees palette *indices*, not RGB: recolouring an index changes nothing it
  sees, so variety must come from which index plays which role, shapes and textures.
- Readability bugs found by tests over 40-60 worlds: a hero could blend into a later
  zone's sky (zones now pick backdrops clear of the cast); a checker floor is half its
  detail colour, so blockers must avoid *every* floor colour; the fog once equalled an
  explored colour.
- Trained models only know the classic look, so evaluation and the player default to
  it; new training uses random worlds.

### 27. A shared base, a registry, one launcher, and three new games
- Every new game takes controller keys natively (no translation) and shares
  `games/arcade.py`: lives, a tally, respawn blinking, GAME OVER, a theme per seed,
  `step(key, render=False)`. `games/registry.py` lists every game with how to make
  it, its bot, its looks and its tunable numbers; the launcher and the mixed training
  stream both read it, so a new game is one module plus one registry entry.
- **Sky Raid** (vertical shooter over procedural land and sea), **Glide** (auto-scrolling
  flapper), **Crossing** (lane hopper whose traffic is a pure function of lane and
  frame number, so it is never stored).
- `python -m games.launcher`: one window, any game, random or classic look, any seed,
  a bot toggle, frame rate, and every world number live (+-10%, restart the world).
- **Bugs and fixes worth a video:**
  - Glide's bot overshot every gap: one flap climbed 16 px of a 24 px gap. Worlds now
    cap a flap's climb at 55% of the gap (tested on 40 worlds), and the bot flaps only
    if the climb's top stays in the gap -- from dying in ~230 frames to 35-106 gaps in
    2,000 frames.
  - Speed is a data-pipeline feature. Crossing drew at 2.5 ms a frame (each lane
    re-hashed per tile) -> 43 us with per-lane caches. Sky Raid listed on-screen
    turrets 3+ times a frame; Glide rebuilt pillars and a collision mask every frame.
    Fixed: a five-game mix went 43 -> 99 clips/s per core.
  - Crossing's look-ahead bot (5 cloned futures per decision) costs 0.35 ms a frame:
    fine for playing, too slow to skip hundreds of frames per clip, so its clips start
    by jumping to a random safe lane at a random moment instead.

### 28. "Too weird to read": constrain the random space to places that make sense
- Feedback after playing: random worlds were hard to read. Measured with a simple
  number -- the share of neighbouring pixel pairs that differ ("busyness") -- random
  worlds were 2-3x busier than the hand-made looks: explorer 27%, Crossing 33%, Sky
  Raid 38% (60% at the 90th percentile), against 11-13% for classic.
- Four causes: (1) colours assigned to parts at random -- red skies, white ground, green
  water; (2) busy textures (stripes, checkers, diagonals) over whole floors and walls;
  (3) heroes and enemies as random mirrored blobs; (4) detail shades picked
  independently of their base -- bright specks on a dark floor.
- **Fixes:** curated art directions (`games/theme.py` STYLES: meadow, forest, desert,
  beach, snow, dusk, night, cave, volcano -- daytime weighted up), each listing the
  colours that make sense for each part, its skylines and props, whether it has stars
  or a sun; calm textures only for large areas (plain, light speckle, grain; bricks for
  stone); hand-drawn sprite templates recoloured per world (`games/pixelart.py`: ships,
  raiders, birds, hoppers, walkers); detail always a near shade of its base.
- **After:** explorer 15% (classic 13%), run-and-gun 8% (11%), Sky Raid 16%, Glide 8%,
  Crossing 19%. Tests keep every game's random worlds under 22% and check colours come
  from a real art direction (200 worlds). The data stream got faster too: 99 -> 112
  clips/s per core for the five-game mix.
- **Lesson:** "variety" and "noise" look the same to a metric that only counts
  differences, and very different to a person. Randomise inside curated, coherent
  options, and measure readability (busyness, contrast) alongside variety.

### 29. Three scrolling games: Ascent, Cavern, Dungeon
- Feedback on the first list: too many fixed cameras. This batch moves the camera
  three new ways, each still a pure function of the seed and position:
  - **Ascent** (`games/ascent.py`): climb one-way platforms; the view rises with you
    and never comes back down, so falling off its bottom costs a life. Row k of
    platforms is a function of (seed, k); moving platforms and pacing creatures are a
    function of the row and the frame number. Each row's main platform drifts by
    smooth noise from the row below, never further than a jump reaches.
  - **Cavern** (`games/cavern.py`): a thrust ship in an endless winding cave, camera
    on both axes. Eight headings (the "ship" template and a new 45-degree one, quarter
    turns of each), gravity and momentum. The tunnel's centre line and height are 1D
    noise in x; rock outcrops are 2D noise per 8 x 8 tile, allowed only near the walls.
  - **Dungeon** (`games/dungeon.py`): top-down rooms; walk through a doorway and the
    next room slides in (12 frames across, 8 vertically). Doorways belong to the wall
    between two rooms, so both rooms agree; row y = 0 is always open east-west, so
    there is always somewhere new. Blocks are a quarter pattern mirrored, never on the
    cross joining the doorways; monsters (wanderer, chaser, shooter: a new "crawler"
    template) start only on tiles reachable from the middle and away from doorways.
    Kills and taken gems are the only state, and stay when you come back.
- New controller readings: Ascent A or up jumps; Cavern left/right *turn* (not move),
  A or up thrusts; Dungeon A held keeps your facing while walking (strafe). Same 20
  keys, three more meanings for the model to learn per game.
- **Measured** (random worlds, one core): data 103 / 63 / 102 clips/s; all eight colour
  games mixed 93. Busyness (median of 40 worlds) 8.7% / 16.1% / 14.7%. Bots, 8 worlds,
  up to 3,000 frames: Ascent median 1,225 frames to GAME OVER, Cavern 358 (it scores
  2-13 and dies fairly fast -- random-key clips and the random HUD cover the rest),
  Dungeon survives all 3,000 frames, 28-45 on the tally, 20-30 rooms.
- **Wrong turns worth a video:**
  - Cavern's tunnel was cached a column at a time, keyed by exact x. The bot asked
    for fractional x every frame, so every call missed and evaluated the noise for one
    column (~120 us). Now 256 columns are computed per call, rounded: 11 -> 24 clips/s.
  - The warm-up was the rest: up to 600 bot frames per clip to get somewhere
    interesting. The cave is a function of x, so a clip now starts at a random x on the
    centre line and flies 0-60 frames: 24 -> 63 clips/s. Same trick as Crossing.
  - Dungeon's bot got stuck forever firing at a monster behind a block: its
    line-of-sight check traced from its centre while shots started half a pixel higher,
    in the row of tiles above. Shots now start from the centre, and after 900 frames in
    one room the bot gives up and leaves.
  - Dungeon failed the readability test (25% busy against a 22% limit): the floor is
    most of the screen, and a speckle that is calm on a small patch is noise over a
    whole room. Half the detail on floors and blocks: 14.7%.
- **Lesson:** a world that is a pure function of position gives you three things at
  once -- nothing to store, coming back shows the same thing, and clips can start
  anywhere without playing there.

### 30. A default look for every game, and random parts made of real materials
- Feedback: every game should open on a very reasonable look, and the random colours
  were still strange. Earlier passes fixed the *places* (curated art directions);
  what was left were the *parts* each game picks on its own.
- **Classic looks.** Every controller game now has `classic_theme()`: hand-picked colours
  and middling numbers, the same in every world, with only the layout from the seed.
  Sky Raid: green islands, blue sea, a white fighter, grey raiders. Glide: blue sky,
  green hills, grey stone pillars, a yellow bird. Crossing: grass, grey roads with
  white dashes, a blue river, brown logs, red/white/blue cars, a yellow hopper.
  Ascent: blue sky, grassy earth ledges, a climber in red. Cavern: brown rock round a
  dark blue cave, a white ship. Dungeon: grey stone walls, an earth floor, the
  explorer in blue, a green slime, a red bat, a dark blue caster. `looks` lists
  "classic" first for every game (explorer and run-and-gun too), so the launcher
  opens on it. As in the older games, 1 random world in 10 is classic.
- **What made random parts strange** (seen on a contact sheet of 40 worlds):
  1. Parts picked as "any colour far from the scene": navy roads with light-blue
     cars, grey logs, blue dungeon blocks, light-blue beaches. Contrast was satisfied;
     sense was not.
  2. Landscape colours used for built things: grass dungeon floors, navy walls.
  3. Brick texture on natural rock (caves looked like walls), light-blue cave air.
  4. Detail shades picked as any colour at the right distance from the base: red
     specks on brown rock, red edges on grey blocks, red ledges.
  5. White and yellow horizon bands; black blob trees at dusk.
- **Fixes:** each part picks from what it could be made of (a road is asphalt or dirt,
  a log is wood, a dungeon floor is stone, earth or sand, cave air is black or deep
  blue), still kept clear of its neighbours; rock uses calm textures, not bricks;
  `K.near` takes a colour's natural shades (`SHADES`: grass -> dark grass, sand ->
  dark sand, rock -> light rock ...); sky bands are blue; obstacles are never black
  outside volcanoes.
- **After** (median busyness, 30 worlds, classic / random): Sky Raid 17.5 / 16.8%,
  Glide 6.4 / 7.3, Crossing 17.9 / 20.0, Ascent 8.1 / 8.5, Cavern 10.3 / 11.7, Dungeon
  17.2 / 16.0, explorer 13.6 / 14.3, run-and-gun 11.4 / 9.1. Random worlds are now
  about as calm as the hand-made ones.
- **A test that moved with the worlds:** drawing the classic share first shifted every
  random world, and the bot-score test (4 worlds, 400 frames) failed for Ascent (mean
  3.0) and Dungeon. Not worse bots: they score from gems and rooms, slowly (12 worlds:
  2.8 and 4.7 at 400 frames, 6.5 and 12.7 at 1,000). The test now runs 1,000 frames.
  Likewise an explorer data test asserted the second clip of a map showed more
  explored ground than the first; with new maps two neighbours tied (883 and 883), a
  short walk over known ground. It now checks never less, and more by the last clip.
- **Lesson:** busyness can be fine while a picture is still wrong. Contrast rules say
  what a part must stand apart from; only a list of materials says what it can be.

### 31. What the clips actually show: event coverage in every game (2026-11-29)
- **What we did:** `python -m games.coverage` runs each game's training stream
  (`games.mixed.game_clips`, unchanged -- tested frame for frame) with a watcher on
  the recorded game's `step` that diffs its state before and after each of the 32
  steps. Events come off the state generically: a list or set that grows (`bullets`,
  `soldiers`, `collected`, `visited`), `lives` down, `tally` up, `dying`, `done`,
  `invulnerable`, so a new game is covered with no code. 2,000 clips per game, seed 0,
  random looks, half bot and half random keys, as training makes them. Tables in
  `artifacts/coverage/all.md`.
- **Shots are not rare.** In the run-and-gun 72% of clips contain a shot of yours
  (1.8 a clip), so the 12k-step mixed run saw ~380k run-and-gun clips and ~700k shots.
  Entry 25's failure to draw shots is not a shortage of examples; it is how little of
  the loss a shot is (~0.08% of the pixels). Rarity is ruled out as the cause.
- **B fires on about 1 frame in 5 it is held** (9.9 B frames, 1.8 shots a clip), the
  cooldown at work; 66% of clips hold B with nothing fired. Mostly readable from the
  bullets on screen, but it does make the key a weaker signal than run or jump.
- **What is rare** (share of clips; for scale, at batch 64 an 8-game mix shows each
  game 8,000 clips per 1,000 steps, so 1% is 80 examples per 1,000 steps):

  | game | rare events |
  |---|---|
  | dungeon | GAME OVER 0.1%, gem 1.5%, respawn 1.4%, death 1.7%, enemy fires 4.2% |
  | crossing | hop sideways 3.6% (the bot never does it), GAME OVER 2.9% |
  | explorer | diamond 6.7%; random keys collect almost nothing (gold 6%, diamond 1%) |
  | glide, ascent, cavern, gunner | GAME OVER 3-4% |
  | skyraid | GAME OVER 7.8% (the most) |

- **Who causes what differs by game.** Glide's and Crossing's bots never die (0% and
  0.7% of their clips): every death there comes from random keys. Explorer, Glide,
  Crossing and Ascent bots never press B (they have no use for it), so "B does
  nothing" is learned from random-key clips only. Dungeon's bot almost never dies
  either, and random play there doesn't (3%), so the dungeon barely shows dying at all.
- **Lesson:** count events before blaming data, and count per game. The obvious
  suspect for the missing shots (too few examples) was wrong by orders of magnitude;
  the real gaps are elsewhere -- deaths and GAME OVER in the dungeon, sideways hops,
  diamonds -- and none would have shown in a validation loss.

### 32. A mechanics benchmark: did the event happen as planned? (2026-11-29)
- **Why:** validation loss says how close the pixels are, not whether a jump happened
  on time. Every claim so far about what a model "does" came from eyeballing a few
  rollouts. We wanted one fixed set, per game, that scores each mechanic.
- **What we built** (`games/gunner/bench.py`, `tiny_world_model/bench.py`, sets in
  `benchmarks/gunner-classic` and `-random`, 2 MB each): 10 mechanics x 16 scenarios.
  A scenario is 8 real frames, a key plan and a control plan from the same start
  (tap A vs nothing, hold B vs nothing, run right vs stand). `build` plays thousands of
  starts on the engine and keeps one only when the engine shows the mechanic with the
  plan and not with the control. **Readers** turn any frame into what a player sees --
  the hero's row and facing, a shot at the muzzle, lives, kills, enemy shots, ground
  scroll, GAME OVER -- by matching the world's own sprites, so engine and model frames
  go through the same code. A scenario passes only if the model matches the engine on
  both plan and control: ignoring the keys fails the plan, drawing the event whatever
  you press fails the control.
- **Checking the checker:** the engine scores 160/160; a model that ignores keys
  (plays the control both times) 32/160, exactly the two mechanics no key drives
  (walls, enemy fire). Readers against the engine's state: hero row 100%, lives and
  kills 100%, shot onsets 98%, scroll 100% (classic).
- **Two reader bugs the self-test caught:** an empty lives slot over sky of the
  icon's colour matched every opaque pixel of the icon (read 6 lives); and a 3-pixel
  shot matches any stretch of ground in its colour. Readers now count a sprite only
  where it differs from its surroundings. What's left (5% of random-look frames) are
  worlds that draw the lives icon in the sky's own colour -- invisible to a player
  too, a readability bug in the themes.
- **The mixed model (`mixed-dit256x12-causal`, step 12k) on gunner-classic: 31/160.**

  | mechanic | pass | | mechanic | pass |
  |---|---|---|---|---|
  | run right | 15/16 | | hold fire | 0/16 |
  | run left | 15/16 | | kill | 0/16 |
  | wall stops you | 0/16 (runs through) | | death | 0/16 |
  | jump (A tapped) | 0/16 | | GAME OVER | 0/16 |
  | shoot (B tapped) | 0/16 | | enemy fires | 1/16 |

  Hero sprite drawn right (80%+ of its pixels) on 53% of the frames the engine shows
  it; 9 phantom kills/deaths/GAME OVERs in 150 controls. Running is the one thing it
  learned. **Jumping is dino's bot confound again:** with A held it jumped in 4/16, U
  held 7/16, right+A 5/16, at frames 2-19 when the engine jumps at frame 0, and 3
  controls jumped unasked. When it does jump the arc is the engine's to the pixel (20
  px peak). It learned *when the bot jumps*, not what A does.
- **Lesson:** "it plays the game" from a GIF was badly optimistic. Scored per event,
  the model ran and did almost nothing else on command. Next: train the run-and-gun
  alone and score it on this, so a mix is never blamed for what one game can't learn.

### 33. The explorer's benchmark, and a shared core for every game's (2026-11-29)
- **What we did:** split the run-and-gun benchmark into a shared core (`games/bench.py`:
  scenarios, plan vs control, the visibility filter, save/load, judge, report, the
  engine and key-blind checks) and per-game parts (mechanics, readers, how to find
  starts). The explorer's (`games/explore/bench.py`) has 12 mechanics x 16 scenarios in
  `benchmarks/explore-classic` and `-random`: walking each way, bumping (turn only), a
  2-frame tap carrying a whole tile, a key mid-step ignored, gold, diamond, fog
  lifting, coming back to the same view, A/B doing nothing (20-key models only).
- **Checks:** engine 192/192 in both looks; a key-blind model 32/192 (the two
  "nothing should happen" mechanics); readers against the engine's state 100% on
  facing, scroll, both tallies (classic), 99.5% scroll in random looks.
- **Scores on explore-classic:**

  | | explorer model (`-causal-x`, 30k) | mixed model (12k) |
  |---|---|---|
  | walk up / down / left / right | 10 / 12 / 13 / 12 of 16 | 6 / 4 / 11 / 8 |
  | bump: turn only | 13 | 1 (walks through) |
  | tap: a whole tile | 15 | 5 (moves on its own in controls) |
  | keys ignored mid-step | 13 | 7 |
  | gold / diamond | **0 / 0** | 0 / 0 |
  | fog lifts | 10 | 2 |
  | come back: same world | 13 | 11 |
  | A/B do nothing | -- | 12 |
  | **all** | **111/176 (63%)** | **67/192 (35%)**, 33 phantom treasures |

- **What surprised us:** the explorer model walks, turns, bumps and carries a tapped
  step through well -- hidden state it was never told about -- yet **never adds a
  pixel to the treasure tally**, in 32 scenarios. Its frames show the tally intact
  (that's what "minimap 98%" measured), just never growing. One pixel per treasure is
  the same kind of event as the run-and-gun's 3-pixel shot (entry 25): the loss barely
  sees it. Its failed walks are nearly all one thing: in 11 of the 14 where the walk
  itself was wrong it went *farther* than the engine (48 px vs 32, 24 vs 16) -- the
  engine stopped at water or a tree coming into view, the model walked on, as if it
  drew open ground there or walked through it. The mixed model, 12k steps on two
  games, is worse at everything the explorer model can do.
- **Lesson:** the benchmark found a whole mechanic the earlier per-pixel evaluation
  scored as fine. Small events need their own tests. With the shared core, a new
  game's benchmark is only its mechanics, readers and starts.

### 34. Benchmark scores over training, and how noisy one score is (2026-11-29)
- **What we did:** scored every checkpoint the runs kept (`docs/games/make.py --curves`
  turns the results into the site's charts): the explorer model at 21k-30k (the
  trainer keeps only the last 10 numbered checkpoints, so its early training is gone)
  and the two-game model at 1k-12k on both benchmarks. Same scenarios and same sampling
  noise for every checkpoint, ~100 s each on MPS. Then rescored three checkpoints with
  two other noise seeds.
- **Noise:** explorer model 30k: 111 / 116 / 119 of 176. Two-game 7k: 86 / 91 / 76 of
  192 (controls right 160 / 171 / 151); 12k: 67 / 70 / 70. One score moves by up to 15
  on sampling noise alone, mostly in the controls. Neighbouring checkpoints that differ
  by less than ~10 are not different.
- **Explorer model:** flat from 21k to 30k (100-111), cooldown included -- everything
  it learns it has learned by 21k. Treasure is 0 at every checkpoint.
- **Two-game model, explorer:** 9 (1k) -> 41 (2k) -> 65 (3k) -> ~85 (7k): walking, taps,
  keys ignored mid-step, A/B all climb together. Then plans hold (98 -> 96) while
  controls slip 161 -> 150 (seed means), inside the 7k noise: a hint of drift, not a
  measured decline.
- **Two-game model, run-and-gun:** running learned between 2k and 6k (15/16 by 7k);
  every other mechanic 0 at all twelve checkpoints; total flat from 7k at 31/160.
- **Lesson:** a benchmark score needs an error bar before a curve of them means
  anything. 16 scenarios per mechanic and one noise seed resolve "learned / not
  learned" (0 vs 15) but not a 5% drift; for that, average several seeds or add
  scenarios. And keep early checkpoints: `keep_checkpoints` threw away the explorer
  run's first 20k steps, the part of the curve that would show when each mechanic
  appears.

### 35. A run-and-gun model of its own (started 2026-11-29)
- **Why:** the two-game model learned to run and nothing else in the run-and-gun
  (entry 34); a model of this game alone, trained twice as long as the explorer
  model, says whether that is the mix or the game.
- **Run `gunner-dit256x12-causal`** from commit `aaf2873` (the code a run uses is
  whatever is local when it starts -- entry 25's lesson): `--game gunner --actions 12
  --causal --context-prob 0.5 --random-keys 0.5 --action-dropout 0.1`, width 256 x 12,
  4 heads, batch 64, lr 1e-3 wsd (cooldown from 48k), 60k steps, compiled, A100-40GB,
  10 CPUs / 9 workers. Random looks (9 worlds in 10 themed): it is scored on
  `benchmarks/gunner-random` and `-classic`. Every checkpoint kept (every 2,000 steps,
  `keep_checkpoints` 30), so the benchmark curve starts at step 2,000 this time.
- **Measured so far:** ~218 clips/s (the explorer model's run: ~293); GPU busy dips to
  0-55% in some windows, so 9 workers still don't always keep up with themed
  run-and-gun clips. ~5 h, ~$11. Final results to come.
- **Midway, the same story as the two-game model.** Benchmark passes (plans right),
  EMA weights, 4 steps:

  | step | 2k | 6k | 10k | 14k |
  |---|---|---|---|---|
  | gunner-random, of 160 | 11 | 18 | 21 | 24 |
  | gunner-classic, of 160 | 3 | 19 | 28 | 29 |
  | run right / run left (classic, of 16) | 0 / 0 | 15 / 4 | 15 / 12 | 15 / 13 |
  | jump, shoot, hold fire, kill, death, GAME OVER | 0 | 0 | ~0 | ~0 |
  | action embedding distance NOOP-J / NOOP-S / NOOP-R | 0.38 / 0.36 / 0.87 | 0.36 / 0.41 / 1.72 | 0.52 / 0.53 / 2.20 | 0.73 / 0.66 / 2.71 |

  A key-blind model scores 32/160, so 29 is below it: running is learned and nothing
  else. At step 2k "wall stops you" passes only because the model doesn't move at all.
  Not the readers: with A (or up) held for all 24 frames the 14k model's hero stays at
  the same row in 16/16 classic prompts while the engine's rises on the next frame, and
  holding B draws no shot in 16/16 (the one shot it draws appears with or without B).
  Not the data: the jump bit is on in 29% of training frames, shoot in 31%. The model
  itself barely separates the keys: the embedding for "jump" sits 0.7 from "nothing"
  where "right" sits 2.7 -- keys that scroll the whole screen are learned, keys that
  move a 10-pixel sprite are not yet. The J and S gaps did not move from 2k to 6k and
  have started to grow since, so this may still come: the run is at full lr to 48k.
  **Lesson so far:** training on the one game alone did not make the small-sprite keys
  come sooner; the mix was not what held them back.
- **The loss doesn't care about jump or shoot at all (step 14k).** 48 validation clips
  (seed 1, 23 with random keys), 4 clean tubelet-frames, the same noise; loss with the
  recorded keys against the same keys with one part changed, per noise level
  t = 0.0625 / 0.25 / 0.5 / 0.75 / 0.94: jump bit flipped +0.3 / +0.1 / 0 / 0 / 0%,
  shoot flipped +0.2 / 0 / 0 / 0 / 0%, left and right swapped +109 / +32 / +3.0 / +1.0 /
  +0.8%, another clip's keys +52 / +20 / +3.1 / +1.0 / +0.6%. The signal is small: in the
  benchmark's own plan/control pairs a jump changes 0.9-1.3% of a clip's pixels, a shot
  0.02%, running 13-17%. Training is otherwise healthy (train loss 0.18 / 0.115 / 0.098 /
  0.092 / 0.084 at 2k / 6k / 10k / 14k / 18k, EMA val 1.40 / 0.83 / 0.68 / 0.64 / 0.61,
  no spikes); from scratch, the action embedding trains at the base rate with no weight
  decay (`fresh_param_lr_mult` applies only to warm starts).

### 36. Is it capacity? A size sweep on the run-and-gun (started 2026-11-29)
- **Why:** at 20k steps the 256 x 12 model (14.7M parameters) runs both ways but its
  loss ignores jump and shoot (entry 35), and the loss curve was flattening. If the
  small-sprite keys are a capacity limit, bigger models should pick them up at the
  same step on the same data; and loss against size, at equal steps, is a first look
  at a scaling law for these models.
- **Design:** four sizes on identical settings and the identical clip stream (same data
  seed), all on one 60k-step wsd schedule and paused at step 20,000 with the new
  `TrainConfig.stop_at`, so every run has seen the same 1.28M clips at constant lr 1e-3
  and any of them can be resumed later as if it had never stopped. Head width 64.

  | run | width x depth | parameters | TFLOP a clip | GPU |
  |---|---|---|---|---|
  | `gunner-dit128x6-causal` | 128 x 6 | 2.0M | 0.034 | A100-40GB |
  | `gunner-dit256x12-causal` (entry 35, paused at 20k) | 256 x 12 | 14.7M | 0.176 | A100-40GB |
  | `gunner-dit512x12-causal` | 512 x 12 | 58.2M | 0.527 | A100-40GB |
  | `gunner-dit768x12-causal` | 768 x 12 | 130.3M | 1.051 | H100 (~53 GB of activations) |

  One learning rate for all (1e-3), on purpose: a confound, but the rate the width-256
  lr probe found best (CLAUDE.md, "The peak is measured"), and one fewer thing to
  change. Wider models may want less; a spike would show it, and every 2,000-step
  checkpoint is kept to rewind.
- **Speeds at the start (clips/s, achieved TFLOPS):** 128 x 6 on an A100: 252, 8.5;
  512 x 12 on an A100: 167, 88 (27 GB); 768 x 12 on an H100: **307, 322** (42 GB) --
  the largest model is the fastest run, the H100 being ~3.7x the A100 here. 20k steps
  take ~1.4 h, ~2.1 h and ~1.2 h: about $3, $4.5 and $4.6.
- **To measure at each checkpoint:** EMA validation loss; the run-and-gun benchmarks;
  the loss gap when only jump or only shoot is flipped (entry 35's test).
- **Gotchas on the way:** `modal app stop` asks for confirmation and, with no terminal,
  aborts (use `-y`), so the 256 run went past 20k before it stopped; its 20k checkpoint
  is the comparison point. Three `modal run`s at once hit "App create rate limit
  exceeded" on the third; launch them a little apart.
- **Cut to 4k steps for budget** (a $4 cap): each run was stopped right after its
  4,000-step checkpoint, ~$3 for the three by list prices. The 256 run's 4k checkpoint is
  its comparison point. Everything below is at step 4,000 (EMA weights) unless said.

  | | 128 x 6 | 256 x 12 | 512 x 12 | 768 x 12 |
  |---|---|---|---|---|
  | parameters | 2.0M | 14.7M | 58.2M | 130.3M |
  | EMA val loss at 3.5k | 1.82 | 1.01 | 0.73 | **0.56** |
  | EMA val loss at 4k | 1.74 | 0.94 | **0.60** | 2.56 (mid-spike) |
  | gunner-classic / -random, of 160 | 8 / 11 | 6 / 12 | **24 / 20** | 7 / 9 (mid-spike) |
  | run right / run left (classic, of 16) | 6 / 0 | 6 / 0 | **14 / 10** | 1 / 0 |
  | jump, shoot | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
  | loss up when jump flipped (t = 0.0625) | +0.28% | +0.14% | +0.26% | +0.31% |
  | loss up when left/right swapped (t = 0.0625) | +27% | +41% | +55% | +7% (mid-spike) |
  | embedding gap NOOP-J / NOOP-R | 0.25 / 0.97 | 0.32 / 1.30 | 0.60 / 1.85 | 0.89 / 2.43 |

- **Loss falls with size like a power law, at least to 3.5k:** 1.82 -> 1.01 -> 0.73 ->
  0.56 over 65x the parameters, about loss ~ N^-0.28 at a fixed step. The 512 model at
  4k (0.60) is where the 256 model was at **20k** (0.61), and its benchmark score at 4k
  (24 classic) is the 256 model's at ~10k. Bigger models are much more step-efficient.
- **But capacity did not bring jump or shoot.** Every size's loss moves by at most 0.3%
  when only the jump or shoot bit is flipped, while the move keys' gap grows with size
  (27% -> 41% -> 55%). The embedding gap for jump does grow with size (0.25 -> 0.89),
  so the bigger models do separate the key a little -- they just don't draw anything
  different for it. 4k steps is early (the 256 model hadn't started by 20k either), so
  this says "not quickly", not "never".
- **The 768 model is unstable at lr 1e-3:** EMA val spiked at step 1,500 (0.71 -> 3.61,
  recovered by 2k) and again at 4,000 (0.56 -> 2.56), the checkpoint we have. Train
  loss jumped 0.10 -> 0.17 there. Its 4k benchmark and gap numbers are of a damaged
  model; the clean comparison point for it is the val loss at 3.5k. The 512 model had
  small bumps (1.5k, 2k) but no spike. A real scaling curve wants a lower peak lr for
  the widest model (5e-4 or 3e-4) -- the single-lr shortcut above fails at 130M.
- **Lesson:** capacity buys loss and running, fast, and does nothing yet for the
  few-pixel keys. That matches the literature on small objects (Oh et al. 2015: a
  missed bullet barely costs squared error; DreamerV2 on the Pong ball; OC-STORM): the
  fix is in what the loss weighs, not in the model's size. Next: a short fine-tune
  that up-weights changed pixels (or the engine's own sprite masks) in the loss.
- **More sampling steps don't bring the shot back** (256 x 12 at 20k, the 16 classic
  shoot scenarios, the same 4-step sampler but 4, 20 or 50 steps): passes 0 / 0 / 0,
  a shot drawn with B 1 / 0 / 0 of 16, without B 0 / 0 / 0. On the ~17 pixels a shot
  changes in the first 6 frames the model matches the engine 2% of the time at 4 steps
  and at 50. It does carry bullets that were already flying (5 of the engine's 9 shot
  sightings in the control's first 4 frames): it can draw a bullet, it just never
  starts one. So the 4-step sampler (its last step jumps from t = 0.5, where an
  unsure few-pixel event rounds to nothing) is not what hides it; the model never
  learned that B makes one. Consistent with the flat loss gap.
- **How often B actually fires in the training clips** (1,500 clips of `clip_stream(seed=7,
  random_keys=0.5)`, each recorded step checked against the engine's own rule: fires
  if alive, cooldown 0 and fewer than 3 shots out). B is pressed on 14,781 frames and
  fires on **20%** of them: blocked by the cooldown 65%, game over 6%, dying 4%, three
  shots already out 5%. Bot clips fire on 28% of B frames, random-key clips 18%. The
  reason is holding: random keys hold ~6 frames and the bot holds B too, so most B
  frames come mid-cooldown. **The first frame of a press fires 74% of the time; a held B
  11%.** Per clip: 80% have B pressed, 74% fire at least once (~2 shots a clip), 6% press
  B and never fire. The cooldown is hidden state (4-8 frames, drawn per world), only
  partly readable from how far the last shot has flown. So "B -> a shot" is a noisy
  label, but there are ~2.5M real shot onsets in 20k steps of batches, and **jump,
  which has no cooldown, is not learned either** -- the noise can't be the whole story.
- **Jump: the label is noisy too, and the model can't draw the hero in the air at all.**
  Same 1,500 clips: the jump key is down on 12,552 frames and starts a jump on 10.5%
  (first frame of a press 52%, the rest mid-air 38% or dying 10%; a held key 3%). Held
  jump hops again on landing, so the hero is off the ground on **60% of alive training
  frames** (bot clips 42%, random-key clips 76%) -- the majority. Yet from prompts cut 2
  or 4 frames into a real jump (16 jump scenarios, the engine's own frames as the prompt),
  the 256 x 12 model at 20k loses the hero: readable in **0-4%** of the next 8 frames,
  classic and random looks alike (the engine 100%; prompts mid-run, 83% classic / 46%
  random). The frames show the sprite breaking into fragments and vanishing within a few
  frames. 20 and 50 sampling steps: 1%. So "the model ignores the jump key" understates
  it: it has not learned to draw a hero in flight, the commonest state in its data.
  Guess, not tested: an airborne hero's next position depends on hidden state -- this
  world's gravity (0.25-0.45) and jump speed, the sub-pixel velocity -- so the model's
  prediction is a blend of positions, and a blend of a sprite thresholds into fragments.
  The explorer's moves (a fixed 2 px a frame) have no such uncertainty.

### 37. Cleaner keys for the run-and-gun, and one look (2026-11-29)
- **Why:** entry 36 found the run-and-gun's keys mostly do nothing when recorded: B
  fired on 20% of the frames it was down (65% blocked by a hidden cooldown), jump
  started a jump on 10.5%, and random worlds hide their physics. A label that is
  usually a no-op, for reasons the frame doesn't show, is hard to learn from.
- **The rule now: buttons act on the press.** Jump on the frame A goes down if you are on
  the ground; fire on the frame B goes down if fewer than three shots are out; holding
  does nothing more, and there is no cooldown. Whether a key does anything now follows
  from the screen and the previous key, both of which the model sees.
  `GunnerConfig.buttons_on_press` (False restores the old rule, kept tested).
- **The data now taps buttons.** Random keys hold the direction ~6 frames but tap jump
  and fire for 1-2 frames, a press every ~24 and ~8 frames. (Tapping jump every ~8
  frames, the first try, kept the hero in the air 59% of the time with a third of the
  presses landing mid-air: a jump lasts ~22 frames.) The bot taps fire, at most every
  6 frames, so its shots keep the old rhythm.
- **Measured, classic look, 1,500 clips:** a fire press fires **80%** (2.3 a clip; the
  rest dying or three out), against 20% of B frames before; a jump press jumps 53%
  (the rest mid-air or dying, both visible); hero airborne 47% of alive frames (60%).
- **One look:** `TrainConfig.look = "classic"` (`clip_stream(look=...)`,
  `GunnerClips(look=...)`): every level in the hand-made look and one set of physics.
- **The benchmark follows the rule:** shots are read from the engine's new `fired`
  flag, and "hold fire" (held B: as many shots as the engine) became "rapid fire" (B
  tapped every 4 frames); "kill" taps too. The frozen sets in `benchmarks/gunner-*`
  were built under the old rule and must be rebuilt before scoring a model trained on
  this one. Models so far learned the old game.
- **Next: does the model draw these pixels at all, with no keys?** An unconditional,
  bidirectional model on classic clips (the dino path: a video model first, keys and
  causality added after from its weights).
- **Stage 1, `gunner-classic-uncond-dit512x12`: yes, it draws them.** Unconditional,
  bidirectional, 512 x 12 (58M), classic clips under the new rule (`--actions 0
  --random-keys 0.5`, `look` classic), lr 1e-3, 4,000 steps (60k schedule, `stop_at`),
  A100: 265 clips/s, 140 TFLOPS, ~20 min, ~$1. EMA val 0.88 / 0.42 / 0.35 / 0.23 /
  0.17 at 0.5k / 1k / 2k / 3k / 4k (not comparable with the causal runs: no keys, full
  attention, one look). 32 free samples (50 Euler steps, shift 3) against 32 real
  classic clips, read with the benchmark's readers:

  | | real clips | model samples |
  |---|---|---|
  | hero found | 87% of frames | 61% |
  | hero moving up or down | 43% of frame pairs | 14% |
  | player-shot sightings a clip | 26.3 | 5.4 |
  | clips with a player shot | 84% | **75%** |
  | enemy-shot sightings a clip | 7.4 | 1.8 |

  The frames show whole jump arcs with an intact hero, shots leaving the gun, blasts,
  soldiers and ledges. So the pixels the causal models never produced -- a hero in
  flight, a bullet -- are well within reach of a model with no keys, after 4k steps.
  It draws fewer of them than the data has (the hero less often found, less flight,
  a fifth of the shot sightings), so it is undertrained, not incapable. What failed
  before was producing them on cue: from a past it can't see the whole of (causal),
  in worlds with hidden physics (random looks), for keys that mostly did nothing (the
  old rule). Next, stage 2: warm-start a causal, 12-key model from these weights.
- **Keys as buttons, not combinations (`DiTConfig.buttons`).** The model's action input
  was one learned vector per key combination: the run-and-gun's 12 (3 moves x jump x
  fire), the controller's 20. So "jump" was six unrelated vectors (J, JS, LJ, LJS, RJ,
  RJS), each trained only on its own slice of the data, and nothing learned from RJ
  helped LJ. Entry 36's embedding gaps fit: at 4k the 512 model held "right" 1.85 from
  "nothing" but "jump" 0.60. Now a layout ("gunner": left, right, jump, fire) turns
  each id into the buttons it holds and sums one vector per button plus a shared
  `known` vector (nothing pressed is not the null action); right + jump + fire is
  exactly right + jump + fire (tested). It generalises: any game with a controller is
  buttons, and a combination never seen is still the sum of ones that were. Old
  checkpoints keep the per-id table (`buttons=""`).
- **A tubelet's two actions are added, so their order was lost.** The model turns frame
  f's action into a vector and sums the two of a 2-frame tubelet; "fire, nothing" and
  "nothing, fire" are the same input though the shot appears a frame apart, so the
  best guess is half a shot in each frame -- for a 3-pixel bullet, a blend that rounds
  away. True of every causal model so far. The simple fix, in the data: **keys change
  once per tubelet** (`clip_stream(key_frames=2)`; actions[0] alone, then pairs
  (actions[2k-1], actions[2k]) equal), so a press always lands on a tubelet's first
  frame. Random-key clips draw their taps per tubelet; the bot is asked once per
  tubelet and times its taps in game frames. Recording now clears the buttons held from
  the unrecorded lead-in (before, 0.2-0.7% of clips began with a press the game
  silently ignored). The benchmark's prompts and plans follow the same cadence ("rapid
  fire" is B for one tubelet, nothing for the next). Checked: replaying each clip's keys
  on a copy of its game gives its frames exactly, bot and random clips alike (400/400,
  tested). Per clip now: random keys 1.39 jump presses (0.58 jumps), 3.69 fire presses
  (2.59 shots), a shot in 88% of clips; bot 0.48 jumps, 0.87 shots.
- **Stage 2, `gunner-classic-buttons-dit512x12-causal`: jump is learned; fire isn't
  yet.** Warm-started from stage 1's 4k weights (`init_from`; only the button vectors
  fresh, at 10x lr), `--causal --actions 12 --buttons gunner --context-prob 0.5
  --random-keys 0.5`, classic, lr 3e-4 wsd, 4,000 steps, A100: 169 clips/s, ~30 min,
  ~$1. EMA val 0.145 / 0.134 / 0.118 / 0.106 / 0.097 at 0.5k / 1k / 2k / 3k / 4k. On the
  rebuilt `benchmarks/gunner-classic` (engine 160/160, key-blind 32/160), 4 steps:

  | mechanic | pass | plan right | control right |
  |---|---|---|---|
  | run right / run left | 6 / 8 | 14 / 16 | 8 / 8 |
  | wall stops you | 0 | 0 | 8 |
  | **jump** | **10** | **11** | 15 |
  | shoot / rapid fire / kill | 1 / 0 / 0 | 1 / 0 / 0 | 14 / 12 / 15 |
  | death / GAME OVER | 0 / 0 | 0 / 0 | 16 / 16 |
  | enemy fires | 3 | 3 | 3 |
  | all | **28/160** | | |

  Loss gaps (48 classic clips, 4 clean tubelet-frames, t = 0.0625 / 0.25 / 0.5): jump
  flipped **+24.4% / +2.3% / +0.6%** (every earlier model: at most +0.3%), fire flipped
  0 / +0.6% / +0.1%, left and right swapped +276% / +18% / +4.5%. Button vector norms:
  left 3.50, right 3.39, **jump 3.50**, fire 1.18 (known 1.18, null 1.91). So the jump
  button carries as much as a direction now; fire has barely moved from its start.
- **What it says.** After 4k + 4k steps and ~$2, jump went from never (0/16 at every
  size, entries 35-36) to on cue 11/16. What changed at once: one look and its fixed
  physics, keys that act on the press with nothing hidden, keys once per tubelet,
  buttons as vectors, and a key-free video model first. Not separated: any one of them
  could be most of it. Fire is still unlearned: a shot changes ~17 pixels, a jump a
  whole sprite's path. The total (28) is under the key-blind 32 because controls fail:
  with nothing pressed the hero runs in half the run scenarios (the bot runs right 70%
  of the time, and half the data is the bot's) and walls don't stop it; deaths and
  GAME OVER never happen on cue. Not measured: longer training, and fire with guidance.

### 38. One world: the jungle only (2026-11-29)
- **Why:** to get the core mechanics (run, jump, fire, walls, dying) learned before any
  variety, take away the last of it: classic still cycles four biomes (jungle, desert,
  snow, fortress) in 48-column zones, each with its own ground, sky, backdrop, pits and
  mix of hills, ledges and enemies.
- **`theme="jungle"`** (any one classic biome works): the classic cast and physics, every
  zone the jungle -- navy night sky, hills, grass and dirt, water pits, bushes, soldiers
  and bunkers. `TrainConfig.look = "jungle"`, `clip_stream(look=)`, the launcher's
  looks, and `benchmarks/gunner-jungle` (built on the current rules). The player now
  starts a model in the look it trained on (`model.trained_look`, from the checkpoint).
- **Run `gunner-jungle-buttons-dit512x12-causal`: 60k steps on the jungle only.** From
  stage 2's 4k weights (`init_from`, new optimizer and EMA), the same model (512 x 12,
  causal, `--buttons gunner`) and data settings (`--context-prob 0.5 --random-keys
  0.5`), `look` jungle, batch 64, lr 3e-4 wsd (warmup 500, flat to 48k, cooldown to
  3e-5 by 60k), from commit 995b032. Mid-run evaluation thinned to ~1% of the time:
  validation every 1,000 steps, samples every 5,000, a checkpoint every 2,000 (all
  kept; the benchmark curve is scored afterwards, locally). H100 80GB, 12 CPUs, 11
  workers: **~375-405 clips/s, 195-213 TFLOPS, 28 GB** in the first 300 steps, rising
  to **~490 clips/s, ~258 TFLOPS by step 3,000** (mean 432 over the first 3,000; GPU
  busy 87% on average, under 90% in 12 of 58 log lines -- data or evaluation pauses,
  not compute). Against the same model on an A100 (stage 2: 168 clips/s, 88 TFLOPS):
  **2.6-2.9x**. Both run at ~26-28% of their chip's fp16 peak (A100 312, H100 ~989
  TFLOPS dense), so the H100 wins on raw speed, not efficiency. At ~490 clips/s 60k
  steps take ~2.3 h, ~$10.
- **Why batch 64, not more:** the GPU is saturated at 64, so 128 would halve steps per
  hour, and whether this model is below its critical batch size (where a bigger batch
  is nearly free progress) isn't measured; the gradient noise scale would say.
  **Why 512, not 768:** the 768 was better per step in the sweep, but it can't reuse
  stage 2's weights; it is the next lever if this run plateaus.

- **Paused at step ~11,650 (2026-11-30),** by hand (`modal app stop -y`), after the 10k
  checkpoint played cleanly in the window (`play` picks the jungle look from it).
  Training loss ~0.010 at full lr 3e-4. The last checkpoint on the volume is step
  10,000, so resuming (re-run the same `modal run`) starts there and redoes ~1,650
  steps; the schedule is unchanged (flat to 48k, cooldown to 60k).
- **Stopped at ~11,850 of 60,000 (by hand, to move to a new experiment).** EMA validation
  0.091 / 0.075 / 0.066 at 1k / 2k / 3k and **0.026 at 11k**, still falling; checkpoints
  every 2,000 steps through 10k are on the volume (not yet scored on the benchmark).

### 39. Watch the model the way it ships; training code in sections (2026-11-30)
- **The monitor was testing the wrong task.** The sample GIFs generated all 32 frames
  together from pure noise; the playable model starts from 8 real frames and makes one
  tubelet at a time after a clean past. So the GIFs showed a world reshuffling from
  tubelet to tubelet while play was steady. The validation loss had the same blind
  spot: whole clips at one noise level, never the rollout setting.
- **Fix: tasks** (`tiny_world_model/tasks.py`). *video* validates whole clips and samples
  from noise; *world* (auto for causal models trained on clean prefixes) adds
  `val_rollout` (first 8 frames clean, loss on the rest) and its GIFs roll the EMA out
  from 8 real frames with `Stream` at 4 steps, as played, beside the real clip. Both
  draw the keys under every frame.
- **Training code reorganised** so experiments are easier to set up and read:
  `TrainConfig` in sections (model, data, loss, optim, eval, checkpoint), one table of
  per-game data wiring (`data.GAMES`), and a `Trainer` with small methods. Old flat
  checkpoint configs still load (`TrainConfig.from_dict`, tested).
- **Then Hydra** (same day). The config sections became a Hydra schema: one
  `configs/train.yaml` plus groups `game/` (dino, explore, gunner, mix), `task/`
  (video, world) and `model/` (sizes), overridden on the command line
  (`python -m tiny_world_model.train game=gunner task=world model=dit512x12 ...`, `-m`
  for sweeps). What comes in kinds is a `_target_` built with `instantiate` -- each
  game's dataset and clip stream, the task -- so the per-game table and the task picker
  are gone: a new game or task is a YAML file. Modal composes on the laptop and sends
  the finished config; its flags are now only the machine. Two gotchas: OmegaConf makes
  frozen dataclasses read-only, so `DiTConfig`, `Patching` and `Schedule` are no longer
  frozen; and a model that doesn't fit its game now fails at the first batch rather
  than before the loop.

### 40. Many art styles, one game (started 2026-11-30)
- **The jungle model, scored at last** (`gunner-jungle-buttons-dit512x12-causal` step
  10k, EMA, 4 steps), on the jungle benchmark (rebuilt for the current rules; engine
  160/160, key-blind 32/160): **81/160**. Run right 16, run left 16, **jump 16, shoot
  15, rapid fire 10**, wall stops you 5, kill 0, death 2, GAME OVER 0, enemy fires 1
  (of 16 each). Hero drawn right in 96% of frames. So with one world and clean keys the
  core controls are learned -- the first model that jumps and shoots on cue -- and the
  consequences (walls, kills, deaths, GAME OVER, enemy fire) are not yet.
- **The same model on new art styles** (`benchmarks/gunner-styles`, the same game drawn
  in random styles; engine 160/160, key-blind 32/160): **31/160**, below key-blind. The
  hero is drawn right in **6.5%** of frames and the controls show 139 phantom kills,
  deaths or GAME OVERs: it redraws an unfamiliar world rather than continuing it.
- **`styles`:** `style_theme(seed)` -- one art style per level (sky, parallax, ground,
  ledges, props, pits, a cast drawn in it), no zones and so no transitions, the jungle's
  physics and level mix in every world; one in ten the jungle itself.
- **Run `gunner-styles-dit512x12`** (in progress): from the jungle model's 10k weights,
  `game=gunner task=world model=dit512x12 data.look=styles`, lr 3e-4 wsd, 10k steps, H100
  (~386 clips/s, ~$2). EMA val 1.82 / 1.61 / 1.16 at 1k / 2k / 3k (the jungle run was
  0.026: new styles are far from what it knew). It trains on all nine art directions,
  so it can only be tested on unseen *worlds* of seen directions, not unseen styles.
- **Held out: two new art directions** (games/theme.py `HELDOUT_STYLES`: an overcast
  marsh, a stone city by day), in a table `roles()` never draws from unless asked, so
  no model -- this run included -- has seen them, and every existing world is
  unchanged. `benchmarks/gunner-styles-heldout` (engine 160/160, key-blind 32/160).
- **Result at 10k** (EMA val 1.82 / 1.16 / 0.72 / 0.46 at 1k / 3k / 6k / 10k, still
  falling fast; ~30 min, ~$2):

  | | jungle | seen styles | held-out styles |
  |---|---|---|---|
  | jungle model (before) | 81 | 31 | -- |
  | after the styles fine-tune | 44 | 32 | 31 |
  | run right / left | 15 / 16 | 13 / 13 | 11 / 13 |
  | jump / shoot | 10 / 0 | 1 / 0 | 0 / 0 |
  | hero drawn right | 81% | 23% | 23% |

  Running carries over to every style, seen or not -- and nothing else does yet.
  Jump and shoot went (and were partly forgotten in the jungle: 16 -> 10, 15 -> 0).
  The training GIFs say why: the model keeps each world's scenery in its style
  (sky, ground, ledges) but loses the **hero** whenever it isn't the jungle's -- it
  shrinks to fragments or vanishes within a few frames. A style also redraws the cast
  (the hero's build, hat and colours; soldiers or creatures), so the model has to copy
  an arbitrary hero from the prompt and move it, which it has not learned in 10k
  steps; the jungle hero it had learned by heart. Scenery generalises, the cast
  doesn't yet.

### 41. Keep the curves with the weights (2026-11-30)
- **What was missing.** Asked for the loss plots of the jungle and styles runs, there
  were none to show: the trainer printed a line per log and kept nothing. Every curve
  on the site was parsed by hand from Modal logs, and `modal app logs` returns only the
  last ~100 lines (fetched at step ~7,500, the run in progress showed nothing before
  step 5,200).
- **Now:** every log line (train loss, lr, gradient norm, clips/s, GPU, validation) is
  appended to `history` in the checkpoint, and a warm-started run copies its parent's
  history and lineage, so `gunner-styles` would carry `gunner-classic-buttons ->
  gunner-jungle-buttons -> gunner-styles` in one file. Each save writes `losses.png`
  and `history.json` in the run folder (`tiny_world_model/history.py`). Checked on a
  local three-run lineage (video -> world -> world with random keys, tiny model, CPU):
  one step axis, a band per run, the lr schedule of each run visible end to end.
- **Gradient norm is new in the log** (before clipping; mean and max per window, and
  fp16-skipped steps). It is the signal a spike shows first, before validation does.
  Kept on the GPU and read at log time like the loss, so no per-step sync.
- **Lesson:** metrics are part of the checkpoint. A run's history has to live where its
  weights live, or the reasoning behind a lineage of warm starts is lost by the time
  anyone asks. Runs before this one have no history; their curves are only as complete
  as the logs that survive (`--log RUN=FILE`).
- **Then TensorBoard** (same day). The PNG was hard to read: six small panels, and no
  way to tell whether a noisy curve was still falling. The histories now also feed
  TensorBoard: `<run>/tb/<i>-<run>` per run of the lineage, rebuilt from the
  checkpoint when a run starts and appended live, so warm starts continue on one step
  axis in their own colours, with smoothing, zoom and log scale. Rebuilding from the
  checkpoint instead of appending to old event files means a resume or a wsd rewind
  never shows a step twice (tested). For Modal runs, `modal_board.py` copies the
  volume's `tb/` folders down every minute and serves TensorBoard locally: no web
  endpoint, nothing public, nothing billed. Checked in the browser on the local
  three-run lineage: runs listed oldest first, curves continuing at steps 600 and
  1,000.
- **Was the learning rate holding it back? A three-way test.** From the styles run's 10k
  weights, 5,000 more steps on the same data and schedule (warmup 500, flat, cooldown over
  the last 1,000) at three peak rates, H100s, ~$1.20 each. EMA validation:

  | step | 3e-4 | 1e-3 | 3e-3 |
  |---|---|---|---|
  | 500 | 0.446 | 0.578 | 0.928 |
  | 1,500 | 0.419 | 0.524 | NaN from here |
  | 2,500 | 0.393 | 0.564 | dead |
  | 4,000 | 0.367 | 0.385 | |
  | 5,000 (cooled) | **0.335** | **0.326** | |

  **Mostly not the rate: the run was too short.** Both 3e-4 and 1e-3 went from 0.46 to
  ~0.33 in the same 5,000 steps; 1e-3 ended 3% lower, within noise. Mid-run the order
  was the reverse -- 3e-4 looked far better at 1,500 (0.42 vs 0.52) because a hotter rate
  sits higher until it cools: read a sweep after the cooldown. **3e-3 diverged:** train
  loss NaN from step 1,400 (on and off, fp16 skipping some), validation NaN at 1,500, the
  weights dead from 2,100 -- and the run kept training (and billing) to 5,000. The usable
  ceiling here is between 1e-3 and 3e-3. A NaN guard that stops a run is worth adding.
- **The 1e-3 model's benchmarks** (the lowest validation): seen styles **40/160** (from 32;
  run 14/14, wall 6, jump 1, shoot 0), held-out styles **35/160** (from 31), jungle 47/160
  (from 44; jump 14/16 again, shoot 0). Hero drawn right 37.5% / 38.7% / 84% (from 23 / 23
  / 81). More steps help everywhere and generalise to the unseen art directions about as
  well as to the seen ones -- but jump and shoot in new styles still wait on the hero.
- **The key-free stage again, from scratch on styles** (`gunner-styles-uncond-dit512x12`):
  bidirectional, no keys, 512 x 12, styles, lr 1e-3 wsd, 10k steps. Modal served an
  H200 for the H100 request; 275-450 clips/s, ~35 min. EMA validation 1.94 / 0.95 /
  0.62 / 0.49 / 0.35 / 0.30 / **0.264** at 1k / 2k / 3k / 6k / 8k / 9k / 10k; the
  cooldown (8k-10k) took 25% off. Two loss spikes at 1e-3 (step ~3,100: train 0.11 ->
  0.61, grad 1.44 over the clip; ~4,800: 0.27), each recovered within ~300 steps while
  the EMA took ~1,000 to shed it (EMA val 0.62 -> 1.24 -> 0.66). From scratch on many
  styles, 1e-3 sits near the edge: a lower peak (5e-4) or a longer warmup next time.
- **Its samples looked like a bug at 4k and weren't.** Clips from pure noise blended
  several styles into blocky collages, and 5 of 8 showed GAME OVER (16% of real styles
  clips do, 12% of jungle ones). Real clips render right and the same sampler drew clean
  jungle clips, so: with many styles and no frame to anchor one, an unsure model averages
  them, and the one thing drawn identically in every style -- the GAME OVER banner --
  comes out confidently. By 10k each clip mostly holds one style, heroes appear, and
  GAME OVER is on 1 of 8 frames shown. Lesson: whole-clip-from-noise is the hardest,
  least useful task for a world that the first frame should decide; a key-free stage
  trained to *continue* real frames (causal, clean prefixes) would fit the goal better.

### 42. The jungle model in the browser (2026-11-30)
- **What:** the jungle run-and-gun (`gunner-jungle-buttons-dit512x12-causal`, step 10k,
  EMA; 81/160 on its benchmark, FINDINGS 40) at `docs/gunner/`, the third playable page
  after dino and the explorer. Same export and page loop (`web.py`, `OnnxStream`); the
  page reads left/right as held, A (jump) and B (fire) on the press only, once each --
  as the engine reads them (`buttons_on_press`) and as the training clips tap them; a
  button held for many blocks is a key sequence the model has hardly seen. Each block's
  key goes to both of its frames, the cadence it trained on (`key_frames=2`). Prompts
  are 48 real starts in the jungle (`GunnerPrompts(rng, look)`, the look read from the
  checkpoint). The page stops when the model draws the GAME OVER banner
  (`shows_game_over` ported: the box ink > 60% and > 60 white pixels).
- **The size problem.** 58.2M parameters is 116 MB in float16, and GitHub refuses any
  file over 100 MB, so Pages could never serve it as one file. `web.split_weights`
  moves the initializers into ONNX external-data files of at most 90 MB
  (`weights-0.bin` 89.6 MB, `weights-1.bin` 26.7 MB, the graph 0.9 MB), listed in
  `meta.json`; the page passes them to ONNX Runtime as `externalData`. Smaller models
  export exactly as before (no `weights` files). Not chosen: int8 weights (58 MB in one
  file) would change the arithmetic, and the page should be the model.
- **Measured:** `OnnxStream` (split weights, float16-rounded) against `Stream` with the
  same float16-rounded weights: **20/20 tubelet-frames identical** over two prompts and
  10 blocks of run/jump/fire keys. WebGPU against ONNX Runtime's CPU backend on one
  pass: max difference 4e-6 in x and 7e-5 in the new keys, no thresholded pixel
  different (49,152). In the app's Chromium on an M-series Mac: **~190 ms per 2-frame
  block on WebGPU, ~10 fps** (the explorer's 256-wide model: 72 ms, ~27 fps), ONNX on
  the CPU in Python 196 ms. Width 512 against 256 roughly quadruples the matmuls, and
  the block time went up 2.6x. Keys checked in the page: right scrolls the jungle, Z
  lifts the hero, X sends a shot 4 px a frame the way he faces.
- **What a player sees** (`docs/gunner/img/hero.gif`): clean frames, soldiers and
  bunkers arriving, shots both ways -- and a soldier walking straight through the hero
  with no death, the benchmark's 2/16 deaths in one picture.
- **Lesson:** the browser budget is a design constraint, not an afterthought: 4 Euler
  steps plus a cache pass at 512 wide is 10 fps. Next levers, unmeasured: `?steps=3`
  (dino behaved exactly like 4), or distilling to fewer steps. Commit: this one.

### 41b. Continue, don't shake: warm starts carry the optimizer (2026-11-30)
- **The problem, on every chart:** each branch of the lineage started with a bump. A warm
  start (`init_from`) copied only the weights: fresh AdamW moments, a fresh EMA, and a
  warmup from 0 -- after a parent that had cooled to 1e-4, a new ramp to 5e-4 or 1e-3.
  The key-free continuation run showed it in its first 250 steps (loss 0.053 -> 0.081,
  lr reset to 0) and was stopped there, before its first validation.
- **Now (`checkpoint.carry="all"`, the default):** AdamW's moments for every tensor whose
  name and shape match, the EMA and its update count, the GradScaler, and a learning
  rate that starts at the parent's last rate and ramps to the new peak; a parent past
  its cooldown is continued from `checkpoint_before_cooldown.pt`. `carry="weights"`
  keeps the old behaviour for a change of task.
- **Toy check** (width 64 x 2, CPU): after a 1,500-step parent at 1e-3, a 200-step child
  carried everything and continued at validation 0.644 / 0.644 / 0.643 (EMA, steps 40 /
  80 / 120); weights-only bumped to 0.652 / 0.646 / 0.676. Train losses matched. After a
  60-step parent it went the other way (carried slower): young second moments still
  hold early, large gradients, so carried steps come out small. Carry from parents
  trained well past AdamW's ~1,000-step memory -- every real parent here.
- **The key-free continuation stage** (`gunner-styles-continue2-dit512x12`): from the
  key-free styles model's pre-cooldown step-8k copy, carried (all 130 tensors' AdamW
  state, the EMA's 8,000 updates, lr 1e-3 ramping to 5e-4 -- no shake), causal, clean
  real-frame prefixes on half the clips, no keys, styles, 10k steps, H100, ~30 min.
  EMA validation 0.342 / 0.291 / 0.266 / 0.253 / 0.236 / 0.239 / 0.227 / 0.213 / 0.200 /
  **0.191** at 1k-10k; rollout (8 real frames given) **0.181**. Flat at 5e-4 around 5-6k,
  then the cooldown took 10% off. No spikes at 5e-4 (gradient norm 0.025-0.04
  throughout). Lower than every warm-start-chain run on styles (best 0.326).
- **Its 10-second rollouts** (300 frames from 8 real ones, no keys): at step 2k the
  style held for 10 s in seen and held-out art directions alike, the hero survived in
  some worlds, but the scenery drifted into repeated patterns (rows of blobs, stars,
  bars). At step 10k the patterns are gone but the hero, enemies and props fade within
  2-5 s and the world settles into empty ground and sky -- seen and held-out styles
  alike. A lower loss did not make a better long rollout. Likely the model's own
  uncertainty: with no keys the hero's next move is unknown (half the clips are random
  keys), and the 4-step sampler's last step, from t = 0.5, draws the *average* of the
  futures, which for a small sprite rounds to nothing, step after step. At 16 steps
  the hero lasts longer in 3 of 4 worlds, but detail still drains (one world's
  neighbour-difference "detail" fell 0.085 -> 0.007). Next: give it the keys (the
  hero's future stops being a guess), and measure long-horizon drift, not only the
  32-frame validation.


### 43. Keys on the key-free styles model: 50/160 seen, 49/160 held out (2026-11-30)
- **The run** (`gunner-styles-keys-dit512x12`): from the key-free continuation's
  pre-cooldown copy (F41b's run at its step 8k), carried -- AdamW state for 130 of 131
  tensors, the EMA's 16,000 updates, lr 5e-4 with no ramp -- with the gunner button
  embedding (`buttons=gunner`) the one fresh tensor. World task (causal, clean prefixes
  on half the clips, random keys on half), styles look, 15k steps wsd, cooldown from 12k
  to 5e-5. H100 requested, H200 served, ~420 clips/s, ~40 min. The first attempt died
  at step ~1,100 when the Modal workspace was disabled (`ConflictError: workspace ...
  is disabled`), before its first checkpoint; once re-enabled the same command started
  over from the parent.
- **Validation (EMA), relative change per 500 steps:** 0.213 at the start, then 0.2044
  (-4.0%), 0.1985 (-2.9%), 0.1944 (-2.1%), 0.1909 (-1.8%), 0.1865 (-2.3%), 0.1824
  (-2.2%) at 3k. The keys bought a fast 4-5% in the first 1,000 steps, then the pace
  settled near 2% per 500, which is faster and much smoother than the key-free run's
  ~1.4% at the same rate (it had a +4.5% bump). Raw weights wobbled at 3.5k (val 0.229),
  4.5k (0.294) and 6.5k (0.207) -- gradient norm up to 0.048 -- and the EMA rode over
  them, once rising 5% (0.1824 -> 0.1885 at 4k) for a reading. Flat at ~0.150 from 10k
  to 12k (three readings within 0.149-0.153); the cooldown then took 10% off: **0.1353**
  (rollout 0.1248) at 15k, raw and EMA meeting (0.1355 / 0.1353). The same 10% the
  key-free run's cooldown gave.
- **Benchmarks** (EMA, 4 steps; engine 160/160, key-blind 32/160 on each):

  | mechanic (of 16) | styles (seen directions) | styles-heldout | jungle |
  |---|---|---|---|
  | run right / left | 16 / 14 | 12 / 11 | 16 / 16 |
  | wall stops you | 12 | 14 | 16 |
  | jump | 6 | 4 | **15** |
  | shoot / rapid fire | 0 / 0 | 0 / 0 | 1 / 0 |
  | kill / death / GAME OVER | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 |
  | enemy fires | 2 | 7 | 0 |
  | **all** | **50/160** | **49/160** | **64/160** |
  | hero drawn right | 62.8% of frames | 48.2% | 85.5% |
  | phantom events in controls | 6 | 37 | 3 |

  Up from the best warm-start-chain model's 40 (seen) and 35 (held out), and its hero
  6.5% -> 62.8%. Movement and walls now carry to unseen art directions; jump does in
  the jungle (15/16, as the jungle-only model's 16/16) but not in other styles, where
  the hero is drawn right only half the time and the jump reader sees a 7 px hop where
  the engine has 20. **Shooting is not learned at all** (the jungle-only model: 15/16
  at its 10k) -- a shot is a few pixels, and 15k keyed steps over many styles did not
  get there. Against the jungle-only model on its own benchmark: 64 vs 81.
- **10-second rollouts** (the same 4 worlds and prompts as F41b's, 300 frames, Stream 4
  steps). With keys (a fixed plan: mostly right, fire tapped ~1 block in 4, jump ~1 in
  10): in seen styles the hero is intact at 10 s in 3 of 4 worlds (one shrunk to a red
  scrap), held out 1 of 4 intact, one a pale ghost, two gone. The key-free model at
  its 10k had lost the hero in every world, seen or held out, within 2-5 s.
- **Is that the keys or the training?** The same keyed model rolled with the null
  action (no keys) keeps the hero almost as well: seen 2-3 of 4 at 10 s, held out 2 of 4
  intact (one better than with keys). So most of the gain is the better model (0.135
  against 0.191), not the keys resolving the hero's future; the keys add a little in
  seen styles. Four worlds each, so this is a read, not a measurement. The scenery
  still thins over 10 s -- fewer props and enemies, longer runs of bare ground.
- **Lesson:** the key stage finished what the key-free stages set up -- a model that
  moves and stops at walls in art directions it has never seen -- but small, rare
  events (a shot, a kill, a death) are still where it fails, and here they never
  appeared. The jungle-only model did learn to shoot, so it is not impossible at this
  size; it is a matter of signal per style. Next: more keyed steps, and a long-horizon
  measure (hero present, props per screen) beside the 32-frame validation. Commit: this
  one.

### 44. After the cooldown: a lower rate, a second warm-up, and twice the width (2026-11-30)

Three follow-ups on F43's keyed styles model (val 0.1353, rollout 0.1248, cooled to 5e-5),
all on H100s, batch 64, compiled, scored on the same EMA validation:

- **Lower still** (`gunner-styles-keys-low-dit512x12`, ~$1): from the *cooled* weights
  (`checkpoint.from_before_cooldown=false`, carry all), 5,000 steps from 5e-5 down to
  5e-6. Validation per 500 steps: 0.1344 0.1337 0.1329 0.1326 0.1322 0.1319 0.1316
  0.1314 0.1312 **0.1310** (rollout 0.1206): -3.2% in all, -0.7% for the first 500 steps
  and then 0.2-0.3% per 500. The first cooldown gave 3-5% per 1,000 steps; this is the
  dino result again (F-dino: a second cooldown -0.6%) -- going lower settles what is
  there, it does not find more. Benchmarks 52 / 48 / 64 (seen / held out / jungle)
  against 50 / 49 / 64: **3% lower loss, no mechanic moved** -- still no shot, jump in
  other styles 6/16.
- **Up again, same width** (`gunner-styles-ctrl-dit512x12`, the control, ~$0.8): the
  low-rate model's EMA weights only (`grow --same-width`, carry weights: fresh AdamW
  and EMA), warm up to 1e-4, 3,000 steps flat, cool to 1e-5 over 1,000. Validation
  0.1317 (+0.5% after the warm-up) 0.1314 0.1307 0.1296 0.1291 0.1285 0.1281 **0.1279**
  (rollout 0.1175): -2.4% from 0.1310 -- more than the whole 5,000-step low-rate run
  gave, in 4,000 steps. A rate high enough to move still finds loss a cooled model
  can't. Benchmarks 50 / 54 / 64.
- **Twice the width** (`gunner-styles-wide-dit1024x12`, ~$2.5): the same weights grown to
  1024 x 16 heads by HyperCloning (`tiny_world_model/grow.py`: each residual vector held
  twice, split weights [W/2 + e, W/2 - e] whose noise cancels; velocities match the 512
  model to 1e-4 on real clips, validation 0.11318 both), then the control's exact
  schedule. 231M parameters, 210 clips/s (the 512: ~400), 57 GB. Validation, control
  beside it: 0.1326 / 0.1317, 0.1315 / 0.1314, 0.1332 / 0.1307 (a wobble), 0.1302 /
  0.1296, 0.1286 / 0.1291, 0.1276 / 0.1285, 0.1263 / 0.1281, **0.1253 / 0.1279**
  (rollout 0.1147 / 0.1175). The grown model trailed for 2,000 steps, passed the control
  at 2,500 and finished 2.0% below it -- for 4x the parameters and ~2x the time per
  step. Benchmarks not run on the final weights (the first local copy was the step-3,000
  checkpoint, fetched before the run finished).
- **Lesson:** at this point neither width nor a lower rate is what the loss is waiting
  for. All three runs land within 4% of each other, and the two benchmarked ones play
  exactly as before. The model can draw these worlds; what it lacks is something to
  tell it *which* world it is in once the prompt has scrolled out of its window --
  the scenery thinning over 10 s (F43) says the same. Next: a clean reference frame of
  the world, always in context (F45). Also: fetch a run's final checkpoint only after
  the app has completed; `history.json` exists from the first checkpoint on, so waiting
  for it proves nothing. Commit: this one.

### 45. A reference frame, velocity against data, and the attention scores behind the spikes (2026-11-30)

- **The reference frame** (`gunner-ref-uncond-dit512x12`, F44's design: one frame of the
  same game at another moment, 32 RoPE steps before the window, nothing learned): the
  key-free styles stage of F40 repeated exactly (bidirectional, no keys, 512 x 12, lr
  1e-3 wsd, 10k steps, H100, ~300-340 clips/s, ~$2.5). EMA validation against the run
  without one, step for step: 2.10 / 3.23 (500), 1.67 / 1.84, 1.10 / 1.26, 0.950 / 0.945
  (2k), 0.689 / 0.807, spike / 0.625, 0.747 / spike, 0.560 / 0.661 (4k), 0.457 / 0.534,
  0.399 / 0.761 (spike), 0.355 / 0.591, 0.324 / 0.487 (6k), spike / 0.414, ..., 0.253 /
  0.299 (9k), **0.2215 / 0.264** (10k). Those are scored on slightly different clips
  (drawing the reference uses the stream's generator), so both final models were also
  scored on the same 16 clips and noise, the old one on the clip alone:

  | t | 0.06 | 0.19 | 0.31 | 0.44 | 0.56 | 0.69 | 0.81 | 0.94 | mean |
  |---|---|---|---|---|---|---|---|---|---|
  | no reference | 0.084 | 0.036 | 0.032 | 0.035 | 0.046 | 0.072 | 0.165 | 1.312 | 0.223 |
  | reference | 0.066 | 0.029 | 0.027 | 0.031 | 0.040 | 0.063 | 0.145 | 1.179 | 0.198 |
  | change | -21% | -20% | -15% | -14% | -13% | -13% | -12% | -10% | -11% |

  Better at every noise level, and most where the input is mostly noise -- where the
  world has to be decided and a picture of it helps most. Not yet benchmarked or rolled
  out long; this stage has no keys. A sprite-sheet "style card" was built first and
  dropped as too perfect an input; a frame of the clip itself would let the model copy
  the moment it is generating.
- **Velocity against data prediction** (`gunner-ref-vel-uncond-dit512x12`, the same run
  with `predict=velocity`, stopped at ~3.5k): its validation read 0.416 at step 500
  against data's 2.10 -- and meant nothing about the frames. At step 2,000 on the same
  8 clips and noise, per level:

  | t | 0.06 | 0.19 | 0.31 | 0.44 | 0.56 | 0.69 | 0.81 | 0.94 | mean |
  |---|---|---|---|---|---|---|---|---|---|
  | data | **0.121** | **0.090** | **0.096** | **0.120** | 0.171 | 0.293 | 0.727 | 7.141 | 1.095 |
  | velocity | 0.152 | 0.123 | 0.122 | 0.129 | **0.145** | **0.173** | **0.237** | **0.562** | **0.205** |

  Isolated noise pixels in 50-step samples: real frames 0.015, data 0.019, velocity
  **0.057** -- the explorer's salt-and-pepper again (F-explorer), milder because the
  model is now as wide as its 512-value tokens. The data model's mean is 80% its
  cleanest level: its velocity is (x_hat - x_t) / (1 - t), so the loss is
  ||x_hat - x||^2 / (1 - t)^2, and a tiny pixel error at t = 0.94 counts 256x. Where the
  picture is decided (noisy levels) data prediction is better. **Lesson: an averaged
  velocity loss can't compare two parameterisations; read it per level and count noise
  pixels in samples.** Data prediction stays.
- **The spikes are not the 1/(1-t)^2 weighting alone:** the velocity run, which has no
  such weighting, spiked too (step ~3,400: train 0.12 -> 1.21, EMA val 0.16 -> 1.40).
- **Attention scores across checkpoints** (raw weights, 2 real clips at t = 0.1/0.5/0.9,
  q.k/8 after RoPE, every layer; `attn_scores.py` in the session scratchpad):

  | run, step | largest score (layer) | mean row max | attention entropy | rows >90% on one key | norm Wq, Wk |
  |---|---|---|---|---|---|
  | reference 2k | 106 (12) | 16.2 | 0.53 | 1.9% | 22.0, 21.7 |
  | reference 4k (after spike ~2.8k) | **177** (12) | 17.4 | 0.50 | 2.9% | 28.1, 27.9 |
  | reference 6k (spike ~6.3k next) | 120 (12) | 16.9 | 0.49 | 2.8% | 30.7, 30.6 |
  | reference 8k | 70 (12) | 16.9 | 0.48 | 3.3% | 35.4, 35.4 |
  | reference 10k | 73 (12) | 16.3 | 0.49 | 3.1% | 36.1, 36.1 |
  | no reference 4k | 68 (12) | 14.8 | 0.58 | 2.0% | 27.1, 26.8 |
  | no reference 8k / 10k | 86 / 94 (6) | 15.6 | 0.56 | 2.7-2.8% | 32.8-34.3 |
  | velocity 2k | 49 (3) | 6.5 | 0.70 | 0.1% | 20.0, 21.2 |

  (The earlier run's 2k and 6k copies came down corrupt and were skipped.) Typical
  attention is healthy and steady: rows' top score ~16, entropy ~0.5, 2-3% of rows
  near one-hot. What grows is the tail -- one layer per run reaching 70-177, scores
  that put all of a row on one key -- and the q and k weights, +64% from 2k to 10k,
  with nothing bounding them. That is the attention-logit growth QK-norm removes
  (Dehghani et al. 2023, Wortsman et al. 2023; SD3 and Flux use it). But checkpoints
  2,000 steps apart can't tie it to a spike's timing, and the velocity run spiked with
  scores half as large at its last checkpoint. **Suggestive, not proven.** The test is to
  train with it: the same run, same seed, with QK-norm, and see whether the spikes at
  ~2.8k and ~6.3k go.
- Commit: this one.

### 46. What the attention scores are: copy heads, not collapse (2026-11-30)

Every layer and head of the key-free styles models (F45), recorded on 2 real clips at
t = 0.1 / 0.5 / 0.9 with the raw weights: score percentiles, each row's top score and
its margin over the second, the top weight after softmax, the effective number of keys
(exp entropy), the share of a head's attention on its single most-attended key, q and k
lengths, and three attention rows per head drawn over the frames. Reference run at
2k-10k, the earlier run at 2k-10k, velocity at 2k.

- **Two kinds of layer.** Most spread wide: a typical row's top weight 0.05-0.15,
  attention over 30-230 keys. Two layers per run are sharp *copy* layers -- layers 5 and
  7 with a reference (top weight 0.45-0.54, ~5 keys, 10-19% of rows over 90% on one
  key; heads 6 and 7 of layer 7 one-hot in 50-60% of rows), layers 6 and 7 without.
  Drawn on the frames, a layer-7 head's query on the hero's column puts 98% on the same
  spot one tubelet-frame back: look where this was a moment ago. The diffuse layers
  spread along structure (a layer-2 head reads the whole platform row in every frame).
- **The extreme scores are one such head at heavy noise.** Layer 12 head 8 in the
  reference run: largest score 106 / **177** / 120 / 70 / 73 at 2k / 4k / 6k / 8k / 10k,
  every time at t = 0.1 (at t = 0.9: 58 / 81 / 68 / 56 / 56), every time a query and a
  key at the *same row and column*, in the same or the neighbouring tubelet-frame. At 4k
  a quarter of its rows at t = 0.1 were one-hot. With the frame mostly noise, it locks
  hard onto "the same patch next door" -- a positional copy, not a pathology. It peaked
  after the first spike (~2.8k), was still high just before the second (~6.3k) and
  relaxed in the cooldown; the earlier run's extreme (94 by 10k) is its layer-6 copy
  head, the same pattern, still growing.
- **No sinks, no collapse.** No key takes more than 14% of any head's attention; the
  typical row's top score sits at 6-29 by layer and stays put from 2k to 10k; entropy
  per layer is steady. The most-attended key in most layers is a reference token -- in
  layer 12 the reference gets 12% of all attention against ~6% for a frame.
- **What does change between checkpoints:** the sharp layers sharpen (layer 5's rows
  over 90%: 1.3% -> 10.7%; its keys per row 27 -> 5), layer 12 gets more selective
  (keys per row 126 -> 30, its typical top score 10 -> 23), and the q and k lengths grow
  in those layers. The diffuse layers barely move.
- **For the spikes:** the one place scores run away is a copy head on near-noise input,
  and it ran away *after* a spike, not before one. Checkpoints 2,000 steps apart can't
  see a spike's moment, so this doesn't rule out logit growth, but nothing here looks
  like the entropy collapse QK-norm prevents. The velocity model, which spiked too, had
  no sharp layers at all at 2k (0.1% one-hot rows). If the spikes need explaining, the
  next measurement is the scores logged every few hundred steps across one, not more
  checkpoints. Charts: `artifacts/attn/` (not committed). Commit: this one.

### 47. The reference model takes its world from the reference (2026-11-30)

The stage-1 reference model (F45, key-free, bidirectional, EMA at 10k) generated 6
clips from 50-step noise, each three ways with the same noise: its own reference, the
reference of another world (rolled by one), and a blank one (every pixel index 0).
Which world a clip follows is scored by the L1 distance between colour histograms of
its 32 frames and of the real clips (0 = identical, 2 = disjoint):

| reference given | to the clip's own world | to the reference's world |
|---|---|---|
| its own | **0.25** | (other world) 1.15 |
| another world's | 1.12 | **0.27** |
| blank | 1.38 | -- |

- **Swap the reference and the clip becomes the reference's world**, as closely as with
  its own. The sky, palette, ground textures, sun or moon and the HUD's lives icons
  come from the reference; the layout (terrain shape, where things are) comes from the
  noise, so it draws a new scene in that world, not the reference's moment. In one of
  the zoomed cases the hero is the reference world's (red cap); in others it is half
  drawn. A blank reference gives a black world, often with GAME OVER -- the one thing
  drawn on black in every style.
- **Attention to the reference per layer** (frame tokens, on real clips noised to t;
  uniform would be 96 / 1632 = 5.9%): layers 2 and 4 read it at 13-30% at every noise
  level, and nearly as much when it is another world's -- they load the look whatever
  it is. Layers 9-12 read it mostly when the frames are nearly clean (t = 0.9: 11, 36,
  21, 37%) and far less when it is another world's (8, 16, 17, 21%): matching what the
  frame shows against the reference, a content lookup. The copy-from-the-last-frame
  layers (5, 7) ignore it (< 1%).
- **Where it lands**, averaged over all frame tokens: spread over the whole reference,
  heaviest on the ground in layer 12. An average over every token is mostly
  background, so it can't show whether sprites are copied; that needs the attention of
  sprite tokens alone.
- Lesson: one clean frame decides the world, and the model reads it in two ways --
  early layers take the look regardless, late layers look things up when they match.
  Scripts: `ref_swap.py` (session scratchpad); charts in `artifacts/attn/`. Commit:
  this one.

### 48. Sprite tokens look up the reference by position, not by what the sprite looks like (2026-11-30)

24 real styles clips recorded with the engine's own sprite boxes (hero, soldiers,
bunkers) in every frame and in the reference (another moment of the same level, as in
training), run through the stage-1 reference model noised to t. For each kind of
sprite: of the attention that sprite's frame tokens give the reference, the share
landing on the reference's tokens of the same kind, over the share those tokens would
get by chance -- the lift (1 = no preference). References with the sprite: hero 18,
enemy 6, bunker 13.

- **As is, sprites look strongly at the same kind of sprite.** Mean over heads at
  t = 0.9: hero 12.5x in layer 5 and 9.2x in layer 7 (best head 22x); enemies 12x in
  layer 5 (best head 27x); bunkers 14.6x in layer 5 and 12.2x in layer 10 (best 40x).
- **Shift the reference 3 patches (24 px) right, sprites and all, and it mostly
  goes.** Hero: 0.0-0.2x in layers 5-7 -- below chance: attention stays on the spot
  where the hero was, now sky. Enemies and bunkers keep 2-6x in some layers, about what
  their shared rows (on the ground, the hero's height) give a lookup that matches rows
  alone. The maps show it directly: hero and bunker tokens attend where the sprite used
  to be, not where it went.
- **So the lift is position.** It works as a copy because the camera holds the hero
  in one column and sprites stand on the ground at the same few rows, so "the same
  place in the reference" usually has the same kind of thing. That reads the world's
  look (F47) but won't find a sprite that is somewhere else.
- Caveat: the shifted reference wraps 3 columns around its edge, a little outside what
  the model was trained on; the hero collapsing to zero exactly where it used to be is
  still the cleaner signal than any drop in overall attention would be.
- Next, to make it copy by content: shift the reference by random amounts in training
  (whole patches at first) so "the same place" stops working and only "what it looks
  like" does; and/or leave some of each head's dimensions out of RoPE so a lookup can
  match content at any offset. Scripts: `sprite_attn.py` (session scratchpad).
  Commit: this one.

### 49. The reference curriculum, keys and all: 64/56/67, the hero kept twice as long (2026-11-30)

The F43 curriculum repeated with the reference frame (F45's design), each stage exactly
as before: `gunner-ref-continue-dit512x12` (causal, clean prefixes on half the clips, no
keys, 5e-4, 10k steps, from stage 1's pre-cooldown copy) and `gunner-ref-keys-dit512x12`
(4 buttons, 5e-4, 15k steps, from stage 2's pre-cooldown copy). H100s, ~330 clips/s for
stage 2 and ~220 for stage 3 (the same H100 model, about 60% of the TFLOPS -- a slower
instance, not the code); ~$10 for the three stages.

- **Validation, EMA, against the same stage without the reference:** continuation
  0.297 / 0.362 at 500, 0.240 / 0.291 at 2k, 0.190 / 0.236 at 5k (already below the old
  stage's cooled final 0.191), final **0.149 / 0.191** (rollout 0.140 / 0.181); keys
  0.160 / 0.204 at 500, 0.133 / 0.176 at 5k (below the old final 0.135), final
  **0.1038 / 0.1353** (rollout **0.0955 / 0.1248**): 20-26% lower at every reading.
- **Benchmarks** (EMA, 4 steps; the reference is the prompt's first frame):

  | of 160 | earlier keyed model (F43) | 2nd warm-up control (F44) | **reference** |
  |---|---|---|---|
  | seen styles | 50 | 50 | **64** (run 16/16, wall 16, jump **12**, shoot 0) |
  | held-out styles | 49 | 54 | **56** (run 12/14, wall 16, jump **11**, shoot 0) |
  | jungle | 64 | 64 | **67** (jump 14, death 4, shoot 0) |
  | hero drawn right, seen / held out | 63% / 48% | 64% / 51% | **74% / 57%** |

  Jump in new art went from 6 and 4 of 16 to 12 and 11. Shooting is still 0 everywhere.
- **10-second rollouts** (F48's 12 worlds and keys, hero reader): with run+shoot the
  hero is drawn right in **43%** of frames in seen styles (earlier best model 23%), 26%
  held out (5%); with jumps 42% (17%); with nothing pressed 87% (63%). In the last
  second it is still there in 4 of 12 worlds with keys (1 before), 9 of 12 with nothing
  pressed (6). Jumping no longer costs the hero anything.
- **Starting from the picture alone** (the reference, no real frames -- trained, since
  the no-prefix half of every causal clip makes its first tubelet from the reference
  alone): hero 24% with keys, 37% with nothing pressed, and in ~5 of 12 worlds the
  first frames are a GAME OVER banner that then stays. A still picture shown twice
  looks like a game that has ended: the only frozen clips in training are the ~10% kept
  after a GAME OVER, and with nothing else to go on that banner -- drawn the same in
  every style -- is the confident guess. Fixes to try: start from one real tubelet, or
  train some clips from the reference alone without game-overs.
- **Lesson:** one clean picture of the world, kept in view, is worth more than anything
  else tried on this model -- more than a lower rate, twice the width or a second
  warm-up (F44) -- and it shows in play, not just in the loss. It reads the look
  through same-place lookups (F48), which is enough for the hero, whom the camera holds
  in one column. Next: let it look things up by content (F48's random shifts, or the
  `reference_rope` options), and a plan config to run the whole curriculum as one job
  (`configs/plan/styles_ref.yaml`, built this session). Commit: this one.

### 50. The whole curriculum as one plan, with QK-norm: smoother early, worse at walls (2026-12-01)

`gunner-plan-ref-qk-dit512x12`: `plan=styles_ref` (F49's three stages as one job --
key-free to 8k, causal continuation to 16k, keys to 31k; the rate drawn as points: 1e-3,
5e-4 from 8.5k, one cooldown 28k-31k) with `model.qk_norm=true`. H100, ~270 clips/s,
~2 h, ~$8. Cancelled once at step 21,450 when the laptop slept (the launcher awaited
the call with `.remote()`; now it `.spawn()`s), resumed from step 20,000.

- **The plan works.** Each phase switched at its step with the right mask, keys,
  prefix share and monitor; keepsakes `checkpoint_key-free.pt` / `_continuation.pt`;
  the resume landed in the keys phase at the right rate. One launch reproduced the
  three-job curriculum: final EMA validation **0.1065** (rollout 0.0989) against
  0.1038 (0.0955), 3% behind.
- **QK-norm, key-free phase:** 16-24% lower validation than the three-job run through
  step 8k (0.269 against 0.321 at its end), one spike (step ~4,250: train 0.08 -> 0.44,
  grad 1.10) where each earlier run had two. Attention measured at 2k and 4k: largest
  score 23 -> 28 (without: 106 -> 177), rows over 90% on one key ~0% (without: 16-19% in
  layer 7). The spike came with every score under 28, so **the spikes are not
  attention-logit growth**; every run that spiked was at 1e-3, none at 5e-4.
- **Later phases:** level within 1-4% through continuation and keys, its raw validation
  wobbling more (bumps to 0.25-0.29 every couple of thousand steps that the three-job
  run didn't show).
- **Benchmarks** (of 160; three-job reference in brackets): seen styles **57** (64),
  held-out **49** (56), jungle **51** (67). Run and jump hold up (jump 14/16 seen, 15/16
  jungle), but **the wall mechanic broke**: 9/16, 10/16 and 3/16 (16/16 on every set
  before) -- the model keeps scrolling into a wall (+26 px where the engine stops at 0).
  Hero drawn right: 74% / 58% / 84%, the same as before.
- **10-second rollouts with keys** (F48's 12 worlds): hero drawn right 55% seen with
  run+shoot (43% before), 40% with jumps (42%), 75% with nothing pressed (87%), held
  out 16-17% (26/16%); last second: 5, 4 and 8 of 12 worlds (4, 4, 9). About the same.
- **Why walls?** Holding the scene exactly still when the hero is blocked is a copy of
  the last frame, and the sharp "same spot, a frame back" heads that do that (F46) had
  not formed under QK-norm by step 4k -- bounded scores make one-hot attention slow to
  learn. But the plan also dropped the intermediate cooldowns and the keys' 10x rate,
  so this run can't say which change broke walls. To separate them: the same plan
  without QK-norm.
- **Lesson:** QK-norm steadies the high-rate stage without fixing its spikes, and may
  cost the sharp copy attention that exact stillness needs; the cheaper cure for the
  spikes is a lower peak in the key-free phase (5e-4). The plan config earns its keep
  either way: a curriculum is now one command, resumable. Commit: this one.

### 51. A sprite sheet for a reference: ahead before the spike, level after it, sprites untested (2026-12-01)

The reference frame (F45) is one moment of the level, so it shows whatever was on
screen: often no soldier, no bunker, no shot, the hero in one pose. And the model reads
it by position (F48). The idea tested: make the reference a **sprite sheet**, every
sprite of the world in one fixed, patch-aligned layout (`games/gunner/sheet.py`):

- rows 0-15: the HUD as the game draws it (full lives, 6 kills, the world's corner)
  over 12 cells of 8 x 16 -- hero right and left (stand, run0, run1, jump), soldiers
  both ways (two strides);
- rows 16-23: 8 x 8 cells -- bunker whole and hit both ways, rubble, two blasts, both
  shots, the enemy shot;
- rows 24-63: each zone look's scenery -- sky and band, stars, sun, far layers, ground
  two tiles high, a pit, a ledge two tiles up, its props.

**Only the reference changed.** `clip_stream(reference="sheet")` draws exactly the
random numbers `reference_frame` would (`skip_reference`), so training and validation
clips are byte-identical to the frame run's (tested). Run
`gunner-sheet-uncond-dit512x12`: F45's stage 1 config to the letter (styles, key-free,
bidirectional, 512 x 12, data prediction, lr 1e-3 wsd over `steps=10000`, H100, ~310
clips/s) with `stop_at=5000`, so the rate matched the old run's at every step. ~20 min,
~$1.5.

- **Curves** (EMA validation, sheet / frame; same clips, same noise): 2.44 / 2.10 (500),
  1.35 / 1.67, 0.95 / 1.10, 0.80 / 0.95 (2k), **0.60 / 0.69 (2.5k)**; train loss at
  2.5k 0.094 / 0.11. Then both spiked within 50 steps of each other (~2,850) -- the
  sheet run far harder: train 0.094 -> **1.29** (frame: 0.11 -> 0.69), EMA val **6.08**
  (frame: 1.82). 4.91 / 0.75 (3.5k), 2.82 / 0.56 (4k), 1.00 / 0.46, **0.57 / 0.40
  (5k)**. Plot: `artifacts/sheet/losses.png` (not committed).
- **Per level, own scorer** (16 clips, same noise, EMA; t = 0.06 ... 0.94):

  | checkpoint | 0.06 | 0.19 | 0.31 | 0.44 | 0.56 | 0.69 | 0.81 | 0.94 | mean |
  |---|---|---|---|---|---|---|---|---|---|
  | frame 2k | 0.122 | 0.091 | 0.098 | 0.121 | 0.172 | 0.291 | 0.718 | 7.05 | 1.083 |
  | **sheet 2k** | 0.122 | **0.087** | **0.092** | **0.114** | **0.162** | **0.278** | **0.676** | **5.77** | **0.912** |
  | frame 4k | 0.111 | 0.069 | 0.068 | 0.082 | 0.113 | 0.191 | 0.465 | 4.03 | 0.641 |
  | sheet 5k | 0.117 | 0.072 | 0.069 | 0.082 | 0.112 | 0.193 | 0.476 | 4.03 | 0.644 |
  | frame 6k | 0.092 | 0.048 | 0.046 | 0.054 | 0.072 | 0.117 | 0.273 | 2.28 | 0.372 |

  Before the spike the sheet is better at 7 of 8 levels, 4-6% where the picture is
  decided and 18% at the cleanest. After it, the sheet model at 5k is the frame model
  at 4k to within 2% at every level: the spike cost it about 1,000 steps.
- **Which world** (F47's colour-histogram L1 of 12 samples from noise, 50 steps; 0 =
  the same colours): both follow the reference. Own reference, to the clip's world:
  frame 0.23 / 0.28 / 0.25 (2k / 4k / 6k), sheet 0.24 / 0.28 / **0.21** (2k / 4k / 5k).
  Another world's reference, to that world: frame 0.26 / 0.26 / 0.29, sheet 0.22 /
  0.26 / 0.22 (to the clip's own world: 1.73-1.78 for all). The sheet carries
  colours the moment didn't show: a red lava pit appears in a world whose reference
  frame had no pit.
- **The sprites -- the actual question -- can't be read yet.** Template-matching each
  world's hero (8 poses), soldiers and bunkers on palette indices in every generated
  frame: no checkpoint of either run draws one exactly (real clips: the hero in 79% of
  frames); the hero at 75%+ of its pixels in 0-2% of frames for every checkpoint
  (best: frame 6k, 2%). A best match of ~0.3 is what any world's hero scores against
  any frame (swapped worlds score the same), so this is chance. By eye the frame
  model draws a hero-like figure in more samples (copied from the same spot in its
  reference, F48); the sheet model at 5k mostly draws none. Stage 1 at 5k is too
  early for sprite fidelity from noise in either run.
- **Lesson:** a same-everything A/B at 1e-3 is at the mercy of one spike -- both runs
  spiked at the same moment (same batches), and the size of it, not the reference,
  decided the 5k comparison. Compare before the spike (the sheet leads at every
  reading 1k-2.5k, by 13-19%, with the readings' ±30% noise at this rate), or carry
  the run to 10k where F45/F47 measured the frame run. Scripts: `sheet_compare.py`,
  `plot_losses.py` (session scratchpad). Commit: a2b4f2b (the sheet) and this one.

### 52. Colour as RGB instead of 4 bit planes: an option, and a first tiny A/B (2026-12-01)

The question: why encode a palette index as its 4 bits at all? Bits make thresholding
exact for free, but they place colours by their index, not by how they look: GRASS (7)
and GRASS_DARK (8) differ in every plane, so "almost the right green" is as wrong as
"water" in token space. The obvious alternative is the colour itself.

- **Built (`colors=rgb`, `DiTConfig.colors`; default stays `"bits"`):** each pixel is its
  palette colour's R, G, B scaled to -1..1, 3 planes, 384 values a token (512 with
  bits). Decoding goes to the nearest of the 16 palette colours; rollouts snap each
  finished block to the exact tokens of its decoded frame (`tokenizer.snap`), as bits
  snap to +-1. Lossless both ways. The closest palette pair (GRASS_DARK / FOREST) is
  0.36 apart, so a pixel decodes right within 0.18. The default path is byte-identical
  to before (checked against the old tokenizer). Commit 7b3a674.
- **What changes besides the geometry:** the data's scale. RGB values have std
  0.63 / 0.51 / 0.57 per channel against 1.0 for bit planes, so the same t is
  relatively noisier for RGB, and the velocity losses are on different scales (bits
  EMA val 5.83, RGB 1.14 at the end below). **Never compare the losses**; score rollouts.
- **A/B, local and tiny:** explorer, world task, width 128 x 4 (1.4M parameters),
  batch 8, 1,500 steps, lr 1e-3 wsd, MPS, same data stream; only `colors` differs.
  Scored by `explore_eval` (24 classic prompts, 32 frames, 4 steps, against the engine):

  | | bits | rgb |
  |---|---|---|
  | view scrolled the right way | **31.0%** | 25.7% |
  | explorer faces the right way | 0% | 0% |
  | view pixels the prompt showed | 70.2% | **74.8%** |
  | view pixels scrolled in since | 66.6% | **70.7%** |
  | minimap pixels | **77.5%** | 74.2% |

  Both are far too small and short to play (no sprite survives 32 frames), so this is
  a smoke test of the option, not a verdict. **What the frames show is the
  interesting part:** at the end of a rollout the bits model keeps hard-edged things
  (trees, rocks, shorelines) plus scattered wrong-colour speckles; the RGB model
  fades to flat grass with darker smudges, and where it is unsure it blends: water
  into grey into sand, colours that sit *between* the real ones in RGB and land on a
  third palette colour. The higher view-pixel score is mostly that grass is the
  commonest ground, so the mean is a good bet; pixel accuracy rewards blur.
- **Why that is expected:** the model's output is a conditional mean. With bits, the
  mean of "tree or grass" is a per-plane coin flip that thresholds to *one* of a few
  colours, sharp but sometimes wrong. With RGB, the mean of a dark green and a light
  green is a middle green, decoded to whichever palette colour is nearest -- smooth,
  never speckled, but detail averages away. Data prediction makes this worse early:
  `x1_hat` *is* that mean. Sampling with more steps should sharpen RGB more than bits.
- **Lesson:** an encoding is also a choice of what "nearly right" means. RGB makes
  near colours near, which helps where the uncertainty is between similar colours,
  and turns uncertainty between different things into mud. Next: the same A/B at a
  size that plays (`modal_app --overrides "game=explore task=world model=dit256x12
  colors=rgb"` beside F18's `-causal-x`), judged on the benchmark and on isolated-noise
  and "off-sprite" pixels, not plain pixel accuracy. Script: `ab.sh` (session
  scratchpad); frames `artifacts/ab-colors/`. Commit: this one.

### 53. Loss against compute: power laws, a price per FLOP, and what variety costs (2026-12-01)

No new training: every surviving loss curve re-read against FLOPs instead of steps.
Notes page `docs/scaling-notes/`: `scripts/export.py` writes every curve and fit to
`data.js`, and `charts.js` draws them as log-log SVG in the page's colours and fonts
(light and dark). Inputs fetched to `artifacts/hist/` (each run's `history.json` from
the volume) plus saved `train.log`s, the sweep's `sweep-4k-losses.json` and
`docs/assets/losses.js`.

- **Counting.** FLOPs per clip = 3 L (24 n d^2 + 4 n^2 d) (`DiT.flops_per_clip`; adaLN is
  a third of the parameters and ~0 of the FLOPs): 0.175 TFLOP dino 256 x 12, 0.527
  run-and-gun 512 x 12, 0.571 with the reference, 1.05 at 768, 1.75 at 1024. Checked
  against the logged TFLOPS integrated over time: 3.74e17 both ways for the key-free
  reference run. **The whole project is ~22M clips, ~34B tokens, ~8.5e18 FLOPs.**
- **A price per FLOP from what runs cost** (FINDINGS' recorded $ over counted FLOPs, 7
  runs): $5.4-7.4 per 1e18, median **$6.2**, GPU plus CPUs, at 140-260 TFLOPS achieved
  on an H100 (15-25% of dense peak). 8 H100s for a day: ~1.4e20 FLOPs, ~$830, and
  ~3,000 clips/s of data to feed them (60-70 cores of run-and-gun generation).
- **Power laws, flat-rate stretches only** (after 1k steps, before cooldowns, spikes
  dropped), L = a C^-alpha. Training loss / EMA validation: size sweep frontier alpha
  0.19 / 0.35, each size 0.24-0.53 / 0.33-0.85; key-free styles stage 0.52-0.57 /
  0.73-0.80; dino 0.35 / 0.50; explorer 0.34 / 0.43. **No curve has flattened except
  dino's validation**, which bends by 47.5k. In the sweep each bigger model crosses
  below the frontier (256 past 128 at ~1e16, 512 past 256 at ~1e17): bigger won at
  every compute tried. The two losses disagree because they weigh noise levels
  differently (training: the shifted schedule, median t = 0.25; validation: 8 even
  levels, 75-80% the cleanest under data prediction).
- **Loss by look** (world task with keys, 512 x 12, training loss): jungle **0.0102**
  (11,850 steps, flat 3e-4, never cooled) < classic 0.020 < styles + reference 0.028 <
  styles 0.037 (0.035 after a lower rate, a second warm-up or 1024 width) < random looks
  0.108 (4k from scratch). The jungle model's first loss on styles clips was **1.95**.
  Key-free stage likewise: classic 0.033 where styles is ~0.09 at 1.3e17 FLOPs.
- **What matching the jungle would cost.** Fitting L = Linf + a C^-alpha to each styles
  run's flat-rate keys stretch, against its whole lineage's compute, and solving for
  0.0102: best curves (the one-plan run with QK-norm, alpha 0.49; the frontier of all
  flat-rate styles runs) **~1e19 FLOPs, ~$60, 0.6 H100-days, ~270k steps** at Linf = 0;
  $95-205 at Linf = 0.004-0.007; the reference curriculum $104-356; without the
  reference $300-1,650 (alpha 0.36). About 15x the jungle's own 6.7e17.
- **The check that can fail:** the one-plan fit predicts training loss ~0.019 at 3e18
  FLOPs (~80k steps, ~4 h, ~$19). Reading 0.022 or more there means the curve is
  bending toward a floor. A styles floor above 0.0102 is plausible -- ground scrolling
  in from a world seen once is partly unknowable -- and then no compute reaches it.
- **Surprises:** how straight everything is; how cheap the project has been ($60 of
  FLOPs, ~1/20 of Genie's *smallest* model, 2e20); and that the curve with the lowest
  loss (the QK-norm plan, F50) is the one that broke walls -- loss and play diverge.
- **Wrong turn on the way:** the first per-style power-law fits used validation loss,
  whose slopes are steeper (0.73-0.80) and mostly measure nearly clean frames;
  training loss is the better measure of deciding a world, and the one fitted for the
  cost estimate. Curves lost for good: the mixed run, the 256 run past 4k, the first
  styles-continue, the Colab dino runs (console-only logs).
- **Lesson:** count FLOPs, price them from real bills, plot log-log against compute,
  fit only flat-rate stretches, and name a nearer checkpoint that can prove the
  extrapolation wrong. Commit: this one.

### 54. The run-and-gun's key fixes, carried to every game (2026-12-01)

- **What was found.** F37's key fixes went into the run-and-gun's own clip stream
  (`games/gunner/rollout.py`) and nowhere else. The mixed stream (`games/mixed.py`),
  which makes every other game's clips, still held all 20 controller keys, buttons too,
  for ~6 frames; changed them on any frame; and never let go of the buttons held in the
  unrecorded lead-in. The six arcade games still had the old rule: a held button acted
  again after a timer the frame doesn't show -- Sky Raid fired every 4-9 frames (A every
  12-27), Glide flapped every 5, Cavern fired every 8 and turned every 3-6, Dungeon
  fired every 8-15, and Ascent jumped again on landing. Even the run-and-gun *inside
  the mix* got held random keys, so 74% of its B frames there did nothing. No model was
  hurt: every run since F37 was run-and-gun only; the last mixed model is F25's.
- **What changed, in every game.**
  - *Buttons act on the press* (`ArcadeGame.pressed`, against `last_key`): a shot, a
    flap, a jump, a turn happen on the frame the button goes down. No cooldowns: Sky
    Raid keeps its 6-shot limit, Dungeon its 3, Cavern now has 3 (it had none, only the
    timer); all are on screen. Held controls that steer -- the d-pad walking or flying,
    Cavern's thrust, Glide's dive, Dungeon's strafe -- still act every frame. The theme
    fields `cooldown` (Sky Raid, Dungeon) and `turn_wait` (Cavern) are gone; their draws
    went with them, so random Sky Raid, Cavern and Dungeon worlds look different for
    the same seed (classic looks are unchanged).
  - *Random keys tap the buttons* (`controller.random_keys`): the d-pad held, A tapped
    every ~16 frames, B every ~8, each down 1-2 tubelets (`controller.taps`, the
    run-and-gun's own code moved; its stream is byte-identical, checked by hash).
  - *Bots tap* (`controller.Trigger`: at most every 6 game frames, the gunner bot's
    rule); Cavern's bot taps its turns. Glide's and Ascent's let go on their own (after
    a flap or jump they stop asking).
  - *Keys once per tubelet* (`controller.decides`, `key_frames=2`) in the mixed stream
    and the explorer's own (`games/explore/rollout.py`), and recording lets go of the
    lead-in's buttons (`release_buttons`, on `ArcadeGame` and now `GunnerGame` too).
- **A trap in the explorer bot.** Asked once a tubelet, it held its key through a step
  and on into the tubelet's second frame. A step is an even number of frames, so once a
  step ended on a second frame they all did, and every held key started a step the plan
  never asked for -- the bot walked straight until something stopped it. It now lets go
  on a step's last frame: one pause realigns it. Bot-only clips, 600 over 150 maps:
  26.3 -> 25.4 tiles explored and 1.01 -> 0.98 treasure a clip, same speed (313 clips/s).
- **Measured** (`python -m games.coverage --clips 1000`, old code against new; "before"
  is shots per frame B was held, "after" per press, as F36-F37 measured it):

  | game (in the mix) | B fires, before | after | clips with a dud B, before | after | shots a clip |
  |---|---|---|---|---|---|
  | run-and-gun | 26% | **89%** | 51% | 18% | 1.21 -> 1.63 |
  | Sky Raid | 20% | **84%** | 86% | 37% | 2.45 -> 3.19 |
  | Cavern | 34% | **92%** | 69% | 14% | 1.39 -> 1.61 |
  | Dungeon | 12% | **66%** | 76% | 40% | 1.13 -> 1.36 |

  Glide flaps 1.45 -> 1.94 a clip; deaths, kills, lanes, pillars and rooms within a
  few points of before. Dungeon's remaining duds are three shots already out (its shots
  are slow, 2.5-4 px a frame) or a room sliding in -- both on screen. Mixed clips of all
  eight games: 91 -> 94 clips/s per core.
- **Tests:** in every arcade game, holding A or B for 30 frames gives exactly the frames
  of one press then nothing (and, where the button does anything, different frames from
  no press); tapping fires again; `release_buttons` makes the next key a press; bots
  never hold fire into the next frame; every game's mixed clips hold keys for whole
  tubelets and replay exactly on a copy of the game, bot and random keys alike.
- **What it breaks:** mixed and explorer validation losses before and after are not
  comparable (different clips). The run-and-gun's own stream and benchmarks, dino and
  every frozen benchmark are untouched (benchmarks exist only for the run-and-gun and
  the explorer, and the explorer's walks don't depend on the clip stream).
- **Lesson:** a fix found in one game is a rule for all of them. Write it where every
  game inherits it (the base class, the shared controller, the one recorder), then
  check each game against it -- the mix had been quietly recording the old data for
  two days. Commit: this one.

### 55. Profiling the 31k plan run from its logs, and a profiler in the training loop (2026-12-01)

`gunner-plan-ref-qk-dit512x12` (F50) read back from its `history.json`: every 50 steps
a wall-clock time and a training-only clips/s (the trainer stops its stopwatch for
validation, samples and saves), so their difference is the overhead.

- **Billed ~2.2 h (~$10 at list price; F50 said ~$8).** Steady training ~2.0 h (90%);
  1,450 steps redone after the laptop-sleep cancellation, 5.7 min (4%); validation every
  500 steps (~2 s each) and checkpoints/GIFs every 2,000 (~3.6 s), 3.9 min (3%); the
  start, two phase switches and the resume ~48 s each (recompiling, rebuilding the
  loader), ~3.5 min (3%). The 77 minutes between cancellation and resume had no
  container and cost nothing. **The bill is the steady speed.**
- **Steady speed 273 clips/s = 156 TFLOPS = 16% of the H100's dense peak**, flat across
  the phases (271 / 273 / 275), p10-p90 256-299. The same 31k steps at the jungle run's
  26% would take 1.2 h.
- **"GPU busy" is useless as a signal.** It is sampled right after the log line waits
  for the GPU, so it read 0% in 34 of 610 windows and under 90% in 101 -- and those
  windows ran at 268 clips/s against 274. It looks like data stalls and isn't.
- **Not data-bound, though that was the first guess** (and what the compute-budget page
  said at first). **Wrong -- F56 measured it: data-bound, 55-66% of the time waiting.** Per laptop core: styles 89 clips/s, styles + reference frame 54, +
  sprite sheet 79, jungle 90; with 11 workers every stream can make ~590-980, far above
  any run. The decisive pair: the sprite-sheet run (34 frames, cheap data) did 309,
  the reference run (34 frames, expensive data) 322. For the sheet run to be data-bound
  Modal's cores would need to be 2.8x slower than the laptop's, and then the styles runs
  couldn't have reached 494.
- **What the logs can't say.** The reference runs are 25-35% slower than plain ones of the
  same width for 6% more FLOPs; on the laptop (MPS, eager) the reference costs 10%, in
  line with its tokens, so whatever it is happens compiled on the H100 -- the attention
  kernel at 1,632 tokens, recompiles, QK-norm (322 without it, 273 with, not isolated),
  or the host. Runs of one shape also vary a lot (styles 395-494, reference 221-336, all
  11 workers and compiled). That needs a kernel trace of the real step.
- **So the profiler now lives in the training loop** (`TrainConfig.profile`, off by
  default): `profile.at=300` runs `torch.profiler` over the real loop's next 5 steps
  (loader, compiled model, optimizer, EMA) and writes a gzipped Chrome trace for Perfetto
  and an ops table into the run folder's `profile/`, steps named `train step N`. Every
  log line now carries `data_wait_pct`, the share of time spent in `next(batches)` -- the
  direct answer to "data-bound?". `modal_bench.py --trace`, a separate uncompiled copy of
  the step on 1-bit frames with no keys, is removed: an ad-hoc copy of the loop measures
  the copy.
- **Lessons:** the billed time is the steady speed, not evaluation; a utilisation gauge
  sampled at a sync point measures the sync; one natural experiment in old logs (sheet
  vs frame reference) beat a plausible story; profile the loop you run, not a copy.
  Commit: this one.

### 56. The profiler on the real loop: the 31k run was data-bound after all (2026-12-01)

Two 65-step runs on an H100 (12 CPUs, 11 workers, compiled) of the plan's last stage --
styles, causal, keys, QK-norm, `context_prob` 0.5 -- with and without the reference frame,
`profile.at=60` (F55's profiler), validation, samples and checkpoints off. ~3 min and
~$0.25 each (the first reference launch never spawned and cost nothing).

- **The data wait settles it.** While the loader drained the batches its workers made
  during compiling (steps 10-30), the reference model ran **442-446 clips/s = 253 TFLOPS
  (26% MFU)**, data wait 0%. From step 40 on: **226-229 clips/s, data wait 54-66%**. The
  GPU sat idle more than half the time. Without the reference: 511-513, then 288-313
  with data wait 36-59%. The 31k run's 273 clips/s was the workers' ceiling, not the model.
- **F55's reasoning was wrong** because laptop per-core rates don't transfer: 11 Modal
  workers made ~228 reference clips/s (~21 a worker, against 54 on a laptop core) and
  ~300 plain ones (~27 against 89). The "decisive" sheet-vs-frame pair compared two
  data-bound runs. A plausible chain of inference from logs lost to one direct reading.
- **What the GPU does with a step** (5 recorded steps, kernel time by family):

  | | no reference | reference |
  |---|---|---|
  | GPU time a step | 133 ms (481 clips/s) | 155 ms (413 clips/s) |
  | GPU busy within the recorded steps | 99% | 99% |
  | attention (cuDNN flash SDPA, sm90) | 37% | **42%** |
  | compiled elementwise (Triton) | 32% | 29% |
  | matmuls (GEMM) | 25% | 23% |
  | optimizer + EMA, copies, the rest | 6% | 6% |

- **The reference costs 16.5% on the GPU for 8% more FLOPs, and attention is most of it:**
  326 against 244 ms over the window (+34%, for +13% token pairs); the backward kernel
  2.9 -> 4.0 ms a call. 1,632 tokens is 25.5 of cuDNN's 64-token tiles (1,536 is exactly
  24), a likely cause, not tested. The attention kernel is cuDNN's flash SDPA, not a slow
  fallback, but it computes the masked half of the block-causal pairs and discards it.
- **What it's worth.** Fed, the 31k run would have gone at ~410-440 clips/s instead of
  273: ~1.3 h instead of 2.0 h, ~$3.5 of its ~$10. In order: (1) feed it -- more CPU
  cores (12 more cost ~$0.56/h against the H100's ~$3.95) or cheaper clips (a reference
  frame replays the level from its start for 0-900 bot frames); (2) attention, 42% of
  the GPU's time -- FlexAttention can skip the masked blocks, and padding to a tile
  multiple is cheap to test; (3) the elementwise share, 29%.
- **Lesson:** measure the thing directly before reasoning about it. The data-wait column
  answered in 60 steps what a day of logs and per-core benchmarks got backwards.
  Profiles: `artifacts/profile/{ref,noref}/` locally, `runs/profile-keys-*` on the
  volume. Commit: this one.

### 57. Faster attention, and what each shape costs on an H100 (2026-12-01)

**Two exact replacements for the masked attention** (`DiTConfig.attention_kernel`, a
speed setting excluded from the resume check): `"flex"` -- FlexAttention with the
block-causal mask as a rule (query block >= key block), skipping the masked tiles --
and `"chunked"` -- one unmasked SDPA call per tubelet-frame (its queries against the
keys up to it), so each can take a fast kernel. `"sdpa"` stays the default. Tested
equal to SDPA on a randomised network, with and without the reference: outputs for all
three, gradients for chunked (FlexAttention has no CPU backward). On the GPU, 150 steps
from the same seed and synthetic batches ended at loss 1.5908 with sdpa and 1.5908 with
flex. (The first version of that test compared zeros: adaLN-Zero makes an untrained
DiT output exactly 0. The weights are randomised now.)

**Measured GPU-only**: `modal_bench.py --synthetic` trains on random clips from a pool
(`tiny_world_model.synthetic`), so data wait read 0% throughout; `--variants` takes any
override sets. 150 steps a variant, the last 50 timed, compiled, batch 64, styles world
task with keys and QK-norm, H100 80GB. Baseline sdpa rates are from F56's H100 runs while
fed (steps 20-30); the first sweep's sdpa/flex/chunked rows came from an H200 (Modal
served one for an "H100" request) and agree in ratio.

| variant | tokens | clips/s | frames/s | TFLOPS | MFU | vs today |
|---|---|---|---|---|---|---|
| today: 32 frames, 2x8x8, 512 wide, sdpa | 1,536 | ~512 | 16.4k | 270 | 27% | -- |
| same, **flex** | 1,536 | **564** | 18.0k | 297 | 30% | **+10%** |
| with reference, sdpa (F56) | 1,632 | ~444 | 14.2k | 253 | 26% | -- |
| with reference, **flex** | 1,632 | **495** | 15.8k | 283 | 29% | **+11%** |
| 16 frames, flex | 768 | 1,174 | 18.8k | 258 | 26% | +4% a frame |
| 1x8x8 tubelets (per-frame causal), flex, batch 32 | 3,072 | 244 | 7.8k | 341 | 34% | -57% (sdpa: 173) |
| 4x8x8 tubelets, flex | 768 | 1,144 | 36.6k | 254 | 26% | **2.0x** |
| 2x8x16 patches, flex | 768 | 1,124 | 36.0k | 250 | 25% | **2.0x** |
| 2x16x16 patches, flex | 384 | 1,973 | 63.1k | 203 | 21% | **3.5x** |
| 2x16x16 patches, 1024 wide (234M), flex | 384 | 877 | 28.1k | 333 | 34% | **1.6x**, 4x the params |
| 768 wide (130M), flex / sdpa | 1,536 | 339 / 296 | 10.8k | 356 / 311 | 36% / 31% | 0.6x, 2.2x the params |

- **FlexAttention is a free 10-16%** at today's shapes, and 41% on the 3,072-token
  per-frame layout, where attention is a bigger share. Chunked gained 6% with the
  reference and nothing without: ~16 small calls a layer don't fill the GPU.
- **Speed follows FLOPs per clip.** Every shape lands at 21-36% MFU, so clips/s is
  roughly the H100's ~250-350 TFLOPS divided by FLOPs per clip. Fewer tokens is the big
  lever: halving them (4-frame tubelets, or 8x16 patches) doubles throughput; 16x16
  patches make it 3.5x. MFU rises with width (512: 25-30%, 768: 36%, 1024:
  34%) and falls with very few tokens (384 at 512 wide: 21%).
- **A shorter window saves nothing per frame**: 16 frames trained 4% more frames a
  second than 32. At 1,536 tokens attention is too small a share for its n^2 to matter
  much, so keep the long window (it is the model's memory).
- **What the numbers don't say: quality.** Fewer, bigger tokens are faster and may be
  worse. Bigger temporal tubelets also slow play: a 4-frame block is a key's effect every
  133 ms instead of 67. Bigger *spatial* patches don't touch latency -- the candidate is
  2x16x16 (or 2x8x16) with a wider model, compared at equal dollars on validation loss
  (pixel MSE, the same quantity whatever the patching) and the benchmark.
- **Benchmark bugs found on the way:** after ~7 variants in one container dynamo hit its
  recompile limit (8) and silently ran the rest eager (35-160 clips/s, numbers that look
  real); `time_variants` now calls `torch._dynamo.reset()` per variant. An out-of-memory
  variant aborted the sweep; errors are now recorded per variant, and a variant may set
  its own `batch_size`.
- Cost: two sweeps of 13 and 12 variants, ~25 min each, ~$4. Commit: this one.

### 58. Bigger patches at equal GPU time: today's shape wins, and is the best jungle model yet (2026-12-01)

F57 said bigger spatial patches train 1.2-1.5x more clips a second at widths that
keep the parameter count up. This tested whether that buys quality at equal cost.

- **Setup.** Three jungle runs from scratch, one recipe: `game=gunner task=world`
  (causal, `context_prob` 0.5, random keys 0.5, 4 buttons), QK-norm, flex attention,
  compiled, batch 64, lr 1e-3 wsd, an H100 with 40 CPUs and 38 data workers each (data
  wait 0% throughout, at every shape). Steps were set for 30 GPU-minutes each from a
  fed timing on one card (H200, synthetic clips): 609 / 711 / 933 clips/s, so

  | run | patch | width | params | steps |
  |---|---|---|---|---|
  | `jungle-shape-2x8x8-d512` | 2x8x8 (1,536 tokens) | 512 x 12 | 58M | 17,000 |
  | `jungle-shape-2x8x16-d768` | 2x8x16 (768) | 768 x 12 | 130M | 20,000 |
  | `jungle-shape-2x16x16-d1024` | 2x16x16 (384) | 1024 x 12 | 234M | 26,000 |

- **Both bigger-patch runs diverged; today's shape never did.** 2x8x16 at 1e-3 went NaN
  at step 5,900; 2x16x16 at 1e-3 at 4,550 (grad norm 0.03 -> 0.18 over 200 steps, val
  1.77, then NaN). Rerun from scratch at 5e-4 (`...-d1024-lr5e-4`, the 1/width rule),
  it still went at 8,000: grad max 0.17 -> 0.31 -> 14.9 in 100 steps. The 512-wide run
  had a spike too (val 0.74 at step 6,500) and recovered. Whether fp16 autocast (on
  for every CUDA run) turns a spike into NaN at the wider tokens -- 1,024 and 2,048
  values in, 2,048-wide outputs -- or the optimizer alone does, is not isolated. The
  diverged runs trained 7, 5 and 12 minutes before stopping themselves (`optim.nan_patience`).
- **Before diverging they were already well behind at equal GPU time** (raw validation
  loss, the same clips and noise for every shape -- it is per pixel, whatever the patch):

  | GPU minutes | 2x8x8, 512 | 2x8x16, 768 | 2x16x16, 1024 (5e-4) |
  |---|---|---|---|
  | ~4.6 | 0.260 | 0.279 (3.9 min) | 0.298 |
  | ~5.4-6.4 | 0.151 (6.4) | 0.223 (5.4) | 0.247 (6.0) |
  | ~10 | **0.092** | -- | 0.219 (flat since 8.6 min) |

  Per step the gap is larger still (at step 4,000, EMA: 0.132 / 0.198 / 0.286). The
  2x16x16 model plateaued at ~0.21-0.22 from step 6,500 to 7,500 while the 512-wide
  one fell from 0.09 to 0.07. A 2x16x16 token is 2,048 numbers (two frames of a 16 x 16
  colour patch), decoded by one linear layer from a 1,024-wide vector; the details the
  game turns on -- a 1-3 px shot, a kill pixel, a muzzle flash -- have to survive that.
  2x8x16 was closer and died too soon to call; 2x16x16 is clearly worse per dollar.
- **The 512-wide run is the best jungle model so far** (EMA, step 17,000, 4 Euler steps):
  val 0.0202 (rollout 0.0167), against 0.026 for the shipped jungle model on the same
  validation clips (the run-and-gun's stream is unchanged since it trained, F54), and
  **90/160** on `benchmarks/gunner-jungle` against **81/160**:

  | of 16 | run R | run L | wall | jump | shoot | rapid fire | kill | death | GAME OVER | enemy fires |
  |---|---|---|---|---|---|---|---|---|---|---|
  | shipped (F40) | 16 | 16 | 5 | 16 | 15 | 10 | 0 | 2 | 0 | 1 |
  | `jungle-shape-2x8x8-d512` | 16 | 16 | 2 | 16 | 14 | **14** | 1 | **6** | **3** | 2 |

  Hero drawn right in 95% of frames, 6 phantom events in controls. From scratch, in one
  run of 30 GPU-minutes; the shipped model was a fine-tune chain. Deaths and GAME OVER
  start to appear; walls got worse (2/16), kills and enemy fire are still missing.
- **Cost:** the four runs' apps lived 48 / 24 / 11 / 17 min (H100 + 40 CPUs, ~$6/h
  at list price, ~$10 together) plus ~$0.5 for the timing. Each app spent ~11 min
  before its first step (queueing, image, workers, compile).
- **Lessons.** Faster per clip is not faster to a given loss: the shape that trained
  half as many clips won by 2x at equal time. Keep 2x8x8 at 512 and spend speed-ups
  on steps, not on bigger tokens. And a wider model is not automatically stable at
  the rate that suited a narrower one, even with QK-norm -- a 1,500-step lr probe
  would not have seen spikes that come at step 4,500-8,000. Untested: the same
  comparison in bf16, or with patch-size-aware input/output layers (a small conv
  stem, or per-frame decoding), which is where a bigger patch would have to win.
  Commit: this one.

### 59. The 90/160 jungle model goes in the browser (2026-12-01)

**What we did.** Exported `jungle-shape-2x8x8-d512` (F58; EMA, step 17,000) with
`python -m tiny_world_model.web CKPT docs/gunner/model`, replacing the 81/160 model
from F42. Same size (58.16M parameters, 512 x 12, 8 heads), so the same two weight
files (89.6 + 26.7 MB) and the same page; only the graph changed, which now carries
QK-norm (two RMSNorms a block, before RoPE). `prompts.bin` came out byte-identical:
the prompts are the jungle's, seeded, and the look is read from the checkpoint.

**What we measured.**
- `OnnxStream` (the page's loop in Python, the export's float16 weights) against
  `Stream` on the same float16-rounded model, 2 prompts x 10 blocks, 4 Euler steps,
  keys R / RJ / RS: **20/20 tubelet-frames identical**. The QK-norm path in `web.py`
  had only been tested on a toy model before.
- In the app's Chromium on an M-series Mac, WebGPU: 144-150 ms per 2-frame block,
  13 fps on screen (F42's model read ~190 ms; same size, so the difference is the
  machine's state, not the model). Run, fire and jump answer their keys; a jump onto
  a ledge lands and stays on it.

**Surprise.** None in the export. Once, right after starting, the hero was drawn
near the top of the sky and blinking -- the model's idea of a respawn; the engine
puts you back where you last stood. Not measured how often.

**Lesson.** A same-shape model swaps into the browser with one command and one check
(`OnnxStream` vs `Stream`); the check is what makes a new graph op (QK-norm here) safe
to ship. Commit: this one.

### 60. A dungeon model in one look; 1e-3 diverges, 5e-4 doesn't (2026-12-01)

**What we did.** The first world model of a controller game other than the explorer and
the run-and-gun: the dungeon in its classic look only (stone walls, sand floor, the
classic cast; rooms and monsters from the seed), as the jungle was one biome. The
controller games' clips were always drawn in random looks, so `game_clips`,
`mixed_stream`, `interleaved` and `MixedClips` now take `look` (default "random": the
stream is unchanged) and `configs/game/mix.yaml` passes `data.look` to both. The recipe
is F58's best jungle run: 512 x 12, 2x8x8, QK-norm, flex, compiled, batch 64, from
scratch, 17,000 steps, an H100 with 40 CPUs and 38 data workers (dungeon clips ~110/s a
core; data wait 0%, 564 clips/s, ~297 TFLOPS), 20 controller keys. The run is saved
as `configs/experiment/dungeon_classic.yaml` (a new group: whole runs by name).

**What we measured.**
- **At lr 1e-3 it diverged.** Validation fell to 0.151 (EMA 0.139) by step 2,000, then
  training loss jumped 0.02 -> 0.24 at ~2,250, recovered partly, spiked again near
  3,750 and went NaN at 5,550 (`Diverged` stopped it; ~$3 with start-up). The jungle
  run at the same rate also spiked twice (EMA val 2.4 and 0.67) and happened to recover.
- **Rewound to its step-2,000 checkpoint and on at 5e-4, it never spiked again**:
  EMA val 0.100 at 3,000, 0.039 at 12,000, and at 17,000 **val 0.0238 (EMA 0.0245),
  rollout 0.0218**. Its first 2,000 steps are at 1e-3; the experiment file gives 5e-4
  from the start. Cost of the kept run ~$4.5.
- **Loss against compute** (0.527 TFLOP a clip, as the jungle's): a straight line on
  log-log axes over the flat stretch, alpha 0.74 on EMA validation (the jungle 0.89,
  spikes left out) and 0.44 on training loss (0.49). Neither has bent. Each game's loss
  is its own, so only the slopes compare.
- **The cooldown bought less:** the final EMA val sits 22% under the flat-rate fit
  carried to the end (0.0245 vs 0.0314); the jungle's sat 38% under (0.0202 vs 0.0325).
  A cooldown from 5e-4 has less high-rate noise to settle than one from 1e-3 -- the
  "one cooldown is all there is" lesson (dino, CLAUDE.md) from the other side.
- **Rollouts (the monitor's 8 real prompts, 4 Euler steps, real beside model):** every
  frame clean and in the classic look, lives and tally drawn, the hero walking with the
  keys. Rooms the prompt never showed are invented (plausible walls and blocks, not the
  real ones). In 2 of 8 the model goes through a doorway the real game didn't, or loses
  the hero where the real one was hit. Not scored: the dungeon has no mechanics
  benchmark yet, so this is by eye.

**Surprise.** That 512 x 12 at 1e-3 is on a knife edge: the same network and rate that
made the best jungle model diverged on a simpler-looking game. Two runs, two sets of
spikes at 1e-3; one run, none at 5e-4.

**Lesson.** For 512 x 12, use 5e-4 (or measure the rate per game): a run that survives
its spikes still pays for them in steps, and one that doesn't costs its whole start-up.
Keep the numbered checkpoints -- the step-2,000 copy saved ~4 minutes and the run.
Next: a dungeon benchmark (walk, doorway, shoot, kill, gem, hit), and the
equal-FLOP size sweep before any longer run. Commit: this one.

### 61. A dungeon benchmark, and what the dungeon model gets right (2026-12-01)

**What we did.** The run-and-gun's and the explorer's mechanics benchmark (F32-F33) for
the dungeon, on the shared core `games/bench.py`: `games/dungeon_bench.py` and the set
`benchmarks/dungeon-classic`, 13 mechanics x 16 scenarios, built in 49 s. Each scenario
is 8 real frames of the bot, keys changing once per tubelet as in training, then a plan
and a control of 24 or 32 frames; it's kept only if the engine shows the mechanic with
the plan and not the control, and the readers can see it.

| mechanic | plan | control | passes if |
|---|---|---|---|
| walk up/down/left/right | hold it | nothing | moved as far as the engine (25%, 4 px), facing that way |
| wall stops you | toward a wall or block | nothing | turned, didn't move (2 px) |
| strafe (A held) | A + d-pad | the d-pad alone | moved, kept the facing; control turned |
| doorway | toward an open doorway | nothing | the room slides the same way within 2 frames |
| shoot | tap B | nothing | a shot leaves within 1 frame |
| kill / gem | fire / walk | no B / nothing | the tally gains a pixel within 3 / 2 frames |
| hit / GAME OVER | walk / stand | the other | a life lost / the banner within 3 frames |
| come back: same room | through a doorway and back | nothing | 2 slides, the room 90%+ the engine's |

**Readers.** The hero by its four sprites, tried only where the hero's own colour votes
for a position (0.3 ms a frame, both readers); a slide by the 8 px shift that lines a
frame up with the one before; shots as 2+ new pixels in the shot colour away from the
hero (a shot is drawn as a head and a tail); tally and lives with the run-and-gun's
readers; GAME OVER off the banner. Against the engine's state on the set: hero position
and facing 100%, slides 100%, tally 100%, lives 99.5% (misread during a room slide, where
no lives scenario looks), shot onset 91% (blasts and a gem's white centre in the shot
colour, in hit, GAME OVER and doorway scenarios, which don't read shots). Engine
208/208; a key-blind model (the control played for both) 0/208 -- every dungeon mechanic
is driven by a key.

**What we measured.** `dungeon-classic-dit512x12` (F60), 4 Euler steps, MPS, ~4 min:

| | pass | | pass |
|---|---|---|---|
| walk up / down / left / right | 12 / 14 / 14 / 15 | shoot | **0** |
| wall stops you | 11 | kill | **0** |
| strafe (A held) | **1** | gem | **0** |
| doorway | 10 | hit / GAME OVER | **0 / 0** |
| come back: same room | 3 | all | **80/208** |

Hero drawn where and as the engine draws it in 84.7% of frames; 56 phantom slides or
tally pixels in controls.

- **It walks and goes through doors; it does none of the rest.** After B it draws no
  shot at all (0 new shot pixels in every plan we counted), and the tally never gains a
  pixel for a kill or a gem -- the one-pixel counter the other models barely learned
  either (the explorer model 0/32 on treasure, F33; the jungle models 0-1/16 kills, F58). Hits and GAME OVER are almost unseen in its data
  (a death in 1.7% of clips, GAME OVER in 0.1%, `games/coverage.py`).
- **Strafe 1/16:** with A held it turns anyway. Random keys tap A (every ~16 frames) and
  never hold it; only the bot holds A, while lining up a shot. The control (the d-pad
  alone turns) is right 14/16, so it reads the d-pad, not A.
- **Come back 3/16:** it goes through late, comes back late, and the room it comes back
  to is often not the one it left (48-80% of pixels). In its controls, a hero standing in
  a doorway with nothing pressed sometimes walks through anyway.
- **Noise:** re-rolling the 16 come-back scenarios with other sampling noise gave 13/16
  controls right against 9/16 -- a single score moves by a few per mechanic (F34).

**A reader fix on the way.** The first scoring counted any one new pixel in the shot
colour as a shot, and the model draws stray single pixels: shoot's controls read 9/16.
A real shot is 2 pixels, so onset now needs 2 (engine still 208/208, key-blind 0/208);
the controls read 12/16, the passes unchanged (the model never shoots).

**Lesson.** A benchmark finds what the loss can't: val 0.024 and clean rollouts, yet 5
of 13 mechanics at zero. The fixes are the data's, not the model's: hold A in random
keys, and more deaths (as `random_hud` gave the run-and-gun more of its HUD). Commit:
this one.

### 62. The dungeon model in a window and in the browser (2026-12-01)

**What we did.** Made the dungeon model (F60) playable. The window
(`tiny_world_model.play`) only knew explorer and run-and-gun starts, so a 20-key model
opened on the explorer; `play.ArcadePrompts` now makes real starts for any controller
game (a new world in the trained look, the registry's warmup, buttons let go, 8 frames
of its bot with keys once per tubelet), and a model trained on one game starts there by
itself (`trained_games`, read from the checkpoint). `web.py` exports a one-game
controller model to `docs/<game>/model` with the 20 key names; `docs/dungeon/` is the
run-and-gun's page with a four-way d-pad, A held (it keeps the facing in the game) and B
on the press, plus its loss-against-compute chart.

**What we measured.** Window, headless on MPS: holding right walked the hero through the
east doorway and slid the next room in; down walked down; B drew nothing (F61); 67-93 ms
a 2-frame block. Browser: `OnnxStream` against `Stream`, 2 prompts x 10 blocks, keys R /
D / B / LA: 18/20 tubelet-frames identical, the other two 1 pixel off each, not growing
(the explorer's float16 note: data prediction's 1/(1-t) amplifies rounding). In the app's
Chromium on WebGPU: ~130 ms a block, 15 fps; walking, doorways and new rooms (a gem, a
slime) all drawn. Now and then the hero isn't drawn for a frame or two.

**Lesson.** The player, the export and the page were each written for two named games;
the registry already knew how to start any game, so the fix was to ask it. Commit:
this one.

### 63. What the dungeon's clips show, mechanic by mechanic (2026-12-01)

**What we did.** Asked how often the dungeon model's training clips (F60: classic look,
half bot, half random keys) show each mechanic its benchmark tests (F61). `games.coverage`
(F31) read only counters, so it saw shots, kills, gems, deaths and doorways but not
walking, walls or strafing, and could not pick a look. It now takes `--look`, and
`_dungeon` reads the benchmark's other mechanics off positions and keys: walking each way
(the d-pad held and the hero moved that way), a wall stopping you (held, didn't move),
strafing (A held, moved, facing kept), which doorway, and back into the room just left
(`"back in clip"` when the doorway out was in the clip too). Tested on a walked room.
3,000 clips per look, seed 0, the training stream unchanged (tested frame for frame);
`python -m games.coverage --games dungeon --look classic --clips 3000`, 30 s.

**What we measured.** Share of classic-look clips with the mechanic at least once, beside
the model's benchmark score (F61, of 16 a mechanic):

| mechanic | all clips | bot | random keys | model's benchmark |
|---|---|---|---|---|
| walk up / down / left / right | 57 / 60 / 55 / 57% | 48-54% | 62-66% | 12 / 14 / 14 / 15 |
| wall stops you | 41.0% | 16.7% | 65.3% | 11 |
| doorway (any; each way 5-9%) | 23.9% | 24.9% | 22.9% | 10 |
| shoot (a shot leaves) | **67.2%** | 50.5% | 83.9% | **0** |
| kill | **22.5%** | 34.2% | 10.9% | **0** |
| strafe, any frame | 42.9% | 48.9% | 36.9% | |
| strafe, 8+ frames in a row | **0.6%** | 1.3% | 0.0% | **1** |
| come back, both doorways in the clip | **3.4%** | 0.3% | 6.4% | 3 |
| a life lost | **2.4%** | 1.4% | 3.3% | **0** |
| gem | **1.3%** | 1.4% | 1.3% | **0** |
| GAME OVER | **0.2%** | 0.1% | 0.4% | **0** |

Also: a monster awake in the room 49%, enemy fires 4.5%, a new room 14.4%, a room sliding
in 28.9%; 35% of B presses fire nothing (three shots out, or a room sliding in). A held
8+ frames: 7.0% of clips, all bot (random keys tap it for 2-4 frames); 16+: 0.4%. The
random look is within ~3 points everywhere (deaths 2.6%, gems 1.7%, GAME OVER 0.3%).

- **The zeros come in two kinds.** Shooting and killing are *common* -- two clips in
  three show a shot, one in five a kill -- yet the model draws neither. That is F31's
  run-and-gun result again: not too few examples but too few pixels (a shot is 2 pixels
  of 6,144, the tally gains 1). Gems, lives lost, GAME OVER and coming back are *rare*
  (0.2-3.4%): there the data is short.
- **Strafing is common and never long.** 43% of clips have a strafe frame, but almost
  none hold it: the bot re-draws A every tubelet while lining up (`a=rng.random() < 0.5`)
  and holds it only to back off; random keys tap A. The benchmark holds A for 24-32
  frames, which the data shows in 0.1% of clips. The model's strafe 1/16 is what this
  data teaches: A is a blip.
- **Coming back is almost all random keys** (6.4% against 0.3%): the bot heads for new
  rooms, so a return is a random walk that starts just inside a doorway the bot came
  through (19.7% of random clips go back through the doorway they just entered, mostly
  from rooms entered in the lead-in).

**Lesson.** Read a benchmark zero against coverage before changing anything: the same
0/16 means "show it more" for gems and deaths and "make it count for more" for shots.
The fixes F61 named are the data's for strafe (hold A in random keys) and the rare
events, and a loss or reader question for shots and the tally. Commit: this one.

### 64. Does B always shoot? And more of the dungeon's rare clips (2026-12-01)

**Question 1: does the data follow B?** The dungeon model never draws a shot (F61) though
67% of its clips show one (F63). If presses often did nothing, the model could have
learned that B is unreliable. Every B press in 3,000 classic clips (6,312 presses),
classified by the game's state:

| a B press ... | bot | random keys | all |
|---|---|---|---|
| fires, the shot drawn on the next frame | **87.9%** | **61.4%** | 68.1% |
| fires into the wall it faces (or off screen in a doorway): gone the same frame, never drawn | 3.7% | **26.8%** | 21.0% |
| comes while a room slides in (keys ignored) | -- | 8.9% | 6.6% |
| 3 shots already out | 3.3% | 1.1% | 1.7% |
| fires point-blank into a monster (a kill, no shot drawn) | 5.0% | 0.3% | 1.5% |
| while dying / on GAME OVER | -- | 1.4% | 1.2% |

- **The game follows the key exactly:** no shot ever appears without a press (0 in
  3,000 clips), and every press lands on a tubelet's first frame (5,887 at odd t, the
  rest at t = 0), as F54 set up.
- **A third of presses draw nothing, and the biggest reason is invisible-ish.** A shot
  starts at the hero's front edge and moves 3 px before it is drawn, so with a wall or
  block within ~3 px ahead it is born inside it and removed in the same step. The frame
  shows only "hero against the wall it faces", a 1-3 px distinction. Random keys walk
  into walls a lot (a wall stops you in 65% of their clips), so 27% of their presses
  are this. The run-and-gun's presses fire 89% (F54), and its jungle model learned
  rapid fire (14/16, F58); the dungeon's fire 68%. A weaker signal, though most presses
  still fire, so it doesn't explain a model that *never* draws a shot.
- Not changed: a spark where a shot meets a wall would make every allowed press show
  on screen, but it changes the frames `benchmarks/dungeon-classic` was built from.

**Question 2: more clips of what is rare.** `games.mixed.game_clips(keep=...)` keeps a clip
by the most-kept event it shows (`games.events` names; "other" for a clip with none), and
throws the rest away, world and all. Whether a clip's keys are the bot's or random is
drawn *before* the retries, so favouring kills (a bot thing, 34% of its clips against
11%) can't tilt the stream back toward the bot and the key/state confound (F11). The
events now come from `record(watch=True)`, which `games.coverage` uses too; the
event reader moved to `games/events.py`. `hold_a` makes random keys hold A through a
share of their d-pad holds, since rejection alone could only lift a held strafe from
0.6% to ~2% (projected offline from F63's clips before writing any of it).

Measured, 3,000 classic clips each, `keep` = other 0.15, kill 0.5, and 1 for gem
taken, life lost, GAME OVER and come back:

| % of clips | default | + hold_a 0.25 | **+ hold_a 0.5** |
|---|---|---|---|
| kill | 22.5 | 39.9 | **40.3** |
| come back (both doorways in the clip) | 3.4 | 12.1 | **12.2** |
| life lost | 2.4 | 8.5 | **8.5** |
| gem taken | 1.3 | 6.1 | **6.0** |
| GAME OVER | 0.2 | 0.8 | **0.8** |
| strafe held 8+ frames | 0.6 | 6.4 | **13.0** |
| a shot fired | 67.2 | 73.5 | 74.4 |
| turns | 87.9 | 87.6 | 80.7 |
| random-key clips | 50.0 | 50.5 | 50.6 |
| clips/s, one core | 91.7 | 24.7 | 24.5 |

- **A first try put "strafe held" in `keep` too.** With `hold_a` on it is no longer rare
  (20-29% of clips), and every one of them was kept, which spent the retries: come back
  fell 13.3 -> 7.0%, lives lost 7.7 -> 5.5%, GAME OVER 0.9 -> 0.3%. Keep what is rare
  after the other changes, not before.
- **GAME OVER stays under 1%:** a kept rate of 1 against 0.15 is at most 6.7x, and
  0.2% x 6.7 is still small. More would need it made, not filtered (start more clips on
  the last life).
- **Cost:** 3.7 clips made per clip kept. The H100 box (38 workers, ~110 clips/s a core
  unfiltered) would make ~1,100 a second against the ~565 the GPU trains on: still
  model-bound, by an estimate, not a run.
- **Validation is untouched:** `keep` and `hold_a` are `MixedClips` (training) settings;
  the fixed clips come from `interleaved`, so validation losses compare with F60's.
  With neither set, the stream is the one it always was (F63's counts re-measured
  through the new path: identical, every event, every clip).

`configs/experiment/dungeon_classic_rare.yaml` is `dungeon_classic` with these
settings. Not trained yet.

**Lesson.** Before boosting what a model misses, check that the data teaches it at all
(here it does: the game follows B, though a fifth of presses die in a wall, out of
sight). Then boost by keeping, with the key source fixed first, and re-measure after
each change: one boost can starve another. Commit: this one.

### 63. A model a quarter the size at the same compute: 3x worse loss, better play (2026-12-02)

**Question.** Is 512 x 12 too big for the compute we spend? Trained at the jungle model's
exact budget (F58: 17,000 steps of 0.527 TFLOP clips, 5.73e17 FLOPs), would a smaller
model do as well for the same money?

**What we did.** `jungle-size-256x12`: 256 x 12 (14.7M parameters, a quarter), 0.176
TFLOP a clip, so 50,770 steps for the same FLOPs; otherwise F58's recipe (jungle, from
scratch, QK-norm, flex, compiled, batch 64, 1e-3 wsd, H100 with 40 CPUs). A 384 x 12 run
was launched first and stopped during start-up to go smaller first (under $1).
- 1,330 clips/s at 235 TFLOPS, data wait 0% -- against 512's ~609 clips/s at ~320
  TFLOPS. A third of the FLOPs a clip but only 2.2x the clips: the smaller model keeps
  the GPU less busy, so equal FLOPs took ~40 GPU-minutes against 30.
- **At 1e-3 it diverged too.** The peak gradient norm jumped to 0.23-0.37 at step
  17,550 (from ~0.04), 1.8 at 19,450, the loss to 1.08 at 19,500; it recovered, then
  went NaN at 26,000. Rewound to step 15,000 (the last checkpoint before the first
  warning) and on at 5e-4. It went NaN again at **48,700, in the cooldown, at lr
  ~1.6e-4 with gradients ~0.008** -- not the rate this time; fp16 overflow in the
  forward is the suspect (not isolated). Its last checkpoint, step 45,000 (89% of the
  budget, mid-cooldown, EMA val 0.0752; 0.0748 at 48,000), is the model scored.
- Cost: ~$8 (384 start-up, the 1e-3 attempt to step 26,000, the 5e-4 rest).

**What we measured.** EMA validation loss at equal compute, the same clips:

| FLOPs | 256 x 12 | 512 x 12 |
|---|---|---|
| 4.5e16 | **0.197** | 0.239 |
| 1.8e17 | 0.090 | 0.093 |
| 2.9e17 | 0.081 | 0.082 |
| 4.1e17 | 0.077 | **0.038** |
| 5.3e17 | 0.075 | **0.023** (0.020 at 5.7e17) |

Ahead early, level at 1.8-2.9e17, then flat (0.081 -> 0.075 over the last half, its
cooldown included) while 512 fell 4x. Training loss, though, stayed level the whole
way (~0.012-0.013 at 4-5e17). Training loss averages mostly noisy inputs (median t =
0.25: the layout); validation is ~75% the nearly clean level (the detail). The small
model keeps up on layout and not on detail.

Jungle benchmark, three sampling seeds each:

| of 16 | 256 x 12 | 512 x 12 |
|---|---|---|
| run right / left | 16 / 16 | 15-16 / 16 |
| **wall stops you** | **15, 15, 15** | **2, 5, 6** |
| jump / shoot / rapid fire | 15-16 / 14-16 / 13-14 | 16 / 13-14 / 10-15 |
| kill / death / GAME OVER | 3 / 6-7 / 1-5 | 1-2 / 5-7 / 1-3 |
| enemy fires | 0 | 1 |
| **all** | **108, 101, 103 (mean 104)** | **90, 88, 93 (mean 90)** |

Hero drawn right 98.1% of frames (512: 95.2%).

**Surprise.** A model with 3x the validation loss plays better: 14 more scenarios,
nearly all walls. Without walls the two are level (~89 vs ~86). Validation loss, the
number every run and the scaling notes are judged by, ranked them the wrong way round.

**What it does and doesn't say.**
- Two things changed at once: size, and the rate (256 spent its last 70% at 5e-4; 512
  stayed at 1e-3). The dungeon's 512 at 5e-4 also stopped walls well (11/16, F61), so
  the lower rate may be what fixed walls, not the size. Untested: 512 at 5e-4 on the
  jungle.
- One budget, one seed of training each.
- At equal *dollars*, 256 is worse off: ~33% more GPU time for the same FLOPs.

**Lessons.** (1) **Score play, not loss**: the loss said 512 by 3x; the benchmark said
256 by 14. A size or recipe decision made on validation loss alone would have gone the
wrong way. (2) **1e-3 is unstable at every size here**: 512 jungle spiked twice, 512
dungeon and 256 jungle went NaN. Start at 5e-4. (3) A NaN at a low rate with small
gradients points at fp16, not the optimizer: bf16 is the next thing to try. (4)
Smaller is cheaper to play: 4x fewer parameters, ~3x faster per block in the browser.
Commit: this one.

### 64. The quarter-size jungle model goes in the browser (2026-12-02)

**What we did.** Replaced the run-and-gun in `docs/gunner/` with `jungle-size-256x12`
step 45,000 (F63): `python -m tiny_world_model.web CKPT docs/gunner/model`. At 15M
parameters it is one 30.5 MB file (the 512 model needed two, 89.6 + 26.7 MB);
`prompts.bin` is unchanged (the same seeded jungle starts). New preview on the home
page, rolled out by it from the same prompt (5) and keys as before.

**What we measured.**
- `OnnxStream` (the page's loop, float16 weights) against `Stream` on the same rounded
  model, 3 prompts x 10 blocks, keys RJ / R / RS / R / L: **30/30 tubelet-frames
  identical**.
- The float16 weights on the jungle benchmark: **108/160** at seed 0, the same as
  float32 at that seed (three seeds: 108 / 101 / 103).
- In the app's Chromium on WebGPU (pane hidden, so if anything slower): **~92 ms a
  2-frame block, ~21 fps**, against ~145-190 ms for the 512 model. A first reading of
  184 ms was taken while a benchmark ran on the same GPU -- time pages with the GPU idle.
- Run, jump and fire answer their keys in the page.

**Lesson.** The smaller model is better on the benchmark *and* 4x smaller to download
and ~2x faster to play: the size it should have been for this game all along, found
only by scoring play rather than loss. Commit: this one.
