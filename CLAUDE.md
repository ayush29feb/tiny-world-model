# tiny-world-model

Tiny pixel games whose frames are binary bitmaps, used to train generative video
models of them. The current model is a flow-matching diffusion transformer that
generates 32-frame dino clips from noise. Training data is generated on the fly by
bots playing the games inside PyTorch DataLoader workers; nothing is recorded to
disk. Training runs on Colab GPUs (`notebooks/train_dino_dit.ipynb`) or on Modal
(`modal_app.py`).

**Keep the site current too.** `docs/` is served by GitHub Pages from `main`. After a
session that changes what the model can do, update "Where it stands" and add a dated
entry to the progress log in `docs/index.html`; a long story gets its own notes page
under `docs/`. Pages are static: plain HTML, no build step (`docs/.nojekyll`). The one exception is
`docs/code/`, whose code excerpts are pulled from the source by `python docs/code/build.py`:
rerun it after changing a function the walkthrough quotes, and edit `template.html`, not
`index.html`. New runs' losses go in `docs/assets/losses.js` for the charts.

**Keep the course outline current.** `COURSE.md` is the plan for the tutorial videos:
modules of episodes, each with what we measured (FINDINGS entries) and the ablation that
shows it breaking. New findings get cited in their episode; new ideas go in its inbox.

**Keep the findings log and commit messages detailed.** This project's history is
meant to become a tutorial on training world models, a short video per detail. After
any experiment, bug or design decision, add a dated entry to `FINDINGS.md` (what we
did, what we measured, what surprised us, the lesson, the commit), wrong turns
included. Commit messages explain the reasoning and the numbers, not just the change.

**Keep this file current.** When the game, the data format or the data mix changes,
update the relevant section here: shapes, dtypes, measured numbers and gotchas.

## Layout

```
games/
  bitmap.py        sprite parsing, blitting, pixel-perfect collision, 3x5 font (shared)
  dino/
    sprites.py     ASCII-art sprites ('#' on, '.' off)
    game.py        headless engine: DinoGame, Action, DinoConfig
    rollout.py     scripted bots and the clip generator (numpy only)
    dataset.py     DinoClips, a PyTorch IterableDataset (the only torch import)
    measure.py     read a frame back: altitude, sprite height, score, GAME OVER
    play.py        pygame window for a human (the only pygame import in games/)
  palette.py       the 16-colour palette, letter-art colour sprites, to_rgb
  theme.py         parametric art direction: colour roles, textures, skylines, sprites
  explore/
    tiles.py       colour tiles (grass, sand, water, trees, rocks) and the explorer
    theme.py       each map's look, terrain mix and pace, drawn from its seed
    game.py        headless engine: ExploreGame, Action, ExploreConfig, terrain()
    bots.py        Explorer (seeks treasure and fog) and Wanderer (random held keys)
    rollout.py     clip_stream: a new map per clip, randomly pre-explored (numpy only)
    dataset.py     ExploreClips, a PyTorch IterableDataset
    play.py        pygame window: arrows or WASD walk, N new map, --bot to watch
    bench.py       mechanics benchmark: walking, bumping, taps, treasure, fog, coming back
  gunner/          a side-scrolling run-and-gun in 16 colours (same layout as explore/)
    sprites.py     letter-art sprites and the classic four biomes' tiles
    bench.py       mechanics benchmark: scenarios, frame readers, verdicts (numpy)
    theme.py       each world's looks, cast and physics, drawn from its seed
    game.py        GunnerGame, action()/parts(), level(), CLASSIC_BIOMES
    bots.py        Gunner: runs, shoots, jumps walls, pits and shots
    rollout.py     clip_stream: a new level per clip, entered at a random point
    dataset.py     GunnerClips
    play.py        pygame window; --bot to watch
  controller.py    the shared controller: d-pad + A + B, 20 keys, and each game's reading
  arcade.py        base for controller games: lives, tally, respawn, GAME OVER, HUD
  skyraid.py       vertical scrolling shooter       (SkyRaid, SkyBot)
  glide.py         auto-scrolling flapper           (Glide, GlideBot)
  crossing.py      lane hopper                      (Crossing, CrossingBot)
  ascent.py        rising-camera platform climber  (Ascent, AscentBot)
  cavern.py        thrust ship in an endless cave   (Cavern, CavernBot)
  dungeon.py       rooms that slide in, top-down    (Dungeon, DungeonBot)
  dungeon_bench.py the dungeon's mechanics benchmark (benchmarks/dungeon-classic)
  pixelart.py      hand-drawn sprite templates, recoloured per world
  registry.py      every game: make, keys, bot, looks, tunable numbers, warmup
  launcher.py      one pygame window to play and tune any game
  mixed.py         clips of any mix of colour games in controller keys (mixed_dataset.py)
  events.py        what happened in a step, read off a game's state (coverage, keep)
  coverage.py      what the clips show: % of clips with each event, per game
  bench.py         shared core of the mechanics benchmarks: scenarios, plan vs control
tiny_world_model/  the model (all torch)
  tokenizer.py     patchify / unpatchify clips into 2x8x8 tubelet tokens (lossless)
  dit.py           DiT: the diffusion transformer, DiTConfig, per-button action vectors
  flow.py          flow-matching loss, Euler samplers, rollout, Stream (KV cache)
  config.py        TrainConfig in sections (the schema); compose() with Hydra overrides
  train.py         Trainer: the loop, learning rate, EMA, checkpoints; train(cfg)
  history.py       a run's curves (and its warm-start lineage's) in the checkpoint;
                   TensorBoard in the run folder's tb/, and losses.png
  tasks.py         what a run is for: video (clips from noise) or world (rolled out from
                   real frames, beside the real game, keys drawn under each frame)
  render.py        clips -> animated GIF grid
  notebook.py      LiveMonitor: live loss plot + generated clips in Colab/Jupyter
  play.py          play the model in a window, or record long rollouts with a key bar
  weights.py       export playable weights; fetch the released ones (pinned SHA-256)
  web.py           export to ONNX for the browser; OnnxStream, the page's loop in Python
  explore_eval.py  score an explorer model's rollouts against the engine
  attention.py     attention maps of a rollout, and a local viewer (attention.html)
  bench.py         score a model on a game's mechanics benchmark
notebooks/
  train_dino_dit.ipynb   Colab: clone, install, train with live display
docs/              the GitHub Pages site: https://ayush29feb.github.io/tiny-world-model
  index.html       landing page: where things stand, a dated progress log, notes
  session-notes/   learning notes on the dino work (action conditioning to real time)
  explore-notes/   learning notes on the explorer: the game, colour tokens, data prediction
  scaling-notes/   loss against compute: FLOPs, $ per FLOP, power laws, styles vs jungle;
                   charts.js draws data.js, made by scripts/export.py from artifacts/hist
  code/            code walkthrough; index.html is built by build.py from template.html
  attention/       the attention viewer, static: one rollout's maps (made by --export)
  assets/          losses.js (every run's losses) and lossplot.js (the charts)
  play/            the dino model in the browser (index.html) and its ONNX files (model/)
  explore/         the explorer model in the browser, the same way
  gunner/          the jungle run-and-gun model in the browser; weights split in two files
  dungeon/         the dungeon model in the browser (the gunner page's player, 20 keys)
  games/           every game and its benchmarks; images made by make.py
configs/           Hydra: train.yaml, and groups game/ (dino explore gunner mix), task/
                   (video world), model/ (dit64x2 ... dit768x12), colors/ (bits rgb),
                   plan/ (curricula), experiment/ (whole runs by name)
modal_app.py       submit a training run to a GPU on Modal (the other way to train)
modal_board.py     watch Modal runs in TensorBoard on this machine, live
COURSE.md          the tutorial plan: modules, episodes, "break it" ablations, video list
benchmarks/        frozen mechanics benchmarks: <game>-<look> (gunner, explore x classic, random;
                   dungeon-classic)
tests/             engine, data, model and training tests; no pygame needed
```

## Rules for game code

- **A frame is a 2D numpy array, `[row, column]`: `bool` (True = on) in a binary game,
  `uint8` palette indices 0-15 in a colour game (`games/palette.py`).** Everything visible,
  including the score and any text, is drawn into it. Never add state that matters to the
  game but is not in the frame without saying so.
- **Engines are headless and pure numpy.** `step(action)` returns the next frame. pygame
  and torch stay out of engine code so the engine runs anywhere.
- **Deterministic from a seed.** All randomness goes through the game's own
  `np.random.Generator`. Never use `random` or the global numpy RNG.
- **Render and collide from the same placements**, so collisions match what is drawn.
- **After game over, `step` returns the same frame forever** and the score stops.
- Shared drawing helpers go in `games/bitmap.py`; game-specific code goes in
  `games/<name>/`. The font only has the glyphs used so far (digits and the letters
  in GAME OVER); add glyphs to `_FONT_ART` as needed.

## The dino game

- Frame is **48 × 128**. Ground line is row 42; sprites rest on row 41; scrolling
  ground dots are on rows 44–47. Score is 5 digits in the top-right (rows 1–5).
  GAME OVER is drawn 2× size, centered, on the crash frame.
- Dino: 11 × 12 standing, 15 × 7 ducking, fixed at x = 10.
- Actions: `NOOP = 0`, `JUMP = 1` (only works on the ground), `DUCK = 2` (on the
  ground it ducks; in the air it triples gravity to fall faster).
- Obstacles: three rock shapes (jump them) and a bird at two heights. `BIRD_LOW`
  (altitude 2) must be jumped; `BIRD_HIGH` (altitude 8) clears a ducking dino by one
  pixel but hits a standing one. Birds appear from score 100.
- Speed goes from 2 to 4 pixels per frame, reaching the top after 2000 frames.
  Peak jump height is about 18 pixels. All tuning is in `DinoConfig`.

## The explorer (`games/explore/`)

A top-down, 16-colour explorer on an endless map, looking for gold and diamonds.
Bots (`bots.py`), a clip stream (`rollout.py`, `dataset.py`) and a trained causal model
("The explorer model" below), playable in a window and in the browser (`docs/explore/`).

- **Treasure:** gold on 2% of open tiles, diamonds on 0.25%, placed like the terrain
  by `treasure(seed, x, y)`. Step on it to collect it and it is gone for good:
  `collected` is the only way you change the world, so it is the harder memory test
  -- a collected diamond must stay gone when you come back. Seen, uncollected
  treasure is yellow (gold) or light blue (diamond) on the minimap; a 5-row tally
  under the minimap gets one pixel per item collected, in its colour. No digits.
  The white plus that marks you covers the 4 tiles next to you on the minimap.
- **Bots:** `Explorer` goes for treasure it has seen within 12 steps, else walks to
  the nearest unexplored open tile, by BFS (now and then back to somewhere explored,
  for returns): 28 gold and 5.5 diamonds a minute, against 6 and 1 ignoring treasure; `Wanderer` holds random directions
  and never looks at the screen. 40 s on 6 maps: 1,785 tiles explored vs 881 (a
  random key every frame: 446). The Explorer's keys follow the screen, so it alone
  would teach the bot confound; the Wanderer's are the random keys.

- **Frame 64 x 96 `uint8`:** an 8 x 8-tile view (8 px tiles) and a 32 px panel that
  is a minimap of 31 x 57 tiles at 1 px a tile, over a 5-row tally, coloured by ground once explored and
  ink (fog) before, you a white plus in the middle. It shows far more of the world
  than the view, so what you have seen stays in the frame -- memory a model can read
  instead of having to keep. There is no score: a counter only tested arithmetic,
  which drifted in dino. 64 x 96 is 8 x 12 patches: 96 tokens a frame, the same as
  dino, so a model of the same shape fits.
- **Actions:** NOOP, UP, DOWN, LEFT, RIGHT. Walking is tile by tile: a key pressed
  while standing still faces that way and, if the next tile is open, starts a step of
  4 frames (2 px a frame) during which keys are ignored. Against water, a tree or a
  rock you only turn -- the facing is drawn, so the key still shows.
- **The map is a pure function of `(seed, x, y)`** (`terrain`: value noise for
  elevation and forest, a per-tile hash for rocks and flowers). It is never stored,
  so coming back shows exactly what was there (tested to the pixel). This is the one
  place randomness bypasses the game's `np.random.Generator`, on purpose: the map is
  endless and must not depend on the order it is visited. The Generator picks where
  you start, somewhere with at least 150 tiles reachable.
- About 20% water, 10% sand, 49% grass and flowers, 19% trees, 1% rocks.
- **~27 us a frame,** with terrain and explored-ness kept as arrays over a 96 x 96-tile
  window around you, rebuilt when you are 16 tiles from its middle (computing every
  tile every frame was ~400 us; the explored set is the record, the array a cache).

### Explorer themes (`games/explore/theme.py`)

Like the run-and-gun, every map has its own look and pace with the same rules:
`ExploreGame(seed, theme="random")` (the default) draws from the map's seed a tile
for each Ground kind (liquid, shore, floor, floor with flowers, and two blocking
obstacles drawn as mirrored blobs over the floor), the minimap's colours (each kind
in its chosen colour, the fog, the marker for you), the explorer recoloured, the two
treasures in colours clear of the ground (also on the minimap and tally), the
terrain mix (water 15-38%, beach, forest threshold, rocks, flowers, feature sizes,
treasure rates) and the pace (`step_frames` 2, 4 or 8: 4, 2 or 1 px a frame). One
map in ten, and `theme="classic"`, is the first look.

- **Readability rules, tested over 40 maps:** liquid, obstacles and rocks stand clear
  of every colour in the floor tile (not just its base: a checker floor is half its
  detail colour), texture detail shades avoid the floor's colours, each kind's
  minimap colour is the colour chosen for it (not its tile's most common pixel), and
  the fog is never a colour anything explored is drawn in.
- **Trained models and their tools stay classic:** `explore_eval.prompt_state`,
  `play.ExplorePrompts`/`GunnerPrompts` and the web export default to the classic
  look (the scores assume 2 px a frame); `python -m tiny_world_model.play --theme
  random` starts models in new worlds. Clip streams (`clip_stream`, `games.mixed`)
  use random themes: ~136 clips/s per core for the explorer, ~93 mixed.

### Explorer clips (`ExploreClips`)

`DataLoader(ExploreClips(seed=0), batch_size=64)` gives `frames` (64, 33, 64, 96)
`uint8`, `actions` (64, 32) `int64` (0 NOOP, 1 UP, 2 DOWN, 3 LEFT, 4 RIGHT),
`explored`, `random` and `map_seed` per clip.

- **Every clip is a new map with a random amount already explored.** A walker holding
  random directions takes 0-600 steps with `ExploreGame.warp` (a whole tile, nothing
  drawn, ~11 us; it collects what it crosses), then 32 frames are recorded. At clip
  start the minimap is 11% / 29% / 52% explored (5th / 50th / 95th percentile);
  raise `max_walk` for fuller ones. More steps only reveal ground off screen: the
  frame shows the 31 x 57 tiles around you.
- **Half the clips have random keys** (a direction or nothing, held ~8 frames,
  ignoring the screen); the other half the Explorer plays, holding its key through
  each step like a person. Nothing in this game punishes random play, so unlike
  dino's branches these play on the clip's own game.
- **Keys change once per 2-frame tubelet** (`clip_stream(key_frames=2)`, as the
  run-and-gun's: actions[0] alone, then pairs equal), so a key that starts a step lands
  on a tubelet's first frame. The Explorer lets go on a step's last frame, or a key
  held into the tubelet's second frame starts a step it never planned (and, steps
  being an even number of frames, keeps doing so every step; F54). Costs it 3%.
- **159 clips/s per core** (201 with `clips_per_map=4`, which walks on between clips
  of one map). An A100 trains a dino-sized model at ~360 clips/s, so use 3-4
  DataLoader workers, not dino's 2.
- Revealing a step adds only the 9 tiles on its leading edge (tested equal to
  re-adding the whole square), and `clone()` shares the terrain windows (0.03 ms;
  deepcopy 2.1 ms).

### The explorer model

**Colour frames are 4 binary planes.** A palette index 0-15 is its 4 bits, each a
+-1 channel (`DiTConfig.channels = 4`), so a 2 x 8 x 8 tubelet is **512 values** and a
64 x 96 frame is still 8 x 12 = 96 tokens a tubelet-frame. Thresholding each plane at
0 gives back an exact index, as dino's one plane does.

**Or as RGB (`DiTConfig.colors = "rgb"`, the override `colors=rgb`; not the default).**
Each pixel is its palette colour's red, green and blue scaled to -1..1
(`tokenizer.palette_values`), 3 planes, so a token is **384 values** and colours that
look alike are near each other -- with bits, GRASS (7) and GRASS_DARK (8) differ in
every plane. Decoding takes each pixel to the nearest palette colour
(`nearest_colour`, a (..., 16) matmul) and rollouts snap a generated block to the
exact tokens of what it decodes to (`tokenizer.snap`; `+-1` for bits). Lossless both
ways (tested). The closest two colours (GRASS_DARK, FOREST) are 0.36 apart, so a pixel
is decoded right within 0.18 of its colour. The palette is fixed (`games/palette.py`):
themes choose which index plays which part, never an index's RGB. Values: std
0.63 / 0.51 / 0.57 per channel over the 16 colours, against 1 for bit planes, so at a
given t an RGB clip is relatively noisier -- **velocity losses are not comparable
across the two**; compare rollouts. Checkpoints without the key count as "bits"; the
browser export refuses RGB (its graph thresholds bit planes).
First A/B (tiny, 1,500 steps, F52): mixed numbers; RGB rollouts fade to flat, blended
colour where bits stay sharp but speckled. Not yet run at a size that plays.

**A token wider than the model needs data prediction (`DiTConfig.predict = "data"`).**
The first run (`explore-dit256x12-causal`, velocity, 30k steps) drew salt-and-pepper
noise all over every frame. Its loss stopped at ~0.57 and was still ~0.6 at t = 0.94,
where the input is nearly clean. The cause: `Linear(512 -> 256)` sees only a 256-dim
slice of each token, which held **50.2%** of the noise variance (measured). Predicting
velocity `x1 - x0` means predicting the noise, and the half the input layer can't see
is unpredictable, so it comes out as noise in every frame. With `predict="data"` the
network outputs the clean tubelet `x1` (which lies on a tiny manifold, easy to read
through any slice) and `forward` returns the velocity it implies,
`(x1_hat - x_t) / max(1 - t, MIN_NOISE = 0.05)`. Everything downstream -- the loss,
samplers, `Stream`, the ONNX export -- still sees velocity and is unchanged. (JiT, Li
& He 2025, "Back to Basics", makes the same argument for wide pixel patches.)
Local A/B, same small model and batches on MPS:

| | velocity | data |
|---|---|---|
| next-step pixels right (copying the last frame: 0.850) | 0.414 | **0.849** |
| isolated noise pixels (real frames: 0.048) | 0.456 | **0.039** |

- **Dino stays on velocity**: its tokens are 128 values, narrower than the model.
  `modal_app.py --game explore` sets `predict="data"`; checkpoints without the key
  count as `"velocity"`.
- **Both are scored on the same velocity error, so explorer runs can be compared --
  but look at it per level.** At step 30k (EMA, t = 0.0625 ... 0.9375):
  velocity 0.62 0.55 0.55 0.55 0.55 0.55 0.56 0.62 (mean 0.568: a floor at every
  level, near the 0.498 the unseen half of the noise predicts); data 0.088 0.029
  0.019 0.017 0.022 0.038 0.102 0.910 (mean 0.153). The data model's velocity divides
  by `1 - t`, so its cleanest level is weighted ~256x and is 74% of its mean: the
  average mostly measures nearly-clean frames, a poor guide to sample quality, and
  not comparable with dino's 0.0135. Score rollouts against the engine.

**Run `explore-dit256x12-causal-x`:** from scratch, `--game explore --causal --actions 5
--context-prob 0.5 --random-keys 0.5 --action-dropout 0.1`, width 256 x 12, batch 64,
lr 1e-3 wsd, 30k steps, compiled, A100-40GB with 6 CPUs and 4 workers: ~293 clips/s,
~1.8 h, about $4. Scored by `python -m tiny_world_model.explore_eval CKPT --gif OUT`:
24 real prompts (a new map, partly explored, 8 frames of the Explorer), each rolled 32
frames by `Stream` (4 steps) and by the engine with the same random held keys:

| against the engine | velocity run | **data run** |
|---|---|---|
| view scrolled the right way (2 px a frame, or still) | 82% | **95.4%** |
| explorer sprite exactly right (facing) | 0% | **88.0%** |
| view pixels the prompt showed | 62.6% | **97.4%** |
| view pixels scrolled in since | 53.0% | **82.1%** |
| minimap pixels | 54.3% | **98.0%** |

The velocity run's 0% facing is its noise, not its keys. Ground that scrolls in is
partly invented: the model has only the minimap's 1 px a tile to go on, and draws
plausible terrain where it can't know.

- **Over 10 s (300 frames, 8 prompts) frames stay clean** -- sprites, water edges,
  trees, minimap and tally intact -- but the world drifts from the engine's. Per
  2-second window: scroll 90 / 84 / 72 / 80 / 69%, facing 81 / 52 / 37 / 55 / 34%,
  minimap 96 / 92 / 87 / 85 / 83%. Once the terrain differs, a wall in one world is
  open ground in the other, so late scroll and facing scores compare different worlds;
  they are not by themselves evidence of ignored keys. Not yet measured: key-following
  on long rollouts judged against the model's own terrain.
- **Float16 weights are not bit-exact here, unlike dino:** 32/36 tubelet-frames
  identical to float32, the rest off by 1-2 pixels of 12,288, without compounding.
  Dividing by `1 - t` (up to 20x) amplifies rounding that dino's velocity hides.
- **In the browser** (`docs/explore/`, the same export and page loop as dino's):
  `OnnxStream` gives exactly `Stream`'s frames (36/36 on the real model); WebGPU and
  the CPU backend both draw clean frames. 72 ms a 2-frame block on WebGPU (~27 fps),
  426 ms on the CPU (~5 fps), M-series Mac. No game over, so N restarts on a new map.
- The window: `python -m tiny_world_model.play CKPT` picks the game from the
  checkpoint. `--record` is dino-only; use `explore_eval` for the explorer.

### Mechanics benchmark (`games/explore/bench.py`, `benchmarks/explore-<look>/`)

The run-and-gun's benchmark (below) for the explorer, on the shared core
`games/bench.py`: 12 mechanics x 16 scenarios -- walk up/down/left/right (scroll within
25% of the engine's, facing that way), bump into water/tree/rock (turn only), a 2-frame
tap carrying a whole tile (the step in progress is hidden state), a key mid-step
ignored, gold, diamond (tally pixel within 2 frames), fog lifting (minimap fog shrinks
within 35%), coming back after 2-4 tiles (view 90%+ the engine's), and A/B doing nothing
(20-key models only). Readers: facing from the four explorer sprites on the middle
tile, scroll from the best-aligning shift (up to 4 px, for every theme's pace), the
tally rows, the minimap's fog. Engine 192/192, key-blind 32/192, readers 100% against
the engine's state. `python -m tiny_world_model.bench CKPT --set explore-classic`.

| on explore-classic | explorer model (`-causal-x`) | mixed model (12k) |
|---|---|---|
| walk (4 ways) | 47/64 | 29/64 |
| bump: turn only | 13/16 | 1/16 |
| tap: a whole tile | 15/16 | 5/16 |
| keys ignored mid-step | 13/16 | 7/16 |
| gold / diamond | **0/16 / 0/16** | 0/16 / 0/16 |
| fog lifts | 10/16 | 2/16 |
| come back: same world | 13/16 | 11/16 |
| all | **111/176** | 67/192 (33 phantom treasures) |

Neither model ever adds a pixel to the treasure tally: it is one pixel, like the
run-and-gun's shots.

### Attention maps (`python -m tiny_world_model.attention CKPT`)

Rolls the model from a real prompt (`--keys there-and-back`: 4 tiles right, back;
`--seed 3` is open both ways) and serves a viewer on http://localhost:8770: block,
pass (4 Euler steps, then the caching pass), layer, head, and click query tokens.
`--export docs/attention` writes the same page as static files for the site instead:
the first Euler step, the last and the caching pass of each block (`STATIC_PASSES`),
gzipped at 4 bits a weight (sqrt of weight over its row's peak, peaks in float16),
28.7 MB for the default rollout, fetched per block. The maps are too spread out to keep
only the top keys (the top 32 of up to 1,536 hold ~80%); 4 bits keep each block's share
of a row to ~1% at the 99th percentile. One page, `attention.html`, does both.

- **The maps are the rollout's own.** `record_rollout` runs `Stream`'s loop (tested:
  same frames) keeping each block's keys and values; `block_attention` is
  `forward_block` with the softmax written out (tested: same velocity, same keys).
- **Don't recompute a pass as one forward over the 16-block window.** Once the window
  slides, a cached block's keys and values from layer 2 up still carry what it saw
  of blocks that have since left, so a fresh window forward differs (~1e-3 velocity
  on the toy model). Through the cache the model's reach is longer than its window.
- What the explorer model does (seed 3 and 50, `there-and-back`, pass 1 at t = 0
  unless said): layer 1 reads furthest back (attention 4.6 blocks back on average)
  and puts 48% of view tokens' attention on minimap tokens; layer 12 is 91% on the
  block itself. Several heads copy the sprite: the explorer's token attends to its
  own position in past blocks (L11H4 100%, L7H1 92%, L11H2 91% of its past attention).
  L10H4 and L7H4 track scrolling: walking left, about half their attention goes to
  the token one column over in the block 2 back, exactly where that content was;
  standing still (or blocked by a tree) it stays on the same column.
- **It does not look back at ground it saw earlier.** Walking back over ground shown
  8-17 blocks before, left-edge tokens put ~75% of attention on the last 3 blocks and
  ~6% on blocks 8+ back. Back at the start the view matches the engine on 76% of
  pixels, against 93% at the far end: returning ground is redrawn mostly from the
  minimap and recent frames. Movement itself matched the engine on every frame.

## Controller games, the registry and the launcher

- **`python -m games.launcher [game]`:** any game in one window. Tab switches PLAY
  (keyboard = controller: arrows/WASD d-pad, Z/Space A, X/J B) and SETTINGS (game, look,
  seed, bot, fps, then the world's own numbers: left/right nudges one by 10% or 1 and
  restarts the world; Backspace restores what the seed drew). N new world, R restart.
- **Every game opens on its classic look** (`looks[0] == "classic"`): hand-picked
  colours and middling numbers, the same in every world, only the layout from the
  seed (`ArcadeGame(seed, look="classic")`, `classic_theme()`). `look="random"` (what
  the data uses) draws a world from the seed, classic 1 time in 10 (`CLASSIC_SHARE`).
  Random parts pick from what they could be made of (roads asphalt or dirt, logs wood,
  dungeon floors stone/earth/sand, cave air dark), and detail shades from `K.SHADES`.
- **`games/arcade.py`:** new games take controller keys directly and subclass
  `ArcadeGame` (`make_theme`, `classic_theme`, `_start`, `_update`, `_respawn`, `_draw`, optional
  `_world_tick` for what moves while you're dying). Lives icons and a tally of points
  in opposite top corners, a 16-frame blast on a lost life, 45 frames blinking after,
  GAME OVER banner and frozen frame at 0 lives (`shows_game_over`). `random_hud` for
  coverage. Theme dataclasses expose their plain numbers as the launcher's knobs.
- **Buttons act on the press in every game** (F37's rule, carried over in F54):
  `ArcadeGame.pressed(key, test)` is true on the frame `test(dpad, a, b)` becomes true
  against `last_key` (set every step, dying too). Shots, flaps, jumps and Cavern's turns
  happen on the press; no hidden cooldowns -- firing is limited by shots on screen
  (Sky Raid 6, Dungeon 3, Cavern 3). Steering acts while held (d-pad, thrust, dive,
  strafe). `release_buttons()` (also on `GunnerGame`) forgets what was held; recording
  calls it. Bots tap with `controller.Trigger` (at most every 6 game frames). Tested:
  in each game holding A or B 30 frames gives exactly one press's frames.
- **`games/registry.py`:** `GAMES[name]` = make(seed, look), looks, `to_game`, bot,
  `bot_key`, params/set_param, warmup (how a clip enters the game), in_mix. `MIX` =
  the 64 x 96 colour games. Dino is in the launcher but not the mix.
- **Keeping rare clips (`game_clips(keep=, hold_a=)`, `MixedClips`, F64):** `keep` maps
  `games.events` names ("kill", "gem taken", "life lost", "GAME OVER", "come back",
  "strafe held", ...; "other" for the rest) to the chance a clip showing it is kept; a
  clip goes by its most-kept event, and rejected ones are remade from a new world.
  Bot-or-random is drawn before the retries, so `random_keys` holds whatever `keep`
  favours. `hold_a`: random keys hold A through that share of d-pad holds
  (`controller.random_keys`). Training only (`data.dataset`); validation's `interleaved`
  stream is unchanged, and with neither set so is every stream. Don't `keep` what another
  setting already made common (a held strafe with `hold_a` on): it spends the retries.
  `python -m games.coverage --games dungeon --look classic --keep "other=0.15,kill=0.5"
  --hold-a 0.5` measures a stream before a run uses it.
- **Mixes:** `DataConfig(game=...)` / `modal_app --game` take any "+"-joined list of
  `MIX` ("explore+gunner", "skyraid+glide+crossing") or "all"; model 64 x 96, 4
  planes, 20 actions, predict="data". Validation interleaves the games.
- **Clips/s per core:** explore 134, gunner 71, skyraid 46, glide 148, crossing 154,
  ascent 103, cavern 63, dungeon 102; all eight mixed 93 (use 8 workers on an A100).
- **Sky Raid:** the ground (sea/shore/land/props, turrets) is a pure function of (seed,
  tile column, map row), cached per row; air waves come when a map row appears
  (drifters weave, divers home in, gunners shoot); turrets aim, stay wrecked. B fires,
  A fires a spread, each on the press, up to 6 shots out. Bot: lines up and fires, dodges; survives ~200-1,000
  frames.
- **Glide:** pillars a pure function of (seed, index), gaps wandering (mean of 4 hashes);
  A or up flaps on the press, down dives. A flap's climb is capped at 55% of the gap
  so every gap can be flown (the first version overshot). Bot never dies in 2,000
  frames; random-key clips carry the crashes.
- **Crossing:** lanes (safe/road/river) a pure function of (seed, lane); every car and
  log of the lane and frame number. Hop 4 frames; logs carry you; drowning, traffic and
  riding off-screen cost a life. Bot clones the game 5 ways and picks the longest-lived
  (0.35 ms/frame), so clips jump to a random safe lane and moment instead of playing.

- **Ascent:** one-way platforms; the view only rises, so falling off its bottom costs a
  life. Row k is a function of (seed, k), its main platform drifting by noise from the
  row below within a jump's reach; moving platforms and pacing creatures are functions
  of the row and frame. A or up jumps on the press (held, it doesn't hop on landing).
  Bot: median ~1,200 frames to GAME OVER.
- **Cavern:** left/right turn the ship one heading a press (8), A or up thrusts while
  held, B fires on the press (3 out); gravity
  and momentum. Tunnel centre and height are noise in x (`centre`, cached 256 columns
  at a time -- per column it was most of a frame), outcrops noise per tile near the
  walls only. Crystals and wall turrets every `item_every` px. Clips start at a random
  x (`_cavern_warp`): bot warm-up made it 11 clips/s. Bot dies in ~360 frames.
- **Dungeon:** rooms of 12 x 8 tiles; a doorway's slide-in takes 12 frames across, 8
  vertically, keys ignored. B shoots the facing way on the press (3 out), A held
  keeps the facing. Doorways
  belong to the wall between two rooms; row y = 0 always open east-west. Monsters wake
  30 frames after you enter; kills and gems stay gone (`killed`, `taken`). Floors use
  half the usual texture detail (full detail was 25% busy). Bot survives 3,000 frames.
  **A model:** `dungeon-classic-dit512x12` (`experiment=dungeon_classic`: classic look
  only, 512 x 12, 17k steps, lr 5e-4 after 1e-3 diverged; val 0.0238, rollout 0.0218;
  F60). Clean frames, walks with the keys, invents unseen rooms. Play it: `python -m
  tiny_world_model.play CKPT` -- a 20-key model trained on one controller game starts
  on it (`trained_games` from the checkpoint; `--game` takes any `MIX` game), from real
  frames of its bot (`play.ArcadePrompts`, made like the clips); ~76 ms a block on MPS.
  In the browser at `docs/dungeon/` (`python -m tiny_world_model.web CKPT` exports any
  one-game controller model to `docs/<game>/model`): ~130 ms a block on WebGPU (~15
  fps); `OnnxStream` 18/20 tubelet-frames identical to `Stream`, the other two 1 px off
  (data prediction's 1/(1-t), as the explorer's float16). The page holds A as held (it
  keeps the facing), B on the press; its loss-against-compute chart is on the page.
  **Benchmark** (`games/dungeon_bench.py`, `benchmarks/dungeon-classic`; F61): 13
  mechanics x 16 -- walk x4, wall stops you, strafe (A held keeps the facing; control:
  the d-pad alone turns), doorway (the room slides the same way within 2 frames), shoot,
  kill, gem, hit, GAME OVER, come back through a doorway (the room is 90%+ the engine's).
  Readers: the hero by its sprites where its own colour is (a vote, 0.3 ms a frame), a
  slide by the 8 px shift lining up two frames (on its last frame the engine's counter
  is already 0), shots as 2+ new pixels of the shot colour away from the hero, the
  run-and-gun's tally and lives readers. Engine 208/208, key-blind 0/208, readers 100%
  (lives 99.5%: misread during slides, which no lives scenario has). One-file games'
  benches are `games/<game>_bench.py` (`core.game_of` tries both). `python -m
  games.dungeon_bench build|check`; `python -m tiny_world_model.bench CKPT --set
  dungeon-classic` (~4 min on MPS). The dungeon model: **80/208** -- walking 55/64, wall
  11, doorway 10, come back 3, strafe 1, and 0 for shoot, kill, gem, hit and GAME OVER.
  **Coverage** (`python -m games.coverage --games dungeon --look classic --clips 3000`,
  F63; % of clips): walk each way 55-60, wall 41, doorway 24, shot 67, kill 22.5, strafe
  43 but held 8+ frames 0.6, come back within the clip 3.4, life lost 2.4, gem 1.3, GAME
  OVER 0.2. Shots and kills are common and still missed (too few pixels, as F31); gems,
  deaths, GAME OVER, coming back and a held A are rare in the data. **B follows the
  key exactly** (no shot without a press), but 32% of presses draw nothing: 21% are a
  shot born inside the wall the hero faces (within its 3 px first step) and removed the
  same frame -- 27% of random keys' presses, who bump walls -- the rest a room sliding,
  3 shots out, point-blank kills, dying (F64).
  **More of the rare clips: `experiment=dungeon_classic_rare`** (F64; not trained yet):
  `MixedClips(keep=..., hold_a=0.5)`, kill 22.5 -> 40%, come back 3.4 -> 12%, life lost
  2.4 -> 8.5%, gem 1.3 -> 6%, GAME OVER 0.2 -> 0.8%, strafe held 0.6 -> 13%, random keys
  still half; 3.7 clips made per clip kept (~25/s a core).

## The run-and-gun (`games/gunner/`)

An original side-scroller in the run-and-gun genre (its own name, sprites and levels;
not a copy of any existing game). You run, jump and shoot; soldiers run at you,
bunkers fire along the ground, pits hold water (or a chasm, icy water, fire). Three
lives, then GAME OVER and the frame freezes. The best jungle model,
`jungle-shape-2x8x8-d512` (from scratch, 17k steps, QK-norm, flex; val 0.0202,
**90/160**, rapid fire 14/16, deaths 6/16; F58), plays in the browser at `docs/gunner/`
(F59). It replaced `gunner-jungle-buttons-dit512x12-causal` step 10k (81/160, F42).
A quarter the size at the same compute, `jungle-size-256x12` (step 45,000 of 50,770; 1e-3
to NaN at 26k, then 5e-4 from 15k, NaN again in the cooldown) has 3x the validation loss
(0.075 vs 0.020) but scores **104/160** on the benchmark (three seeds; 512: 90), almost all
walls (15 vs 2-6) -- F63. Not in the browser.

- **Frame 64 x 96 `uint8`, the explorer's palette and shape**, so 96 tokens a
  2-frame block and the same model fits. Lives top left (yellow medals), one yellow
  pixel per kill top right, GAME OVER banner on the frozen frame
  (`shows_game_over` reads it off pixels, for model frames).
- **12 actions: every key combination**, `action(move, jump, shoot)` = move * 4 +
  jump * 2 + shoot, move 0 none / 1 left / 2 right; names in `ACTION_NAMES`
  (NOOP, S, J, JS, L, ... RJS). The window ORs a tapped jump or shot into what is held.
- **The level is a pure function of (seed, column)** (`level()`), like the explorer's
  map: ground height 1-3 tiles in segments of 4 columns, pits (2 columns inside one
  segment, so both banks are the same height and every pit can be jumped), one-way
  ledges two tiles up, decorations, soldier and bunker spots, each bunker's firing
  phase. Cached as arrays over 256 columns around you. Kills are state: `sent`
  soldiers never come back, shot bunkers stay rubble.
- **Themes: every world its own look and physics, the same rules**
  (`games/gunner/theme.py`, from the shared kit `games/theme.py`). A level's seed
  draws 1-4 zone looks -- sky (bands, stars, a sun or moon), 1-3 parallax layers
  (hills, peaks, dunes, city, forest, spires, waves, mesas, battlements at 1/4, 1/2,
  3/4 speed), ground and ledge textures (12 pattern families), 2 kinds of prop,
  pits of liquid, void or spikes, and the zone's mix of hills, pits, ledges, soldiers
  and bunkers -- plus one cast (a hero whose build and hat vary; enemies that are
  people or mirrored creatures; bunker shape; shots; blasts; lives icon and HUD
  corner) and physics (gravity 0.25-0.45, jump peak 19-26 px, shot speed and
  cooldown, bunker rate, enemy shot speed). Colour roles keep the cast clear of every
  zone's backdrop (`roles(rng, cast)`), tested over 60 worlds. Zones are 48 columns;
  each screen column's sky follows the zone of the ground under it.
- **Styles** (`theme="styles"`, `style_theme`): only the drawing changes. One art style
  per level (no zones, so no transitions), a cast drawn in it, and the jungle's physics
  and level mix in every world; one in ten is the jungle itself. The first frame shows
  the whole style. Median busyness 0.09 over 24 worlds. **Held out:** `styles-heldout`
  draws only from two art directions no training run sees (`games/theme.py`
  HELDOUT_STYLES: an overcast marsh and a stone city by day; `roles()` picks from
  `STYLES` unless one is named, so every existing world is unchanged).
  `benchmarks/gunner-styles` (seen directions, unseen worlds) and
  `benchmarks/gunner-styles-heldout` (unseen directions) test the two kinds of new.
  Best styles model so far: `gunner-styles-keys-dit512x12` (from scratch: key-free
  video 8k, causal continuation 8k, keys 15k, each carried from the last's
  pre-cooldown copy; val 0.135): 50/160 seen, **49/160 held out**, 64/160 jungle --
  runs and walls carry to unseen directions, jump only in the jungle, no shots (F43).
- **One biome** (`theme="jungle"`, or "desert", "snow", "fortress"): the classic cast and
  physics with every zone that biome -- the simplest world, for getting the mechanics
  learned first. `DataConfig.look`, `clip_stream(look=)`, `bench --look jungle`
  (`benchmarks/gunner-jungle`), and the player starts a model in the look it trained on.
- **Classic** (`theme="classic"`, and 1 world in 10 at random): the hand-made jungle,
  desert, snow and fortress (`CLASSIC_BIOMES`): desert flatter with more soldiers,
  snow the most pits, fortress the most ledges and bunkers.
- **Art directions, not random colours** (`games/theme.py` STYLES, weighted to daytime):
  meadow, forest, desert, beach, snow, dusk, night, cave, volcano. Each lists the
  sensible colours for sky, far layers, earth and its surface, the top-down floor,
  liquid, obstacles and hazards, plus its skylines, props, stars and sun. Large areas
  use calm textures only (`calm`, `liquid`); sprites are hand-drawn templates
  recoloured per world (`games/pixelart.py`); detail is always a near shade. Fully
  random colours and patterns were 2-3x busier than the classic looks and hard to
  read (FINDINGS 28); tests keep every game's median busyness under 22%.
- **The model sees palette indices, not RGB**, so variety comes from which index plays
  which part and from shapes, textures and layouts; recolouring an index would change
  nothing it sees. 16 colours = 4 bit planes; 32 would be one more plane.
- **Physics:** run 2 px a frame, jump 3.9 up, gravity 0.35 (peak ~21 px, two tiles),
  integer x. Shots 4 px a frame, at most 3 out. Soldiers 1 px a frame
  toward you, turning at walls, falling into pits. Bunkers fire every 48 frames when
  you are within 80 px. Collisions are pixel-perfect from the drawn placements. A
  lost life: 16 frames of blast, then back where you last stood, blinking 45 frames.
- **Buttons act on the press** (`GunnerConfig.buttons_on_press`, default on): jump on
  the frame A goes down if you're on the ground, fire on the frame B goes down if fewer
  than 3 shots are out; holding does nothing more, so whether a key does anything
  follows from the screen and the keys before it. `jump_held`/`shoot_held` keep the
  last key's buttons; `fired` marks a frame a shot left the gun. The first rule (off:
  held fire repeats every `shot_cooldown` frames, held jump hops again on landing)
  made 4 in 5 recorded B presses do nothing for a reason the frame didn't show
  (FINDINGS 36-37). The bot taps fire (at most every 6 frames).
- **Hidden state** (not in the frame): invulnerability left, bunker timers. The
  running stride is a function of x, so the frame says which leg is out.
- **~140 us a frame drawn with a theme, ~12 us not** (`step(a, render=False)`).
- **Gunner bot:** mostly right (15% of stretches left), shoots what's ahead, turns to
  shoot a soldier closing from behind, jumps walls, pits (from the higher step when a
  pit follows a step down), soldiers too close to shoot and incoming shots. Median
  ~745 frames to GAME OVER over 30 themed worlds. Deaths before the pit fix: pits 39, soldiers
  34 (many are point-blank bunker shots), bullets 17 in 30 games.
- **Clips (`GunnerClips`, `clip_stream`):** a new level per clip, half of them started
  with a random HUD (`random_hud`: 0-60 kills, 1-3 lives), the bot plays 0-900
  frames undrawn, then 32 frames recorded, half with random keys on the clip's own
  game: the direction held ~6 frames, jump and fire tapped (1-2 frames, a press every
  ~24 and ~8 frames). Classic look, 1,500 clips: a fire press fires 80% (2.3 a clip), a
  jump press jumps 53% (the rest mid-air or dying), the hero is airborne 47% of alive
  frames. **Keys change once per 2-frame tubelet** (`clip_stream(key_frames=2)`):
  actions[0] alone, then (actions[2k-1], actions[2k]) equal, because the model adds a
  tubelet's two actions and so can't tell "fire, nothing" from "nothing, fire". A press
  then always lands on a tubelet's first frame. Recording clears the buttons held from
  the lead-in. Benchmark prompts and plans follow the same cadence. Replaying a clip's
  keys on a copy of its game gives its frames exactly (tested). `clip_stream(look="classic")` / `DataConfig(look="classic")` keeps every
  level in the hand-made look and physics. A game over on the way in is kept 10% of the
  time. **~73 clips/s per core** with themes (mixed with the explorer ~103) -- use
  6+ DataLoader workers on an A100.
- **Coverage, 1,500 clips (as `games.mixed` makes them):** every biome ~equally, a
  zone boundary on screen in 23%, shots 69%, kills 19%, bunker hits 12%, deaths 12%
  (pit 6%, hit 6%), respawn blinking 20%, on a ledge 16%, soldiers on screen 36%,
  enemy shots 28%, rubble 27%, running left 51%, game over 12%, lives 3/2/1/0 at
  the start. Without `random_hud` the bot never passed 22 kills (99th percentile
  16) and the tally's second row (24+) never appeared; with it, 28% of clips show it.
  Distance into a level adds nothing else: the level doesn't change with it.
- **Training:** `modal run --detach modal_app.py --run NAME --overrides "game=gunner
  task=world model=dit512x12"` (`game=gunner` sets 64 x 96, 4 planes, 12 actions as 4
  buttons, `predict="data"`; `task=world` causal, clean prefixes, random keys 0.5). A local smoke run (width 64 x 2, batch 4, 200 steps,
  MPS) trains, validates, samples and checkpoints: loss 1.85 -> 0.33, ~73 clips/s.
- **Mechanics benchmark (`games/gunner/bench.py` on the shared `games/bench.py`,
  `benchmarks/gunner-<look>/`):** did the event happen as planned? 10 mechanics x 16 scenarios: run right, run left, wall
  stops you, jump (A tapped), shoot (B tapped), rapid fire (B tapped every 4 frames),
  kill, death, GAME OVER, enemy
  fires. A scenario is 8 real frames, a key plan (24 or 32 frames) and a control plan
  from the same start; `build` keeps one only if the engine shows the mechanic with
  the plan and not the control, and its readers can see it. Readers turn any frame,
  engine's or model's, into the hero's row and facing (the camera holds the hero at
  column 36), shots at the muzzle, lives, kills, enemy shots, ground scroll and GAME
  OVER, by matching the world's own sprites. A scenario passes only if the model
  matches the engine on the plan **and** the control (onsets within 1-3 frames).
  `python -m tiny_world_model.bench CKPT [--set gunner-random] [--gif out.gif]` scores a
  12-action or 20-key model (~90 s on MPS). Sanity: the engine passes 160/160, a
  key-blind model 32/160 (the two no-key mechanics); readers match the engine's state
  (hero row 100%, lives and kills 100% classic). Some random worlds draw the lives icon
  in the sky's colour, invisible to a player too (5% of frames).
- **MPS gotcha (fixed in `train.py`):** `.to(device, non_blocking=True)` of an unpinned
  batch on MPS hung the next `.cpu()` -- the checkpoint save -- forever. Async copies
  are now CUDA-only (pinned memory).

## One model of several games (`games/controller.py`, `games/mixed.py`)

The aim is a general-purpose game world model, so its input is what any game gets: a
controller. **Keys are controller states, the same tokens in every game:** a d-pad
(none, up, down, left, right; one at a time) and buttons A and B, `key = dpad * 4 +
A * 2 + B`, 20 keys, `KEY_NAMES` NONE, B, A, AB, U, ... RAB. On the keyboard: arrows
or WASD, A = Z/Space, B = X/J. What a key does is the game's business:

| controller | explorer | run-and-gun |
|---|---|---|
| d-pad | walk | left/right run, up jumps |
| A | nothing | jump |
| B | nothing | shoot |

- `to_explore` / `to_gunner` turn a key into the game's own action; `from_*` turn a
  bot's action into a key (a bot's jump is A).
- **Mixed clips** (`mixed_stream`, `MixedClips`, `DataConfig(game="explore+gunner")`):
  each clip from one game at random (equal by default), made like that game's own
  clips, then 32 frames by its bot (keys read as the controller) or by random
  controller keys -- every d-pad direction and both buttons, in every game, so "B
  does nothing here" is seen and learned. ~101 clips/s per core.
- **The keys follow F37's rules in every game (F54):** random keys hold the d-pad and
  tap A (every ~16 frames) and B (~8), 1-2 tubelets down (`controller.random_keys`,
  `taps`; `mixed.A_GAP`, `B_GAP`); keys change once per tubelet (`controller.decides`,
  `record(key_frames=2)`); recording lets go of the lead-in's buttons. Measured: a B
  press fires 89% (run-and-gun), 84% (Sky Raid), 92% (Cavern), 66% (Dungeon: 3 slow
  shots out), against 26 / 20 / 34 / 12% of held B frames before. Mixed validation
  losses before 2026-12-01 are not comparable with later ones. Validation (`interleaved`)
  alternates the games. A model needs `actions=20`, 64 x 96, 4 planes.
- **Playing:** `python -m tiny_world_model.play CKPT --game gunner` (or explore, or any
  controller game: dungeon, skyraid, ...) starts a 20-key model on that game's real
  frames; a model trained on one game starts there by itself. The keyboard is the
  controller either way.
- A local smoke run (width 64 x 2, batch 4, 200 steps, MPS) trains, validates,
  samples and checkpoints, and the checkpoint loads in the player.
- How long to train: the explorer from scratch had clean sample frames by step 2,000
  and EMA val 0.69 / 0.45 / 0.27 / 0.21 / 0.153 at 1k / 2k / 5k / 10k / 30k; dino's
  causal fine-tune followed JUMP on time 12/16 by step 2,000. Rollouts were only
  scored against the engine at the end, so "usable" earlier is inferred.

## Training data

`DinoClips` runs a pool of 64 bots per DataLoader worker, each playing its own game.
Each sample picks a random bot and records its next `clip_len` frames, so clips start
at random points in a game and neighbouring samples come from different games. At
startup each bot fast-forwards a random number of frames (a few seconds per worker).

### A batch

`DataLoader(DinoClips(seed=0, clip_len=32), batch_size=64)` yields a dict:

| key | shape | dtype | size | meaning |
|---|---|---|---|---|
| `frames` | `(64, 33, 48, 128)` | `bool` | 13.0 MB | batch × time × height × width |
| `actions` | `(64, 32)` | `int64` | 16 KB | key pressed between frame t and t+1 |
| `done` | `(64, 33)` | `bool` | 2 KB | True from the crash onward |
| `start_tick` | `(64,)` | `int64` | 0.5 KB | frames into its game the clip starts |

`frames[:, t]` + `actions[:, t]` → `frames[:, t+1]`, so the usual split is
inputs `frames[:, :-1]` with `actions`, and targets `frames[:, 1:]`.

### Things that matter when training on it

- **Only ~4.8% of pixels are on.** Predicting an all-empty frame scores ~95% per-pixel
  accuracy. Don't trust plain accuracy; weight on-pixels or score changed pixels.
- **Convert to float on the GPU.** Send the `bool` frames to the device first, then call
  `.float()`. As `float32` a batch is 52 MB instead of 13 MB.
- **Many actions have no effect.** The bot holds JUMP through a whole jump, but only the
  press on the ground does anything. The model has to learn that.
- **`start_tick` is for checking the data, not a model input.**
- About 1 clip in 80 contains a crash at the default noise. A batch of 16 often has none.
- **The bot's keys are a function of what is on screen, so an action-conditioned model
  learns the bot's policy along with the game.** The bot presses JUMP when an obstacle
  comes close and crashes are rare, so in the data "a rock arrives" and "the dino
  jumps" always happen together. Rolled out with NOOP held while a rock approaches --
  where the real game crashes -- the causal model jumps anyway, on the bot's schedule:
  5/16 prompts at step 2,000 and **7/16 at step 6,000**, every one a prompt whose real
  clip has the bot jumping, 6 of the 7 within a frame of the bot's own jump. More
  training on this data makes it *worse*: the model learns the policy better. Only the
  random presses (`max_noise`, 2% by default) separate keys from state. The fix is
  `random_keys`, below, which separates them without costing late-game coverage.
- The stream never ends: count steps, not epochs. Re-iterating the same dataset replays
  the same clips; use another seed (e.g. `DinoClips(seed=1)`) for a fixed validation set.

### The data mix: `max_noise`

Each bot game gets a noise level in `[0, max_noise]`: the per-frame chance of pressing a
random key instead of the scripted one. Random presses cause crashes, and crash-prone
bots keep restarting, so clips pile up in the slow opening. Measured over 3000 clips:

| `max_noise` | clips from late game (>1500 frames) | clips with a crash |
|---|---|---|
| 0.3 | 15% | 6.2% |
| 0.05 | 22% | 2.5% |
| **0.02 (default)** | **35%** | **1.2%** |

After changing bots, noise or game speed, re-measure the `start_tick` spread and crash
rate. It is easy to end up with data that is mostly the first 500 frames.

### The data mix: `random_keys`

The share of clips whose keys ignore the screen (`clip_stream`, `DinoClips`,
`DataConfig.random_keys`, `--random-keys`; default 0). Each such clip is played on a
`deepcopy` of a bot's game with `random_keys()`: a uniformly chosen key held for a
geometric number of frames (mean 6), so jumps still happen. The copy starts wherever
the bot has got to and sees the same obstacles -- the game's randomness does not
depend on the keys. The bot's own game then carries on unrecorded for the same number
of frames, so the copy's crashes never restart it, and coverage does not pile into
the opening the way it does with `max_noise`. Measured over 3,000 clips (seed 7):

| `random_keys` | late game (>1500 frames) | clips with a crash | frames frozen after one | JUMP with an obstacle near vs clear | clips/s, 1 core |
|---|---|---|---|---|---|
| 0 | 26% | 1.6% | 0.7% | 45.8% vs 13.5% | 849 |
| 0.25 | 34% | 10.1% | 4.7% | 42.7% vs 18.1% | 723 |
| 0.5 | 31% | 20.0% | 9.8% | 38.1% vs 23.2% | 644 |
| 1 (random clips only) | 25% | 36.7% | | **32.2% vs 33.9%** | |

"Near" is any on-pixel in the 20 columns in front of the dino at obstacle height. Late
game reads 26% here against 35% in the `max_noise` table at the same setting: the two
were measured on different seeds, and with 64 bots supplying every clip that number
moves a lot between seeds. Read rows of one table against each other, not across.

- **`random_keys=0` leaves the stream byte-identical** (it draws nothing extra from
  the RNG), and `test_the_default_stream_has_not_changed` pins it by hash. That stream
  is also where the validation clips come from, so the validation set -- and every
  validation loss ever recorded -- stays comparable. Validation stays bot-only even
  when training uses random keys.
- If that test fails after a deliberate engine change, update the hash and note that
  validation losses before and after are not comparable.
- **It removes the confound.** Run `dino-dit256x12-causal-rk`: 5k steps from the
  10k causal clean-prefix checkpoint with `--random-keys 0.5`, otherwise unchanged
  (A100, ~$0.60). Scored on 24 prompts taken straight from bots, each keeping a copy
  of its game, so the engine replays what NOOP or JUMP *really* does from there,
  obstacles included: 12 where holding NOOP truly crashes, 12 where it doesn't.
  Crashes are read with `measure.shows_game_over`.

  | | before (bot-only data) | after (`random_keys` 0.5) |
  |---|---|---|
  | NOOP into an obstacle: crashed (should be 12/12) | **0**/12 | **10**/12 |
  | NOOP into an obstacle: jumped over it instead | 9/12 | **0**/12 |
  | NOOP, nothing coming: jumped or crashed (should be 0) | 3/12 | **0**/12 |
  | JUMP held: jumped on time (24 prompts) | 23/24 | **24/24** |
  | JUMP held: crashed (the engine says 3) | 0 | 2 |
  | validation loss, bot-only clips (EMA) | 0.0169 | **0.0161** |

  Before, across 15 situations where the real game crashes, the model never drew a
  crash: it had learned that this dino does not die. After, its crashes mostly land
  within a frame of the true one, usually one frame early (true/model: 6/5, 7/6,
  14/11, 7/6, 16/16, 7/7, 16/15, 19/18, 13/16, 6/4); the two misses neither crash nor
  jump. Training half on random keys cost nothing at modelling the bot's play -- the
  bot-only validation loss went *down*.

### Throughput

Batches of 64 clips of 32 frames, measured on an Apple M-series laptop:

| DataLoader workers | clips/s | frames/s |
|---|---|---|
| 0 | 1,400 | 48,000 |
| 2 (free Colab has 2 cores) | 2,700 | 90,000 |
| 4 | 4,500 | 150,000 |

Not yet measured on Colab, whose CPUs are likely slower.

### Gotchas

- **A run only resumes a checkpoint made by the same model.** `train()` compares the
  model settings saved in the checkpoint with the config and stops with the
  differences if they differ (`check_same_model`); older checkpoints without
  `positions` count as `"learned"`. Use a new `checkpoint.dir` per architecture.
- **Compare runs by the validation loss, never the training loss.** The training loss
  averages over the schedule's noise levels, and noisier levels have a higher loss, so
  changing the schedule moves it with no change in the model. In a small test run the
  training loss read 0.64 while the validation loss of the same model read 0.71.
- **Each DataLoader worker must get its own seed** (see `DinoClips.__iter__`), or every
  worker plays identical games and batches fill with duplicates.
  `test_each_worker_plays_its_own_games` guards this.
- **On macOS, scripts using `num_workers > 0` need `if __name__ == "__main__":`.** Workers
  start fresh Python processes that re-import the script, and code piped in on stdin
  can't be re-imported. Linux and Colab start workers differently and don't need it.

## The model

### Tokens

A 32-frame clip (B, 32, 48, 128) is cut into **2 × 8 × 8 tubelets**: 2 frames × 8 rows
× 8 columns = **128 values per token**, and a 16 × 6 × 16 grid = **1,536 tokens per
clip**, ordered time, row, column. There is no VAE: the clips are already about the
size of one Stable Diffusion latent, and a lossy encoder would blur exactly the pixels
the game rules depend on (the one-pixel gap under the high bird, the 3×5 score
digits). `unpatchify(patchify(x)) == x` exactly.

Dataset clips have one more frame than actions, so the model's 32 frames come from
`DinoClips(clip_len=31)`. `TrainConfig` does this automatically.

### DiT

`DiTConfig()` defaults: **width 128, 8 blocks, 4 heads, 3D RoPE, 2.49M parameters.**
Each 128-value token goes through `Linear(128 → dim)` and full attention over all
1,536 tokens. Blocks are conditioned on the flow time with adaLN-Zero, so an
untrained model outputs exactly zero. A model only works on the clip size it was
built for.

**What it predicts (`DiTConfig.predict`):** `"velocity"` (default; dino) or `"data"`, the
clean tubelet, turned into velocity inside `forward`. Use `"data"` whenever the token is
wider than `dim` -- see "The explorer model" for why velocity fails there.

**Positions (`DiTConfig.positions`):**
- `"rope"` (default): 3D rotary embeddings. Inside attention, queries and keys are
  rotated by angles set by each token's time, row and column, so scores depend only
  on the offset between tokens. A 32-dim head is split **12 / 10 / 10** between time,
  rows and columns (`rope_axis_dims`). **θ = 100**, not the usual 10,000: across a
  16 × 6 × 16 grid, 10,000 would leave most frequencies barely turning. The cos/sin
  tables are buffers rebuilt from the config, not saved in checkpoints.
- `"learned"`: learned time, row and column vectors added to the tokens. The first
  Colab run used this.
- `"both"`: both. RoPE is relative only, while this game has things at fixed absolute
  places (the score top-right, the ground on row 42). Models with only RoPE usually
  learn absolute layout from the grid edges; if the score or ground drift, try this.

Toy comparison (width 64, 2 blocks, 4-frame clips, 800 steps, CPU): validation loss
0.689 with RoPE vs 0.709 learned, same speed. Not yet compared at full size.

Width is a setting, kept separate from the patch size. Width 128 was chosen to start
because at 1,536 tokens most compute is attention between tokens: width 256 costs
about 2.7× more per layer, not 4×. To cut compute, reduce tokens (factorized
space/time attention, fewer frames) before reducing width. A 128 vs 256 comparison
has not been run yet.

**How actions become vectors (`DiTConfig.buttons`):** `""` (every checkpoint before
this): one learned row per action id, so each key combination is learned on its own
(the run-and-gun's "jump" six separate times, J JS LJ LJS RJ RJS). A layout name
(`"gunner"`, `"controller"`, `"explore"`, `"dino"`; `dit.BUTTON_LAYOUTS`) reads each id
as the buttons it holds down and adds one learned vector per button, plus a `known`
vector every real action gets (so "nothing pressed" differs from the null action),
`ButtonEmbedding`. Callers still pass ids 0..actions (actions = null), so training,
`Stream` and the ONNX export are unchanged. `tests/test_buttons.py` checks each layout
against its game's encoding. `modal_app --buttons gunner`. Warm-starting a key-free
model (`init_from`) makes the button vectors fresh parameters (10x lr, no decay).

### Block-causal attention (`DiTConfig.causal`)

Off by default; every checkpoint so far is bidirectional. On, a tubelet-frame's 96
tokens attend to each other and to every earlier tubelet-frame, never a later one: a
lower block-triangle over the 16 time slots, built by `block_causal_mask` and held as
a non-persistent buffer like the RoPE tables (2.4 MB of `bool`).

**Masking the future is what makes the action conditioning load-bearing.** Both arms
warm-started from the 30k bidirectional checkpoint with the action embedding at 10x lr
and no weight decay, 600 steps at batch 8 on MPS, run in one process on the same probe
clips, the same noise and the same batches in the same order, so the mask is the only
difference. The measurement is `action_sensitivity`: the velocity loss with the clip's
own actions against the same clips given another clip's actions.

| at step 600 | bidirectional | block-causal |
|---|---|---|
| loss, right actions, 8 noise levels | 0.0195 | 0.0268 |
| gap, wrong vs right | 0.7% | **6.9%** |
| loss, right actions, 2 noisiest levels | 0.0323 | 0.0417 |
| gap there | 1.9% | **16.4%** |
| that gap in absolute terms | 0.0006 | **0.0068** |
| action embedding norm (from 0.64) | 1.67 | **2.71** |

The relative gap is 8.6x larger and the absolute gap 11x, so it is not an artifact of
dividing into a bigger loss -- a bigger denominator would shrink the percentage. At the
noisiest levels the causal arm was still climbing when the run ended (3.3, 8.1, 7.0,
9.4, 15.9, 16.4% per 100 steps) while the bidirectional one had settled around 1.5-1.9%.
This is the direct test of why a bidirectional model barely needs its actions: seeing
all 32 frames it can read a jump off the frames either side of it, and one JUMP only
moves 1.78% of a clip's pixels. Mask the future and the label is the only way to know.

**A causal model is a worse clip reconstructor, necessarily.** Its loss with the right
actions is 37% higher (0.0268 against 0.0195) because it sees half the context. That is
the price of being rollable, not a regression -- but it means **a causal run and a
bidirectional one can never be compared on validation loss.** Compare causal runs only
with each other. Both arms here also started from weights trained for full attention,
which handicaps the causal one; a from-scratch causal run has not been measured.

- **Causality is per tubelet-frame, not per frame.** A tubelet spans `patch_t = 2`
  frames, so frames 2k and 2k+1 see each other, and the unit generated at a time is a
  2-frame block. Frame-by-frame causality needs `patch_t = 1`, which doubles the
  tokens to 3,072.
- **Nothing but attention mixes tokens, so the mask is the whole guarantee.**
  LayerNorm is per token, adaLN comes from the flow time alone, and each action is
  added only to the tubelet-frame it produces. The test perturbs the last block and
  checks every earlier output is unchanged **to the bit** -- it is, because masked
  pairs get exactly zero weight -- with a bidirectional control beside it that fails
  the same assertion, so the test cannot pass vacuously.
- **Factorized attention takes no mask.** Its space half sits inside one
  tubelet-frame, where causality says nothing, and its time half is a plain triangle
  over 16 tokens, so it uses SDPA's `is_causal` instead.
- **Cost on this laptop: 8-11%** (1.352 -> 1.467 s/step at width 256 x 12, batch 8,
  MPS; 0.57 -> 0.51 steps/s over the 600-step A/B above). An explicit mask rules out the flash kernel, so expect worse on an A100, where
  flash is part of why it beats the T4 by 7.1x. **Measured: 37%** (572 -> ~360 clips/s,
  99.8 -> 62.7 TFLOPS, A100, width 256 x 12, batch 64, compiled). `flops_per_clip`
  still counts every pair on purpose: the masked kernel scores them all and discards
  the future half, so the number stays comparable across `causal`.
- **Causal attention alone does not make a model you can roll forward.** That also
  needs the past at a different noise level from the present -- see "Rolling
  forward" below.

### Rolling forward (`flow.rollout`, `LossConfig.context_prob`)

- **The flow time can be one per tubelet-frame.** `model(x, t)` takes `t` as `(B,)`,
  one level for the clip, or `(B, 16)`, one per tubelet-frame; adaLN then modulates
  each tubelet-frame's tokens with its own time. No new weights, so every checkpoint
  takes either. `(B,)` is the same arithmetic as before. In a causal model, raising
  the last tubelet-frame's noise level leaves every earlier output identical to the
  bit (tested).
- **`rollout(model, prompt, context, actions=...)`** keeps the prompt's first
  `context` tubelet-frames and generates each later one from noise with everything
  before it clean (t = 1), then thresholds it to exact +-1 before moving on, so the
  next step is conditioned on a valid frame, not a blurry estimate of one. Frames
  after the one being made move along with it, as in training, and are discarded.
  Cost: `(16 - context) x steps` forward passes, against `steps` for `sample`; there
  is no KV cache.
- **Train for it with `context_prob`**, the share of clips trained as a rollout
  step: a clean prefix of 1-15 tubelet-frames (uniform), left out of the loss, and
  the rest at the clip's one noise level. The prefix is excluded because at t = 1
  the noise is gone from the input, so the target `x1 - x0` there is unpredictable:
  it would add a floor of 1.0 to the loss and gradients toward nothing.
- **Why not diffusion forcing** (an independent noise level per tubelet-frame): the
  shifted schedule puts only **0.05%** of draws above t = 0.9 (0.002% above 0.95), so
  independent levels would almost never show the model the clean past that rollout
  hands it. A clean prefix shows it exactly that.
- **`validation_loss(..., context=k)`** scores the rollout setting: first `k`
  tubelet-frames clean, loss over the rest. Only compare scores at the same `k`.
- **Measured: rolled-out clips follow JUMP, on time.** Run `dino-dit256x12-causal-ctx`:
  warm-started from the 47,500-step bidirectional model, `--causal --actions 3
  --context-prob 0.5`, 10k steps, batch 64, lr 3e-4 wsd (action embedding at 10x), A100,
  ~$1. Scored on 16 real prompts (8 frames, dino on the ground), rolled forward 24
  frames with JUMP held vs NOOP, same noise. Altitude depends only on the keys, so
  the engine (`measure.play`) gives the exact true trace, and a jump is judged by its
  **onset** -- the first frame at 4 px, which the engine reaches the frame after the
  press. Later readings are not trusted: a rock or bird crossing the dino's columns
  corrupts them.

  | | step 2,000 | step 6,000 | step 10,000 (cooled) |
  |---|---|---|---|
  | JUMP: jumped | 16/16 | 16/16 | 15/16 |
  | JUMP: onset exactly on time | 12 | **14** | **14** |
  | NOOP: jumped anyway (should be 0) | 5 | 7 | 7 |
  | rollout-setting loss, 4 clean tubelet-frames | 0.0173 | 0.0119 | 0.0110 |
  | wrong-actions gap there (noisiest levels) | 20% (73%) | **36% (97%)** | 36% (99%) |

  When it jumps, the arc matches the engine to the pixel (4 7 10 12 ... 7 4 0). The
  NOOP failures are the data confound above, not the model. Rollouts stay clean
  over 12 steps: sprites intact, obstacles scrolling, the score counting. An earlier
  laptop run (800 steps at batch 8) jumped one frame late on most clips; that was
  under-training and was gone by step 2,000.
- Not built yet: noise on the context (GameNGen's fix for drift over long rollouts),
  and showing `context_prob` runs' rollout loss in the training monitor.

### A plan: a curriculum in one run (`TrainConfig.phases`, `configs/plan/`)

`plan=styles_ref` runs the styles curriculum (key-free, then causal continuation, then
keys) as one job instead of three. A plan is `phases` -- each `{name, until, causal,
keys, context_prob, action_dropout, random_keys, look, task}`, None leaving a setting
as it is -- and, usually, a rate drawn point by point: `optim.lr_decay=points`,
`optim.lr_points: [[step, rate], ...]`, straight lines between, flat beyond.
- **The network is built once, in its final form**, so a phase can only change what
  keeps the weights' shapes: the causal mask (`model.causal=true` builds it; a phase
  switches `DiT.causal`), keys (off: every clip trains and validates with the null key;
  the key vectors exist from step 0), the loss and data mix, and the monitor (video or
  world). `check_plan` fails a plan that can't run before training starts.
- **At each phase's start** (`Trainer.enter_phase`) the data loader is rebuilt if
  `random_keys` or the look changed (seed offset by the step) and the validation set
  if the task, mask, keys or look did; **at each phase's end** but the last,
  `checkpoint_<phase>.pt` is kept. A resume lands in the right phase.
- Differences from the three-job way: no cooldown between stages unless the curve
  has one (the jobs threw theirs away anyway); the key vectors are not boosted 10x
  when keys switch on (`fresh_param_lr_mult` applies to warm starts only).
- Tested on a tiny plan (switch steps, keepsakes, mid-plan resume) and the real
  `styles_ref` plan shrunk to 30 steps on MPS. Not yet run at full size.

### Attention kernels (`DiTConfig.attention_kernel`, "sdpa" by default)

How block-causal attention is computed, not what: all three give the same result
(tested), and `check_same_model` ignores the setting, so any checkpoint resumes under
any. `"sdpa"`: one SDPA call with the dense (N, N) bool mask. PyTorch's flash kernel
takes no mask, so on an H100 it dispatches to cuDNN's (`aten::_scaled_dot_product_cudnn_attention`),
which scores the masked half too. `"flex"`: FlexAttention, the mask as a rule
(`q // run >= k // run`), skipping masked tiles; the BlockMask is built per device on first
use (`DiT.attention_mask`); compiled on CUDA. **No CPU backward**, so CPU/MPS training
needs sdpa. `"chunked"`: one unmasked SDPA per tubelet-frame. Measured on an H100 (F57,
GPU-only): flex +10% at 1,536 tokens, +11% with the reference, +41% at 3,072; chunked
+0-6%. Bidirectional models (and a plan's key-free phase) pass no mask and are unchanged.

**What each shape costs (F57, flex, H100, GPU-only):** throughput follows FLOPs per clip
at 21-36% MFU. Against today's 2x8x8 / 512 wide (18.0k frames/s): 16-frame window 18.8k
(no saving a frame), 1x8x8 per-frame tubelets 7.8k, 4x8x8 tubelets or 2x8x16 patches
~36k, 2x16x16 patches 63k, 2x16x16 at 1024 wide (234M params) 28k, 768 wide 10.8k.
Temporal tubelets also set play latency.

**Quality at equal GPU time (F58): keep 2x8x8 at 512.** Three jungle runs of 30 GPU-minutes
from scratch (fed, flex, QK-norm, lr 1e-3): 2x8x16 at 768 wide and 2x16x16 at 1024 wide
were behind at every matched minute (at ~10 min: 0.219 for 2x16x16 against 0.092) and both
diverged (2x16x16 at 5e-4 too, step 8,000); 2x8x8 at 512 never did and became the best
jungle model, `jungle-shape-2x8x8-d512`: val 0.0202, 90/160. Faster per clip is not faster
to a loss. fp16 autocast vs bf16 at the wider tokens is not isolated.

**Timing the GPU alone:** `modal run modal_bench.py --gpu H100 --compile --synthetic
--batch-sizes 64 --overrides "game=gunner task=world model=dit512x12" --variants "A; B"`.
`--synthetic` trains on random clips from a pool (`tiny_world_model.synthetic`; data wait
~0), `--variants` takes ";"-separated override sets (a variant may set `batch_size=`).
Gotcha: many compiled variants in one process hit dynamo's recompile limit (8) and
silently run eager; `time_variants` resets dynamo per variant. Modal may serve an H200
for an `H100` request (same peak, faster memory): the table's last line names the card.

### QK-norm (`DiTConfig.qk_norm`, off by default)

`model.qk_norm=true` puts an RMSNorm with a learned per-dimension scale
(`dit.HeadRMSNorm`) on every head's query and key, before RoPE (`dit.split_heads`, as
SD3 and Flux do), so a query-key score is at most |scale|^2 * sqrt(head_dim) however
large the projections grow. Off, a model has exactly the tensors and outputs it had
before, so every earlier checkpoint loads and computes unchanged. Full attention only;
`grow.widen` refuses it (its scales would need halving). The cached path, `Stream` and
the ONNX export (`web.py` applies it in its own attention loop) all carry it, tested.
Not yet trained: the measured spikes (F45-F46) were not clearly attention-logit growth,
so whether it steadies the 1e-3 key-free stage is the experiment to run.

### A reference frame (`DiTConfig.reference`)

- **What it is:** the clip's first tubelet-frame is one frame of the same game at
  another moment, twice, so a model always has a picture of the world it is in, even
  after the prompt has scrolled out of its window. Run-and-gun only so far:
  `clip_stream(reference=True)` (`reference_frame`: a copy of the level from its start,
  a random HUD, the bot playing 0-900 frames undrawn) puts it in front with the null
  action (12) for both frames; 47 clips/s per core against 68. `configs/game/gunner.yaml`
  passes `model.reference` to the dataset, so `model.reference=true model.frames=34`
  is the whole switch (34 = 2 + a 32-frame clip). `reference="sheet"`
  (`data.dataset.reference=sheet data.stream.reference=sheet`) shows the world's sprite
  sheet instead (`games/gunner/sheet.py`: every sprite in a fixed patch-aligned layout,
  HUD on top, scenery below) before the very same clips -- `skip_reference` draws the
  random numbers a reference frame would, so validation sets match. First run F51.
- **Nothing learned marks it, only RoPE:** it sits `REFERENCE_GAP` = 32 time steps
  before frame 0 (frames at 0..15), an offset no two frames of a window have. It is
  tokenized like any frame. Always clean (t = 1, also when `t` is one time for the
  clip) and never in the loss: the loss and `validation_loss` treat it as a clean prefix
  every clip has, under any rollout prefix (`validation_loss(context=k)` still counts
  real frames).
- **Causal:** it sees only itself, every frame sees it. Bidirectional: it sees
  everything (no mask, to keep flash attention), so its encoding changes when a
  curriculum turns causal.
- **Rolling out:** `Stream` takes it as the prompt's first 2 frames and never drops it;
  as the window slides, `DiT.move_in_time` turns its cached keys along RoPE's time axis
  to stay 32 before the oldest cached frame -- exact, since its keys depend on nothing
  else (tested to 1e-5 at every layer). `with_reference(model, frames, actions)` puts
  a prompt's first frame in front (the benchmark and the player use it). `sample`
  takes `reference=` and holds it clean. Not yet in the ONNX export or `attention.py`.
- First runs: `gunner-ref-{uncond,continue,keys}-dit512x12`, the F40-F43 curriculum
  repeated with the reference (F45-F49). The keys model is the **best run-and-gun styles
  model**: val 0.104 (rollout 0.096) against 0.135, benchmarks 64 / 56 / 67 (seen /
  held-out / jungle) against 50 / 49 / 64, jump in new styles 12/16; still no shots.
- **Painting it:** `python -m tiny_world_model.play CKPT` opens a paint window on the
  reference first (`Painting`, `edit_reference`; E during play). Starting from the
  painted picture alone falls into a frozen GAME OVER in ~5 of 12 worlds -- a still
  picture looks like a game that has ended (F49); T starts from real frames instead.

### Real time: the KV cache (`DiT.forward_block`, `flow.Stream`)

- **The cache is exact.** A tubelet-frame that is final sits at t = 1 and, with
  causal attention, never sees what comes after, so its keys and values never change.
  `forward_block` runs one tubelet-frame (96 tokens) against the cached past and
  returns its velocity plus its own keys and values; it matches the full model's
  velocity for that tubelet-frame to 1e-5 (tested). `Stream` builds on it: prompt it
  with real frames, then `step(keys)` gives the next two frames, with `steps` Euler
  passes plus one pass at t = 1 to cache the result.
- **It slides, without limit.** The cache keeps the last 15 tubelet-frames (a window
  of 16 with the new one, the clip the model trained on) and positions keep counting:
  `rope_tables(..., offset=p)` continues the RoPE formula past 15, and since attention
  depends only on position differences, a slid window equals a fresh clip (tested at
  offset 40). Learned positions can't do this; `forward_block` refuses past 15.
- **4 Euler steps are enough here.** On the 24-prompt crash test, 4 and 8 steps gave
  exactly what 20 gave (NOOP crashes 10/12, no false jumps, JUMP on time 24/24), and
  the frames look the same: thresholding to exact pixels hides the coarser sampling.
- **Measured on an M-series Mac, batch 1, width 256 x 12:**

  | per 2-frame block (30 fps needs < 66.7 ms) | ms |
  |---|---|
  | `rollout`, no cache, 20 steps (20 full 1,536-token passes) | ~860 |
  | full 1,536-token pass, fp32 / fp16 | 43 / 35 |
  | one cached 96-token pass, fp32 / fp16 | 8.3 / 7.4 |
  | `Stream`, 4 steps, end to end (4 passes + cache pass + GPU wait) | **~50** |

  A cached pass is only ~5x cheaper than a full one, not the 16x its arithmetic says:
  at 96 tokens the Mac is limited by launching kernels. A block breaks down as four
  9.2 ms passes, a 9.4 ms cache pass and 7.6 ms waiting for the GPU at `.cpu()`.
- **The window (`play.interactive`), single-threaded.** Each block is started just
  after the previous block's first frame goes up, with the key held then -- or a jump
  tapped since the last block began -- and made one model pass at a time
  (`Stream.work`, a generator) between frame deadlines. `work` hands over the frames
  before the pass that caches them, taking ~9 ms off the critical path.
  Measured headless (SDL dummy display), 30 s of taps every 1.5 s: tap to the dino
  visibly 4 px up **median 98-121 ms**, occasional taps to ~390 ms; every tap made
  while a jump was still possible jumped (the misses crashed 18-63 ms after the tap,
  a rock already touching); frame interval median 33.5 ms, 95th percentile 52-58 ms.
  The real game's lag is 33-67 ms. A real window has not been timed.
- **How it went wrong first, so it isn't repeated:**
  - *Running ahead.* Starting each block as soon as the last one finished kept a
    clean 30 fps, but blocks take ~54 ms and show for 67, so made frames piled up and
    every key landed later the longer you played: 0.23 s after the first tap, 0.9 s
    after 15 s. A frame-rate measurement cannot see this; measure tap-to-response.
  - *Reading only the held key.* A tap that starts and ends between two readings is
    lost; jump taps are latched from KEYDOWN events now.
  - *A worker thread.* Woken by the drawing loop every frame, it took 63 ms a block
    instead of 50 (the GIL switch interval made no difference). The same goes for a
    test harness: a driver thread waking every 5 ms caused stalls of its own.
    Inject test input from the loop itself (wrap `pygame.event.get`).
  - *After a crash* the model shows GAME OVER forever; Space restarts, as in the real
    game. Window prompts start with 64 px of empty runway (`CLEAR_RUNWAY`): a bot's
    prompt can end with a rock a few pixels away, crashing before anyone can react.
- The model itself answers a single 2-frame JUMP with a full jump, as the engine does:
  12/12 prompts, peaks 16-20 px, the same as holding it for 18 frames.

### Released weights (`weights.py`, release `dino-v1`)

- **What `play` downloads by default:** `weights.RELEASED`, the EMA weights of
  `dino-dit256x12-causal-rk` step 5,000 in float16, 29 MB (a training checkpoint is
  232 MB: weights, EMA and AdamW's two moments). Float16 changes nothing here: 8
  rollouts of 32 frames from the same noise and keys were identical to float32, every
  pixel. It is cached in `~/.cache/tiny-world-model` (or `$TINY_WORLD_MODEL_CACHE`),
  written under a `.partial` name and renamed only after its SHA-256 matches.
- **Everything loads with `torch.load(weights_only=True)`**, so a downloaded file can
  carry tensors and settings but no code. Training checkpoints load that way too.
- **Releasing new weights:** `python -m tiny_world_model.weights CKPT out.pt` (prints
  the SHA-256), `gh release create <tag> out.pt`, then point `RELEASED` at the new
  URL and hash. Never replace a file under an existing tag: the pinned hash would
  refuse it, which is the point. A page can't fetch release files cross-origin, so
  the browser version, if built, must serve weights from `docs/` instead.

### In the browser (`docs/play/`, `web.py`)

`python -m tiny_world_model.web [WEIGHTS] docs/play/model` exports what the page loads
(default: the released weights): `model.onnx` (30 MB), `roll.onnx`, `meta.json`, and 48
real 8-frame prompts with clear ground ahead (`prompts.bin`, packed bits). The page runs
ONNX Runtime Web on WebGPU, falling back to the CPU (`?backend=wasm` forces it,
`?steps=N` sets sampling steps; default 4).

- **The cache never leaves the GPU.** WebGPU wants static shapes, so the cache is
  always 15 tubelet-frames wide and `bias` (-1e9) hides slots not filled yet; filled
  slots are always the last ones. `model.onnx` does one Euler step and returns the
  next x, its +-1 threshold, and the new keys and values; `roll.onnx` (no weights)
  drops the oldest tubelet-frame and appends the newest. Outputs stay on the GPU
  (`preferredOutputLocation: "gpu-buffer"`) and feed the next call; only the finished
  frames are read back, once per block. Reading the velocity back every step instead
  cost 75 ms a block against 70.
- **Weights are stored as float16 and cast back on load** (`halve_initializers`): the
  file is 30 MB instead of 59, and exact, since the weights came from the float16
  release.
- **A model over 90 MB is split** (`split_weights`; GitHub refuses files over 100 MB):
  the initializers go to ONNX external-data files `weights-<i>.bin`, listed in
  `meta.json` `weights`, which the page passes to ONNX Runtime as `externalData`
  (`docs/gunner/` does; the others have none). The jungle run-and-gun (512 x 12, 58M
  parameters, QK-norm): 89.6 + 26.7 MB, ~145-190 ms per 2-frame block on WebGPU
  (~10-13 fps), `OnnxStream` 20/20 identical to `Stream`. Its page sends A and B on the press only, once a block,
  and both frames of a block get the same key, as in its training clips.
- **`OnnxStream` is the spec for the JavaScript** and gives exactly `Stream`'s frames
  (72/72 tubelet-frames on the real model, and in `test_web.py`).
- **Check the runtime against the CPU before trusting it.** ONNX Runtime Web 1.22.0
  computed this graph wrong on WebGPU: the new keys off by up to 17 against its own
  CPU backend, and the page drew pure noise. 1.31.1 agrees to ~1e-3 and is what the
  page loads. After changing versions, compare one pass on `webgpu` and `wasm`, and
  look at the frames.
- **Measured** in the app's Chromium on an M-series Mac: 65 ms per 2-frame block on
  WebGPU (29 fps); 410 ms on the CPU (about 5 fps). Tap to the dino 4 px up: median
  100-112 ms. The page adapts its frame rate to the machine, up to 30 fps. 3 sampling
  steps behave exactly like 4 and 20 on the crash test, if a slower machine needs it.

### Long rollouts (`python -m tiny_world_model.play CKPT --record OUT`)

Writes a GIF with a key bar under each frame (key held now; a tape of the last 128)
and a timeline: keys, altitude and sprite height read off the frames against the
engine with the same keys and **no obstacles** (`NO_OBSTACLES`; `measure.play` runs a
real game, whose own rocks crash its dino and flatten the reference), and the score
read off the frames (`measure.read_score`). On `dino-dit256x12-causal-rk`:

- **Keys that ignore the screen (`--keys script`), 600 frames:** every jump and duck
  asked for was made within a frame (6/6, 1/1). Mostly-NOOP keys run into rocks, so
  that was 9 short runs, each ended by a real crash and restarted from a new prompt.
- **A player reading the generated frames (`--keys bot`), 1,800 frames = 60 s:** one
  unbroken run, no crash, 31/31 jumps made within a frame. Frames stay clean for the
  whole minute: sprites intact, ground scrolling, rocks of every shape and the odd
  bird still arriving. The player is `play.Watcher`, which times presses by a speed
  it measures off the screen; it survives 20/20 *real* games to the episode cap, so a
  long run ending would be the model's doing. (With a fixed trigger distance it died
  at frame 104 in 6/10 real games -- check the player before blaming the model.)
- **What drifts is the score, at the hundreds carry.** It reads `00299` then `00200`,
  `00495` then `00400`: the low digits roll over but the hundreds digit does not
  advance, so the score falls back 100. The minute crossed a hundred 7 times and got 2
  wrong (10 backward readings, scores readable in 100% of frames).
- **That is the model, not the sampler, the cache or the long horizon.** From 24 real
  prompts ending at x92-x93, so the carry happens inside one clip, with the bot's own
  keys from the real continuation: the full sampler (`rollout`, no cache, 20 steps)
  got the hundreds digit wrong 4/24, `Stream` at 4 steps 2/24, at 20 steps 1/24 --
  the same within noise. Each carry is a ~1-in-6 to 1-in-20 chance; long runs just
  take more of them. About 1 clip in 9 contains a hundreds carry (11 points per clip
  at the average speed). The tens carry has not been tested this way.
- In the 60-second run birds were rare and the player never had to duck, so ducking
  over long runs is untested.


### Flow matching (`flow.py`)

- Pixels are mapped to **−1 (off) / +1 (on)**: `to_signed`. Generated values are
  thresholded at 0: `to_bool`.
- **t = 0 is noise, t = 1 is data.** `x_t = (1 − t)·noise + t·data`, the model predicts
  velocity `v = data − noise`, loss is MSE. The path is straight (rectified flow).
- **Training noise levels: logit-normal(0, 1), shifted toward noise by 3** (`Schedule`).
  The shift is SD3's: with noise level σ = 1 − t, σ' = 3σ / (1 + 2σ). Clips are large and
  redundant (32 near-identical frames, 95% background), so their layout survives heavy
  noise and gets decided there. 3 comes from SD3's √(size / 16k) rule (√(197k/16k) ≈ 3.5);
  it's a starting point, not tuned.

  | schedule | median t | steps with t < 0.3 |
  |---|---|---|
  | uniform | 0.50 | 30% |
  | logit-normal | 0.50 | 20% |
  | **logit-normal + shift 3 (default)** | **0.25** | **60%** |
- Sampling: 50 Euler steps on a time grid with the same shift (half the steps are below
  t = 0.25), then threshold at 0.
- **`validation_loss`**: the velocity loss on fixed clips (seed 1), fixed noise and 8
  evenly spaced noise levels. Deterministic, and independent of the training schedule.

### Configuration (`config.py`, `configs/`)

Runs are composed with **Hydra**. The schema -- every setting, its type and default --
is the `TrainConfig` dataclass, in sections: `model` (DiTConfig), `data`, `loss`,
`optim`, `eval`, `checkpoint`, and the run itself on top (steps, stop_at, batch_size,
device, amp, compile). `configs/train.yaml` picks one of each **config group** and
anything can be overridden on the command line:

```bash
python -m tiny_world_model.train game=gunner task=world model=dit512x12 \
    data.look=jungle optim.lr=3e-4 steps=60000 checkpoint.dir=runs/jungle
python -m tiny_world_model.train --cfg job game=gunner task=world   # print, don't train
python -m tiny_world_model.train -m model=dit256x12,dit512x12 ...   # a sweep, in turn
```

- **`game/`** (dino, explore, gunner, mix): the clips -- `data.dataset` and
  `data.stream` as Hydra `_target_`s (partial: the trainer adds seed and clip_len) --
  and the model shape they need (height, width, channels, actions, buttons, predict).
  gunner's `data.look` (default jungle) reaches both by interpolation; mix's games are
  `data.dataset.games=[explore,gunner]`.
- **`task/`** (video, world): `eval.task`, a `_target_` (`tasks.VideoTask`,
  `tasks.WorldTask`); world also sets causal, context_prob 0.5 and random_keys 0.5.
- **`model/`**: sizes (dit64x2, dit128x8, dit256x12, dit512x12, dit768x12).
- **`colors/`** (bits, rgb): how a colour game's pixels become planes. `bits` (default)
  leaves the game's 4 planes; `rgb` sets `model.channels=3 model.colors=rgb`. It comes
  after `game` in the defaults, so it wins. Black-and-white dino ignores bits.
- **`experiment/`**: a whole run by name -- game, task, model and every setting it
  changed -- so it can be rerun as `experiment=NAME` (with Modal: `--overrides
  "experiment=NAME"`). It overrides the other groups' picks; command-line overrides
  still win over it. `dungeon_classic`: the dungeon in its classic look, 512 x 12, lr
  5e-4 (`test_an_experiment_is_the_overrides_it_was_launched_with` pins it to the
  launch). Save a run here when it is worth rerunning.
- **`instantiate` builds what comes in kinds** -- the dataset, the fixed-clip stream,
  the task -- so a new game or task is a YAML file, not a branch in the trainer.
- `compose(overrides)` gives the same TrainConfig in Python (tests, Modal). `TrainConfig()`
  with no Hydra is a dino video run (the notebook builds it directly). Checkpoints save
  `asdict(cfg)`; `TrainConfig.from_dict` reads it back, including the flat configs
  saved before the sections existed (`config.FLAT`).
- Gotchas: config dataclasses can't be frozen (OmegaConf makes frozen nodes read-only,
  so overrides fail); a model that doesn't fit its game now fails at the first batch
  ("clips are ..., model expects ..."), not before -- Modal composes locally, so a typo
  in an override still fails before a GPU starts.

### Training (`train.py`)

AdamW (fused on CUDA), peak lr 1e-3 after 500 linear warmup steps. Then `lr_decay`:
- **`"wsd"` (default, warmup-stable-decay):** flat at the peak, then a linear cooldown
  to 10% of it (`min_lr_ratio`) over the last 20% of steps (`cooldown_frac`; steps
  16k–20k of 20k). Chosen because a run can be **extended**: when the cooldown starts,
  `train()` also saves `checkpoint_before_cooldown.pt`. Raising `steps` and calling
  `train()` again on a run that is in or past its cooldown copies `checkpoint.pt` to
  `checkpoint_step<N>.pt`, resumes from the pre-cooldown copy, trains on at the full
  rate and cools down again at the new end. That throws away the cooldown steps
  (20% of the old run) but never trains cooled-down weights at a high rate again.
- **`stop_at`** ends a call at that step without changing the schedule (the lr still
  follows `steps`), so runs of several sizes can share one schedule, pause at the
  same step and be resumed later as if never stopped: the override `stop_at=20000`.
- `"cosine"`: decays over all steps. Shaped by `steps`, so raising `steps` on resume
  jumps the lr back up; `train()` prints a warning when a resume changes the lr.
- `"constant"`: what the first Colab run used (lr 3e-4). Checkpoints without
  `lr_decay` count as constant.

The first Colab run (constant 3e-4, batch 32, learned positions, uniform noise levels) flattened at a training loss of
~0.085 from step ~15k on; a decay at the end is meant to help there.

**The peak is measured at width 256** (20M params, batch 64, compiled, 1,500 steps at
constant lr, compared on validation loss): **1e-3 is clearly best** -- 0.0727, against
0.1178 at 5e-4 and 0.1206 at 3e-4, falling monotonically with no spikes. Width-scaling
arguments (lr proportional to 1/width, which wants ~5e-4 here) predicted the wrong
answer by a wide margin: at this size, on a task with 4.8% of pixels on, they are not
a useful guide, and adaLN-Zero plus grad clipping make the model tolerant of a hot
rate. Measure it with `modal run modal_bench.py --lrs 3e-4,5e-4,1e-3 --steps 1500`
(about $0.40) instead of reasoning about it. Note this ranks *early* progress; a hot
rate leads early, so a close result means "any of these", not a winner.

**The cooldown works at full scale.** In the 30k-step run at width 256 (batch 64,
compiled, lr 1e-3, A100), block-mean validation loss had slowed to +2.4% per 2,500
steps just before the cooldown began at step 24,000, then improved 17.1%, 20.8% and
15.7% over the three blocks after it, finishing at **0.0147 from 0.0331** -- better
than half the pre-cooldown value, from a run that looked close to flat. That is the
first evidence the schedule earns its place; the toy comparison below could not see
it because those runs were still improving when they ended.

**One cooldown is all there is. A second one, from an already-cooled model, buys
nothing.** The same run was continued from its cooled step-30,000 weights at a
constant 1e-4 and then cooled a second time, 1e-4 -> 1e-5. Measured on EMA validation:

| phase | steps | EMA val | change |
|---|---|---|---|
| cooldown 1, 1e-3 -> 1e-4 | 6,000 | 0.0258 -> 0.0146 | **-43.6%** |
| flat at 1e-4 | 8,000 | 0.0146 -> 0.0136 | -6.7% |
| cooldown 2, 1e-4 -> 1e-5 | 9,500 | 0.0136 -> 0.0135 | **-0.6%** |

Compared at equal fractions of their length, cooldown 1 was already -31.7% at the 40%
mark where cooldown 2 was -0.6%, so this is not a slow start but a different regime.
The lesson is that **a cooldown's gain is recovering from the noise floor of the high
rate, not a generic "lower lr is better" effect**: at 1e-3 the weights bounce around a
wide basin and annealing settles them into it; at 1e-4 they are already settled.
Corollary: **don't cut a still-productive flat phase short to reach a second cooldown.**
That was done here and it was the wrong call -- the flat phase was still giving ~1.8%
per 2,000 steps when it was stopped, and the 9,500-step anneal that replaced it gave
0.6% in total.

**Validation noise scales with the learning rate, so the bar for calling a run flat
has to move with it.** Spread of single raw validation readings in the same run:

| phase | mean val | sd | as % of mean |
|---|---|---|---|
| stable 1e-3 | 0.0289 | 0.0084 | **29%** |
| cooldown 1 | 0.0203 | 0.0066 | 33% |
| flat 1e-4 | 0.0146 | 0.0004 | **3%** |

At 1e-3 a single reading wanders by a third of its own value, which is why two point
readings 5,000 steps apart say nothing and 2,500-step block means are the minimum unit
of evidence. At 1e-4 the same block mean is good to about 1%, so a 3%-per-block
flattening threshold tuned for the 1e-3 phase fires on noise-free data that is still
improving. It did, twice.

**Not yet shown
to help (at toy scale):** a toy comparison (width 64, 2 blocks, 4-frame clips, 2,000 steps, CPU, one
seed) ended with EMA validation losses of 0.653 constant 6e-4, 0.656 constant 1e-3,
0.659 cosine 1e-3 and 0.667 cosine 6e-4, all within the ~0.01 the val loss moves
between checks; those runs were still improving, where a decay can't help. The 1e-3
peak was ahead early (0.717 vs 0.762 at step 333) and never spiked. In the same runs the EMA
beat the raw weights at the end by 0.006–0.011 with a constant lr, by 0.003 with cosine
1e-3, and not at all with cosine 6e-4 (0.667 both): a low learning rate already averages out the
step-to-step noise the EMA removes, so expect the green and orange val lines to
meet during the cooldown. Grad clip 1.0,
batch 64. Every 250 steps it computes the validation loss for both the trained and the
EMA weights; both are plotted with the training loss.
**Two tasks, two monitors (`tasks.py`, `EvalConfig.task`).** A *video* run is
validated on whole clips at 8 noise levels and its GIFs are clips from noise. A *world*
run (auto: causal with `context_prob > 0`) is validated on that and on the rollout
setting (`val_rollout`: the first `rollout_prompt` frames clean, loss on the rest), and
its GIFs roll the EMA model out from 8 real frames with `Stream` at `rollout_steps` (4,
as played), real clip beside model, keys drawn under every frame. The old monitor
sampled every model from noise -- a task a playable model never runs -- so its GIFs
showed a shuffling world while play was steady.

**Every run's curves are in TensorBoard, live (`history.py`):**
`tensorboard --logdir <run folder>/tb` (on Modal: `python modal_board.py RUN`). Each
run of the lineage is its own TensorBoard run (`0-gunner-classic`, `1-gunner-jungle`,
...) on one step axis, each its own colour; the smoothing slider is how to tell
whether a noisy curve is still falling. Sections: loss, val (val/rollout, raw and
EMA), optim (lr, grad norm mean/max, fp16-skipped steps), speed; "Custom Scalars"
puts val against its EMA and grad mean against max; "Text" has the config. When a
run starts, the trainer deletes `tb/` and rebuilds it from the saved histories (the
record), then adds each log line as it comes; the writer flushes every 20 s and at
each checkpoint. A resumed or rewound run therefore never shows a step twice.

**Every run also draws its curves into `losses.png`.** Each log line --
train loss, learning rate, gradient norm before clipping (mean and max over the log
window, plus how many fp16-overflow steps GradScaler skipped), clips/s, GPU busy, the
validation losses -- goes into the run's `history`, saved in every checkpoint. A run
warm-started with `checkpoint.init_from` also saves its parent's history and the
parent's own `lineage` (each with the step the next run started from), so the curves
of every run behind a set of weights travel with them. At each checkpoint save the
trainer writes `losses.png` and `history.json` (the same curves, kilobytes, to fetch
from Modal without the checkpoint) into the run folder: six panels -- train loss,
validation and rollout loss (raw and EMA), lr, grad norm against the clip, throughput
-- on one step axis counted from the start of the oldest run, a band per run.
`python -m tiny_world_model.history CKPT|RUN_DIR|history.json [--out PNG]` redraws it.
- A rewound run (extended past a wsd cooldown) resumes the history of the copy it
  rewinds to; the discarded cooldown's curves stay in `checkpoint_cooled_step<N>.pt`.
- Checkpoints from before this (every run up to 2026-11-30) have no history; `--log
  RUN=FILE` fills a run's curves from its `PrintMonitor` lines. `modal app logs`
  only returns the last ~100 lines, so for those runs most of the curve is gone. One
  without a saved lineage still finds its parent through `init_from` if that file
  exists (`history.ancestors`), so resuming such a run draws the parent's band.
- A plot that fails (no matplotlib) prints one warning and never stops the run. Don't
  move history to a per-step write: it is appended at log time only, no GPU sync.

**Samples always come from an EMA of the weights**, drawn from the same fixed noise each
time so progress is comparable. The EMA decay warms up as `min(0.999, (1+n)/(10+n))`
over its n updates (see the gotcha below). The samples panel shows the fraction of
pixels on: real clips are ~5%, and ~50% means the samples are still noise. fp16 autocast + GradScaler on CUDA
(the T4 has no fast bf16); full precision elsewhere. With `checkpoint.dir` set, it saves
every `checkpoint.every` steps (write, then rename) and resumes automatically; the data
seed is offset by the resume step so resumed runs don't replay the same clips.

**A warm start continues; it doesn't shake (`checkpoint.carry`, default "all").** Started
from another run's checkpoint (`checkpoint.init_from`), a run carries the parent's AdamW
state (moments, matched by tensor name and shape; `optimizer_state_by_name` reads them
back through `group_order`, the same order the optimizer saved them in), its EMA and
update count, and its GradScaler; the learning rate starts at the parent's last rate and
ramps to the new peak over `optim.warmup_steps` (`lr_at(step, cfg, start)`; the start is
saved as `start_lr` and survives resumes). A parent that had started cooling down is
continued from its `checkpoint_before_cooldown.pt` (`from_before_cooldown`). Tensors
the parent lacks start fresh. `carry="weights"` is the old way -- weights only, fresh
optimizer and EMA, warmup from 0 -- for a change of task (bidirectional to causal,
adding keys). Measured on a toy (parent 1,500 steps): carried, validation went on
0.644 -> 0.644 -> 0.643; weights-only bumped 0.652 -> 0.676. After a 60-step parent the
carried child was *slower*: young moments still hold early, large gradients, so steps
come out small -- carry from parents trained well past AdamW's ~1,000-step memory.

**A diverged run stops itself (`optim.nan_patience`, default 3).** When the weights stop
being finite, or the logged loss is NaN/inf in 3 log lines in a row, the trainer raises
`Diverged` and ends the run -- before training on (and billing) dead weights or saving
them over a good checkpoint; it prints the last good checkpoint's step. A lone NaN log
line is fp16 overflow the GradScaler skipped, and passes. The weights are read (one norm
per tensor) only after a bad loss line and before each checkpoint save. The 3e-3 styles
run went NaN at step 1,400 and trained on to 5,000; this would have stopped it by 2,100.

**Keeping the GPU busy.** The loop is written so the CPU never waits for the GPU
between steps: the running loss stays on the device and is read only at log time;
fused AdamW checks fp16 overflow on the GPU (otherwise `GradScaler.step` reads it back
every step); the EMA is one `torch._foreach_lerp_` instead of a launch per tensor.
**Don't add a per-step `.item()`, `print(loss)` or other GPU→CPU read** to the loop.
`TrainConfig(compile=True)` runs the model through `torch.compile` (checkpoints still
save the uncompiled weights). Each log reports GPU busy % (nvidia-smi) and peak memory,
plotted on the speed panel. **GPU busy is not a utilisation reading:** it is sampled just
after the log line waits for the GPU, and read 0% in ~1 window in 6 of the plan run
whatever the speed (F55). Use TFLOPS against the card's peak (MFU) and `data wait`.

**`data wait` (every log line, `data_wait_pct`):** the share of the window's training
time the loop sat in `next(batches)`. The GPU works through what is queued meanwhile,
so it is an upper bound on GPU idle: near 0, data is not the limit.

**Profiling the real loop (`TrainConfig.profile`, off by default):** `profile.at=300`
runs `torch.profiler` (CPU, and CUDA on a GPU) over `profile.steps` (5) steps from 300,
after `profile.warmup` (2) steps thrown away, and writes `profile/trace_step300.json.gz`
(the timeline: open in ui.perfetto.dev) and `profile/kernels_step300.txt` (ops by device
time, also printed to the log) into the run folder. Each recorded step is named
`train step N` in the timeline. Everything the loop does is in it: the loader, the
compiled model, the optimizer, the EMA, and any validation that falls in the window.
A run that ends inside the window writes nothing. On Modal: `--overrides "... profile.at=300
stop_at=310"` with a fresh `--run` (a few minutes). `modal_bench.py --trace`, a separate
uncompiled copy of the step, is gone.

### Measured speeds

| What | Where | Speed |
|---|---|---|
| Data generation | 1 CPU core | ~1,400 clips/s |
| Training, width 128 | Apple M-series GPU (MPS) | **~13 clips/s**, flat for batch 8–32, fp32/bf16/fp16 alike |
| Training, width 128 | Colab T4, batch 32, fp16 | **~100 clips/s** (~3 steps/s; 20k steps ≈ 1.8 h) |
| Training, width 128 | Colab T4, batch 64, fused AdamW, no per-step sync | not measured yet |
| Training, width 128 | Modal T4, batch 64, fp16 | **~115 clips/s**, 5.0 TFLOPS (7.7% of peak), 5.9 GB |
| Training, width 128 | Modal A100-40GB, batch 64 | **~816 clips/s**, 35.8 TFLOPS (11%), 6.1 GB |
| Training, width 512 x 12 | Modal A100, batch 64 | ~160 clips/s, 83.8 TFLOPS (27%), 34.9 GB |
| Training, width 512 x 12 | Modal A100, batch 64, **compiled** | ~265 clips/s, **138 TFLOPS (44%)**, 27.1 GB |
| Training, width 256 x 12 | Modal A100, batch 64, compiled | **~572 clips/s**, 99.8 TFLOPS (32%), 13.6 GB |
| Training, width 256 x 12, block-causal | Modal A100, batch 64, compiled | ~360 clips/s, 62.7 TFLOPS (20%), 12.9 GB |
| Training, explorer, width 256 x 12, block-causal | Modal A100, batch 64, compiled, 4 workers | ~293 clips/s, ~51 TFLOPS, 14.0 GB |

Training is model-bound everywhere: 2 data workers make ~2,700 clips/s, more than any
of these consume. The Mac is only good for checking that things run.

### What actually limits the step (measured, A100, 512 x 12, uncompiled)

A kernel trace (then `modal_bench.py --trace`; now `profile.at=` on a real run) puts **~63% of CUDA time in
elementwise work and copies** -- `aten::mul` 16%, `aten::copy_` 13% over 10,540 calls,
plus three elementwise kernels at 8.6/8.5/7.6% -- against 23% in the matmuls and 21%
in attention. The model is memory-bound, not FLOPs-bound, which is why:

- **`compile=True` is worth 1.65x** (160 -> 265 clips/s, 27% -> 44% MFU) **and 22% less
  memory**, because Inductor fuses those chains and saves fewer intermediates.
  `torch._dynamo.explain` reports zero graph breaks, so it gets the whole forward.
- **Factorized attention did not pay off at width 256.** Compiled, it ran 372 clips/s
  at 45.7 TFLOPS, against 303 clips/s at **52.9** TFLOPS for full attention *without*
  compile. It cuts FLOPs 1.42x but drops efficiency: two transposes per block, and
  96- and 16-token attentions are too small to use the card well. It also carries 38%
  more parameters (20.1M vs 14.5M). Treat it as a width-128 idea; from 256 up, full
  attention wins.
- **Width raises utilization; batch does not.** Going 128 -> 512 wide took MFU from 11%
  to 27%; going batch 64 -> 256 at width 128 moved it only 35.8 -> 39.3 TFLOPS, and
  batch 512 runs out of memory on a 40 GB card. Once compiled, batch 32 and 64 are
  within 2% of each other. There is no reason to train at a large batch here, which
  also avoids having to re-tune the learning rate for it.
- **Flash attention needs sm80+, so the T4 never had it** (the trace shows
  `pytorch_flash::flash_fwd_kernel` on the A100). That is part of why the A100 is 7.1x
  the T4 at the same config rather than the ~3x its specs suggest -- though that
  measurement also changed head_dim from 32 to 64, so the split is not isolated.
- Activation memory is close to `29 * batch * num_tokens * dim * 2 bytes * depth`
  (about 40% more for factorized attention). That predicted every measured peak above
  within 3%, so new shapes can be sized without renting a GPU to find out.

At $2.10/h an A100 is both faster **and cheaper per run** than a $0.59/h T4: 20k steps
of width 128 costs $0.92 there against $1.82 on the T4. Modal sometimes serves an
A100-80GB for an `A100-40GB` request, which bills at the higher rate.

### Gotchas

- **A run only resumes a checkpoint made by the same model.** `train()` compares the
  model settings saved in the checkpoint with the config and stops with the
  differences if they differ (`check_same_model`); older checkpoints without
  `positions` count as `"learned"`. Use a new `checkpoint.dir` per architecture.
- **Keep old checkpoints: a loss spike is only recoverable if one survives.** The 30k
  run at width 256 spiked at step ~8,250 (train loss 0.027 -> 0.060 in one window,
  validation 0.037 -> 0.128) with no NaN and no scaler trouble -- plain optimizer
  instability at lr 1e-3, which a 1,500-step lr probe cannot see. The weights mostly
  recovered but **the EMA did not**: 0.031 -> 0.236, still 0.205 some 750 steps later,
  so every sample GIF after a spike looks far worse than the model really is.
  `checkpoint.pt` is overwritten every `checkpoint.every` steps, so by the time a spike
  shows up in the validation loss the checkpoint from before it is gone.
  `checkpoint.keep` (default 5) keeps numbered copies; to rewind, copy one over
  `checkpoint.pt` and start the run again, with `reset_ema=True` if the EMA was hit.
  The cooldown keepsake is `checkpoint_cooled_step<N>.pt`, so pruning spares it.
- **Compare runs by the validation loss, never the training loss.** The training loss
  averages over the schedule's noise levels, and noisier levels have a higher loss, so
  changing the schedule moves it with no change in the model. In a small test run the
  training loss read 0.64 while the validation loss of the same model read 0.71.
- **An EMA with a fixed 0.999 decay from step 0 makes samples look like pure noise**
  (~50% of pixels on, no structure) for thousands of steps, even while the loss falls
  normally. It still holds 0.999ⁿ of the untrained model (37% at step 1,000), whose
  output layer is zero, so its velocities are too small to move samples off the noise.
  The first Colab run hit this at step 1,000. Fixed with the decay warmup; resuming a
  checkpoint saved before the fix (no `ema_updates` key) restarts the EMA from the
  trained weights, and `CheckpointConfig(reset_ema=True)` forces that.
- **Don't judge samples by "% of pixels matching".** ~95% of pixels are background, so
  an empty frame already matches ~95%. Look at the samples, or measure how many
  *on* pixels are reproduced.
- **Early in training the model learns the layout first:** the ground line, the dots
  under it and digit-like marks in the score corner. The dino and obstacles come later.
  After 510 steps on 8 clips (MPS) there was layout but no dino. That is expected, not
  a bug.
- The first `clips_per_sec` reading in each run is low: it includes the DataLoader
  workers fast-forwarding their bots at startup.
- Outside a notebook, `IPython.display.display(..., display_id=True)` returns `None`.
  `LiveMonitor` creates `DisplayHandle`s directly so it also runs in tests.

## Commands

```bash
source .venv/bin/activate
uv pip install -e ".[play,train,modal,notebook,dev]"
pytest -q
ruff check .
python -m games.dino.play
python -m games.explore.play
python -m tiny_world_model.play            # the released weights, downloaded once
python -m tiny_world_model.play CKPT       # a training checkpoint or exported weights
python -m tiny_world_model.play CKPT --record artifacts/rollouts/run --frames 1800 --keys bot
```

## Modal

The other way to train: submit a job to a GPU on Modal and close the laptop, instead
of keeping a Colab tab alive. Needs the `modal` extra and `modal setup` once (it opens
a browser; the token lands in `~/.modal.toml`).

```bash
modal run --detach modal_app.py --run dino-dit128-rope   # submit; prints a dashboard link
modal run --detach modal_app.py --run jungle --gpu H100 --cpu 12 --overrides "game=gunner task=world model=dit512x12 data.workers=11 compile=true"
modal app list                                           # running apps, with ids
modal app logs ap-XXXX -f                                # follow a detached run
modal app stop ap-XXXX                                   # kill it
modal volume get tiny-world-model runs/dino-dit128-rope artifacts/
```

- **Everything lives on one Modal volume**, `tiny-world-model`, mounted at `/vol`, one
  folder per run under `/vol/runs/<name>/`. `train()` resumes by itself, so re-running
  the same command after a crash (or to extend `steps`) picks up the last checkpoint.
  A run only resumes a checkpoint from the same model, so a new architecture needs a
  new `--run`.
- **`--detach` or it dies with the terminal.** Without it, Ctrl-C (or a dropped
  connection) stops the container. **And the job is spawned, not awaited:** a call made
  with `.remote()` belonged to the local `modal run` process, and when that went quiet
  (the laptop lid closed, the Mac asleep) Modal cancelled the run even with `--detach`
  -- twice, the second time at step 21,450 of 31,000. The entrypoint now `.spawn()`s the
  training call and returns at once; follow it with `modal app logs <app id> -f`.
  `--wait` keeps the old blocking behaviour.
- **Settings are Hydra overrides** (`--overrides "game=gunner task=world
  loss.schedule.shift=1.0 eval.val_every=1000"`), composed from `configs/` on your
  machine and sent to the container as a finished config, so a typo fails before a GPU
  starts (`test_modal_app.py`). The flags are only the machine: `--run`, `--gpu`,
  `--cpu`, `--timeout-hours`. Runs launched before Hydra used one flag per setting;
  their commands in FINDINGS are history.
- **The image is built from `uv_pip_install`, not from `pyproject.toml`**: torch, numpy
  and Pillow, mirroring the `train` extra, plus hydra-core, and matplotlib with
  tensorboard (each in its own layer). The repo itself isn't installed; `games` and
  `tiny_world_model` are copied in at container startup (`add_local_python_source`,
  `copy=False`), so editing them doesn't rebuild the ~3 GB torch layer. Local code is
  what runs — unlike Colab, nothing is cloned, so changes need no push.
- **GPU: `--gpu` takes `T4`, `L4`, `A10`, `L40S`, `A100-40GB`, `A100-80GB`, `H100`, …**
  `T4` is the default and the only one measured so far: 115 clips/s at batch 64, which
  is what Colab's T4 does. It runs at **100% GPU busy and 5.9 GB**, so the model does
  fill a T4 and a faster card should actually help — don't assume a 2.5M-parameter
  model is too small to benefit. Nothing else is measured.
- **The `gpu=` in the `@app.function` decorator is what Modal checks entitlement
  against**, when the app is created and before `--gpu`/`with_options` applies. Asking
  for a GPU the account can't use fails there with that GPU's name, whatever `--gpu`
  says, so the decorator holds the least demanding GPU (`T4`). GPUs above the free
  tier need a payment method on the Modal account.
- **Watch a run's curves live with `python modal_board.py RUN [RUN...]`:** it copies
  each run's `runs/<run>/tb` from the volume to `artifacts/tb/<run>` every 60 s (new or
  grown files only; it deletes what the run removed) and serves TensorBoard on
  http://localhost:6006. It only reads the volume: nothing runs on Modal. Runs started
  before 2026-11-30 have no `tb/`. A static `losses.png` sits in the run folder too.
- **Samples are GIFs in the run folder.** `GifMonitor` prints the same lines as `PrintMonitor` and
  writes `samples_<step>.gif` next to the checkpoint, then commits the volume so they
  show up in `modal volume ls` mid-run.
- `--timeout-hours` defaults to 24, Modal's maximum. A longer run means re-submitting,
  which resumes.

## Colab

Open `notebooks/train_dino_dit.ipynb` in Colab (it clones the public repo, so pushed
code is what runs there). It installs with plain `pip install -e .`, no extras: keep
`torch` out of the hard dependencies (it lives in the `train` extra), since Colab ships
its own CUDA build and installing a second one breaks the runtime. Colab already has
Pillow, matplotlib and IPython. Checkpoints and sample GIFs go to Google Drive.

**Colab's runtime (late 2026) is Python 3.13 with IPython 7.34**, and that IPython's
`%load_ext autoreload` crashes with `No module named 'imp'` (Python 3.12 removed `imp`).
The notebook tries autoreload and falls back to telling you to restart the session
after pulling new code. Notebook code must work on IPython 7.34: test it with a
Python 3.13 venv and `ipython==7.34.0`, running cells as scripts via `ipython file.py`.
