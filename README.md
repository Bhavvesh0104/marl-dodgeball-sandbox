# MARL Dodgeball Sandbox

Watch six agents play 3v3 dodgeball in Unity 6. Compare two training methods as wind, floor friction and movable cover change the court. One combines behavioural cloning with proximal policy optimization (BC+PPO). The baseline starts from a fetch checkpoint trained with imitation, then uses PPO alone. Unity Sentis runs all four frozen ONNX policies on the CPU in your browser.

[Open the live sandbox](https://bhavvesh0104.github.io/marl-dodgeball-sandbox/)

In the frozen evaluation, Final BC+PPO won **34 of 36 rounds** against Final PPO under trained-range physics and **17 of 18** under held-out conditions. Against two scripted opponents, both Final teams earned less than 40% of points in every condition.

![Final BC+PPO and Final PPO tied at one point each, with wind, friction, cover, and browser telemetry visible](docs/images/live-match.png)

## How a match works

1. Choose a policy for each team. Blue defaults to Final BC+PPO and Green to Final PPO.
2. Set a score limit from 1 to 25 and a time limit from 15 to 300 seconds. The defaults are 5 points and 90 seconds. Wind and friction share one switch. Cover boxes have a separate switch. Both start enabled.
3. Press **Play**. Players stay on their half of the court, but balls cross the divider. Each valid hit scores one team point. The match ends when a team reaches the target or time runs out.
4. Check the team totals, six-player leaderboard, frame rate, decision time, and JavaScript heap. **Rematch** resets the score and keeps the settings.

| Checkpoint | BC+PPO option | PPO option | Last training stage |
| --- | --- | --- | --- |
| Base | Base BC+PPO | Base PPO | Stage 6, clean 3v3 |
| Final | Final BC+PPO | Final PPO | Stage 8, wind, variable friction, and movable cover |

BC+PPO used scripted demonstrations alongside PPO updates. Neither team learns during a browser match.

## Local quick start

Use Python 3 to serve the release over HTTP and open it in a browser with WebGL 2 support.

```sh
git clone https://github.com/bhavvesh0104/marl-dodgeball-sandbox.git
cd marl-dodgeball-sandbox
python -m http.server 8000 --bind 127.0.0.1
```

Open [the local sandbox](http://127.0.0.1:8000/). The release includes the policies. Running a match requires no Unity installation or separate inference server.

This repository contains the compiled application and browser interface. Rebuilding the Unity project, retraining policies, and repeating the full evaluation require source files and experiment data outside this checkout.

To check the build, play the default Final matchup and confirm the telemetry updates. Compare the team scores with the six-player leaderboard. Select **Rematch** and check that both scores reset. Return to setup and run the two Base policies.

## System architecture

```mermaid
flowchart LR
    A[9 Unity arenas] --> B[ML-Agents training]
    B --> C[Frozen evaluation]
    C --> D[ONNX export and action checks]
    D --> E[Sentis CPU inference in the browser]
```

| Layer | Implementation |
| --- | --- |
| Simulation | Unity 6000.5.9f1, fixed-step rigid-body physics |
| Offline training | ML-Agents 4.1.0, Python 3.10.12, PyTorch 2.2.2, CUDA 12.1 on an NVIDIA RTX 3050 with 6 GB |
| Policy | Feedforward actor-critic MLP with three hidden layers of 256 units each |
| Browser runtime | IL2CPP and Emscripten compile the game to WebAssembly. WebGL 2 renders the court. |
| Inference | Unity Inference Engine 2.6.1 (Sentis), CPU backend |
| Interface | HTML, CSS, and JavaScript on GitHub Pages. A Unity bridge passes in settings and returns scores and timing data. |

### Observation and action space

Each agent receives 382 numbers per decision. The same slots carry the same information across all nine stages. Unused slots take neutral values so a checkpoint can move from a drill into a larger game. The policy receives no camera images.

| Observation block | Values |
| --- | ---: |
| 48 rays, each with distance and indicators for wall, player, ball, and box | 240 |
| Own motion, possession, timing, and action eligibility | 18 |
| Two teammates and three opponents | 45 |
| Four balls | 64 |
| Floor friction and two horizontal wind components | 3 |
| Cover and additional state | 12 |
| **Total** | **382** |

The policy selects one option per discrete branch. Masks exclude illegal choices, including shooting without possession or clearance.

| Branch | Options | Control |
| --- | ---: | --- |
| Forward/backward | 3 | Hold, advance, retreat |
| Strafe | 3 | Hold, left, right |
| Turn | 3 | Hold heading, left, right |
| Pitch | 3 | Masked. The controller sets elevation. |
| Throw speed | 3 | Masked. The controller sets release speed. |
| Dash | 5 | None, forward, backward, left, right |
| Shoot | 2 | Hold or release |

### Training and browser inference

Nine arenas collected experience in parallel. Each arena restricted sensing and scoring to its own players and objects. From Stage 5 onward, agents faced earlier policies from a ten-model pool, with a 50% chance of facing the most recent model in the pool.

The browser loads the Stage 6 and Stage 8 checkpoints for each training method. Sentis runs all six agents on the CPU without a remote inference service or browser compute shaders.

<details>
<summary>Training settings by stage</summary>

All stages used a discount factor of 0.997, generalized advantage estimation with lambda 0.95, PPO clipping at 0.2, and three optimization epochs per update.

| Stage | Horizon | Batch | Buffer | Learning rate | Entropy weight | BC strength for BC+PPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 256 | 4,096 | 0.00030 | 0.015 | 0.30 |
| 1 to 2 | 128 | 256 | 4,096 | 0.00030 | 0.005 | 0.30 |
| 3 | 128 | 256 | 4,096 | 0.00030 | 0.005 | 0.40 |
| 4 | 256 | 512 | 8,192 | 0.00025 | 0.005 | 0.20 |
| 5 | 256 | 1,024 | 16,384 | 0.00020 | 0.003 | 0.20 |
| 6 | 256 | 2,048 | 40,960 | 0.00015 | 0.003 | 0.20 |
| 7 to 8 | 256 | 2,048 | 40,960 | 0.00010 | 0.003 | 0.20 |

BC used three epochs per update. Its batch size increased from 256 to 512 at Stage 4. The number of demonstration samples per update matched the buffer sizes above.

</details>

## Engineering decisions

- An early survival drill rewarded agents for trapping the ball out of reach. The revised environment penalizes expired possession and records deliberate releases, hits, and access to loose balls separately.
- A manual release requires a legal target within a 35° half-angle cone. Wind, cover, and target motion can still cause a miss.
- Walls have no friction. Removing the inward component of movement and dashes lets players slide along walls. A player stuck in a corner receives a 0.3 m recovery displacement.
- The match controller counts each hit once. The thrower earns a training reward of 1.00 and each active teammate earns 0.20 in 3v3.
- The tensor disposal guard checks that backing storage exists before accessing it. This fixed an access fault during browser match cleanup.

<details>
<summary>Training reward defaults</summary>

| Event | Reward |
| --- | ---: |
| Eligible pickup, subject to stage caps | +0.10 |
| Accepted hit, thrower | +1.00 |
| Accepted hit, each other active teammate in 3v3 | +0.20 |
| Hit conceded by the player | -0.50 |
| Resolved miss | 0 |
| Expired possession in a dummy drill | -0.25 |
| Expired possession in contested play | -0.15 |
| Final-stage win | 1 + 0.5 × fraction of time left |
| Loss | -1.00 |
| Draw | -0.30 |

</details>

## Training curriculum

Both training runs followed the same nine stages. Step counts cover the full budget charged to each stage, even when the selected checkpoint came from earlier in the run.

| Stage | Task | BC+PPO steps | PPO steps |
| ---: | --- | ---: | ---: |
| 0 | Fetch and score against a passive target | 120,000 | 560,000 |
| 1 | Near-angle aiming | 60,000 | 60,000 |
| 2 | Full-angle aiming | 60,000 | 120,000 |
| 3 | Reacquire a ball after each throw | 780,000 | 900,000 |
| 4 | Duel a turret that returns fire | 1,500,000 | 150,000 |
| 5 | Contested 1v1 with historical self-play | 300,000 | 300,000 |
| 6 | Clean 3v3, five-point target, Base checkpoints | 750,000 | 750,000 |
| 7 | Add wind and variable floor friction | 1,200,000 | 1,200,000 |
| 8 | Add movable cover, Final checkpoints | 1,200,000 | 1,200,000 |
| | **Total** | **5.97M** | **5.24M** |

### Training budget

BC+PPO used fewer steps through Stage 3. At Stage 4 it spent 1.50M steps without meeting the selection criteria. It finished the curriculum 730,000 steps above PPO.

![Cumulative training steps cross at the turret duel and finish at 5.97M for BC+PPO and 5.24M for PPO](docs/images/training-steps.png)

<details>
<summary>What counts toward the training budget</summary>

The totals count each stage once, including assigned recovery runs and earlier BC+PPO checkpoints retested in the unified environment. Stage 7 PPO used 1.20M steps even though training continued to Stage 8 from its 600,000-step checkpoint.

The totals exclude demonstration collection and earlier standalone 1v1 experiments. They also exclude separate Stage 6 recovery counters of 300,000 BC+PPO steps and 600,000 PPO steps. Including those counters gives 6.27M and 5.84M steps respectively. Step counts measure environment interactions. They exclude elapsed training time.

</details>

## Evaluation methodology

Checkpoint selection used Set A (seed `20261207`). Stages 7 and 8 required at least 55% point share, at most 20% ball starvation, and at most 5% persistent movement blockage. Neither Final checkpoint met all three criteria. Both advanced provisionally.

Set C (seed `20261209`) used separate openings, frozen weights, and side swaps. The reported results count each round once without smoothing. The browser lets you configure matches but cannot run the seeded evaluation suite.

| Physics | Wind acceleration | Floor friction | Cover |
| --- | --- | --- | --- |
| Clean | None | Default | None |
| Trained-range | 0 to 4.5 m/s² | 0.25 to 1.20 | One to four boxes at Stage 8 |
| Held-out | 5.5 to 7.0 m/s² | 0.12 or 1.45 | Stage-specific schedule |

Some rounds ended before a scheduled change took effect. Held-out tests continued until both friction extremes appeared, producing 18, 27, or 36 rounds per matchup.

Point share is the team's points divided by both teams' combined points. Manual accuracy is manual hits divided by deliberate releases. A team can win at timeout without reaching the target, and a round without a release contributes no accuracy attempt.

## Experimental results

### Early skill acquisition

Each drill used 36 rounds against a passive target. Times are mean simulated seconds per round.

| Stage | Policy | Wins | Hits / releases | Accuracy | Mean time |
| --- | --- | ---: | ---: | ---: | ---: |
| 0, Fetch | BC+PPO | 36/36 | 36/36 | 100.0% | 1.03 s |
| 0, Fetch | PPO | 18/36 | 18/18 | 100.0% | 11.86 s |
| 1, Near aim | BC+PPO | 36/36 | 36/36 | 100.0% | 0.66 s |
| 1, Near aim | PPO | 36/36 | 36/36 | 100.0% | 0.66 s |
| 2, Full-angle aim | BC+PPO | 36/36 | 36/36 | 100.0% | 0.85 s |
| 2, Full-angle aim | PPO | 36/36 | 36/36 | 100.0% | 0.82 s |
| 3, Reacquisition | BC+PPO | 36/36 | 108/129 | 83.7% | 13.34 s |
| 3, Reacquisition | PPO | 35/36 | 90/106 | 84.9% | 29.49 s |

At Stage 0, both policies hit every shot they took. BC+PPO scored in every round and PPO in half.

At Stage 3, PPO had slightly higher accuracy but reached the three-point target in only **23 of 36** rounds, despite winning 35. BC+PPO reached the target in **36 of 36** and averaged 16.15 fewer seconds per round.

### Competitive progression

Two deterministic controllers provided fixed opponents. Scripted A used a 3° aiming tolerance and predicted movement using the target's full velocity. Scripted B used a 5° tolerance, 70% of target velocity, more strafing, and earlier evasion.

Against Scripted B, each row covers 36 rounds per policy. Scores list points scored first and points conceded second. Stages 4 to 6 used clean physics. Stages 7 and 8 used trained-range physics.

| Stage | BC+PPO score | PPO score | BC+PPO share | PPO share |
| --- | ---: | ---: | ---: | ---: |
| 4, Turret | 41:99 | 4:106 | 29.3% | 3.6% |
| 5, Contested 1v1 | 50:101 | 2:108 | 33.1% | 1.8% |
| 6, Clean 3v3 | 72:176 | 27:180 | 29.0% | 13.0% |
| 7, Wind and friction | 100:171 | 38:177 | 36.9% | 17.7% |
| 8, Movable cover | 93:175 | 52:179 | 34.7% | 22.5% |

At Stage 6, at least two teammates scored in 13 of 36 BC+PPO rounds and 2 of 36 PPO rounds against Scripted B.

<details>
<summary>Fixed opponents at Stages 4 to 7</summary>

| Stage | Physics | Opponent | BC+PPO wins | BC+PPO share | PPO wins | PPO share |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 | Clean | A | 4/36 | 29.0% | 0/36 | 10.1% |
| 4 | Clean | B | 6/36 | 29.3% | 0/36 | 3.6% |
| 5 | Clean | A | 8/36 | 35.4% | 0/36 | 7.0% |
| 5 | Clean | B | 5/36 | 33.1% | 0/36 | 1.8% |
| 6 | Clean | A | 6/36 | 35.3% | 0/36 | 17.1% |
| 6 | Clean | B | 3/36 | 29.0% | 0/36 | 13.0% |
| 7 | Clean | A | 5/36 | 36.7% | 0/36 | 23.4% |
| 7 | Clean | B | 4/36 | 36.3% | 1/36 | 23.5% |
| 7 | Trained-range | A | 5/36 | 37.0% | 0/36 | 22.1% |
| 7 | Trained-range | B | 5/36 | 36.9% | 1/36 | 17.7% |
| 7 | Held-out | A | 3/18 | 39.1% | 0/36 | 23.7% |
| 7 | Held-out | B | 4/27 | 34.2% | 1/36 | 19.7% |

</details>

### Performance against scripted opponents

Final BC+PPO earned a larger point share in all six comparisons. Its share against Scripted B fell from 37.8% under clean physics to 31.5% under held-out physics. Against Scripted A it rose from 37.1% to 39.0%.

![Stage 8 point shares against Scripted A and B. Both learned teams stayed below the 50% parity line in all conditions.](docs/images/scripted-opponents.png)

| Opponent | Physics | BC+PPO wins | BC+PPO share | PPO wins | PPO share |
| --- | --- | ---: | ---: | ---: | ---: |
| Scripted A | Clean | 6/36 | 37.1% | 1/36 | 24.3% |
| Scripted A | Trained-range | 7/36 | 37.1% | 0/36 | 24.4% |
| Scripted A | Held-out | 4/18 | 39.0% | 1/36 | 29.8% |
| Scripted B | Clean | 6/36 | 37.8% | 1/36 | 22.5% |
| Scripted B | Trained-range | 3/36 | 34.7% | 1/36 | 22.5% |
| Scripted B | Held-out | 2/18 | 31.5% | 2/27 | 22.5% |

<details>
<summary>Stage 8 possession and scoring participation</summary>

Ball starvation measures the fraction of active player-time when the team holds or throws no ball and cannot reach a loose ball. The two-scorer columns give the percentage of rounds in which at least two teammates scored. The selection suite also tracked persistent blockage from the twelfth consecutive movement command with little horizontal progress.

| Opponent | Physics | BC+PPO starvation | PPO starvation | BC+PPO two scorers | PPO two scorers |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Clean | 4.5% | 5.8% | 63.9% | 27.8% |
| A | Trained-range | 4.6% | 8.2% | 69.4% | 38.9% |
| A | Held-out | 5.3% | 4.8% | 66.7% | 61.1% |
| B | Clean | 2.4% | 5.8% | 72.2% | 25.0% |
| B | Trained-range | 3.8% | 4.2% | 58.3% | 27.8% |
| B | Held-out | 3.7% | 5.0% | 66.7% | 22.2% |

</details>

### Direct 3v3 competition

Each row pairs the two checkpoints from the same stage. Scores list BC+PPO first.

| Stage | Physics | BC+PPO wins | PPO wins | Score | BC+PPO share |
| --- | --- | ---: | ---: | ---: | ---: |
| 6 | Clean | 33/36 | 3/36 | 176:87 | 66.9% |
| 7 | Clean | 34/36 | 2/36 | 177:80 | 68.9% |
| 7 | Trained-range | 33/36 | 3/36 | 175:94 | 65.1% |
| 7 | Held-out | 17/18 | 1/18 | 89:46 | 65.9% |
| 8 | Clean | **34/36** | 2/36 | 178:82 | 68.5% |
| 8 | Trained-range | **34/36** | 2/36 | 178:88 | 66.9% |
| 8 | Held-out | **17/18** | 1/18 | 89:38 | **70.1%** |

Final BC+PPO won 94.4% of rounds against Final PPO in each condition. Under trained-range physics, switching the opponent from Final PPO to Scripted B cut its wins from 34 to 3 in 36 rounds.

<details>
<summary>Earlier direct duels under clean physics</summary>

| Stage | BC+PPO wins | PPO wins | Draws | Score | BC+PPO share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 25/36 | 6/36 | 5 | 78:29 | 72.9% |
| 5 | 34/36 | 2/36 | 0 | 106:26 | 80.3% |

</details>

### Policy entropy

During Stages 6 to 8, BC+PPO entropy ranged from 0.78 to 1.33 nats. PPO ranged from 3.08 to 3.20 nats. BC+PPO concentrated probability on fewer legal actions in the states it visited. The runs sampled different states, so the gap cannot establish that imitation alone caused the difference.

![Training entropy by stage. The BC+PPO curve stays near one nat while PPO stays above three.](docs/images/policy-entropy.png)

Faint lines show raw training summaries. Bold lines show an exponential moving average with weight 0.6, restarted at each stage. Stage 8 mean episode return summaries overlapped, ranging from 0.10 to 2.95 for BC+PPO and -0.68 to 2.30 for PPO. Training returns include shaping rewards and depend on the training opponent.

## Browser performance

Each of the four ONNX exports selected the same legal actions as its source policy on 5,000 recorded observations per model. All 20,000 checks passed.

The benchmark ran three matches on one desktop using a local HTTP server. Headless Chrome ran at 960 × 600 with WebGL 2 and Sentis CPU inference. The run covered all four policies with zero console errors and zero uncaught exceptions. Both Final matches ended in under three seconds. Only the Base match ran for nearly a minute.

| Match | Score | Avg FPS | Mean frame | P95 frame | Six-agent decision | JS heap | Duration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final | 1:0 | 143.82 | 6.95 ms | 12.40 ms | 1.71 ms | 38.43 MiB | 2.92 s |
| Rematch | 1:0 | 142.94 | 7.00 ms | 12.30 ms | 1.72 ms | 39.75 MiB | 1.16 s |
| Base | 6:5 | 140.07 | 7.14 ms | 15.50 ms | 1.50 ms | 42.46 MiB | 59.99 s |

Across these local matches, average frame rates ranged from 140.07 to 143.82 FPS. A complete six-agent decision phase averaged 1.50 to 1.72 ms, including output readback. End-of-match JavaScript heap ranged from 38.43 to 42.46 MiB. The interface labels this value MB. It excludes WebAssembly memory and other browser allocations.

### Benchmark environment

| Setting | Value |
| --- | --- |
| Host | 12th Gen Intel Core i5-12450HX, 8 cores and 12 threads. Four performance cores at 2.4 GHz base and four efficiency cores at 1.8 GHz base. 24 GB RAM. |
| OS | Windows 11 Home Single Language x64, build 10.0.26300. The host reported 26H2, build 26300.10251 during the transfer check. |
| Browser | Headless Chrome. The 8 December 2026 run did not record the version. The 26 December transfer check used Chrome 159.0.8154.113. |
| Test page | Node.js served the build over HTTP on `127.0.0.1` with a dynamic port. A 1280 × 720 viewport at device scale 1 contained a 960 × 600 game iframe. |
| Graphics | WebGL 2 (OpenGLES3), high performance preference. Chrome allowed SwiftShader fallback. The harness did not force an ANGLE backend or record whether rendering used the GPU. |
| Inference | Unity Inference Engine 2.6.1 (Sentis). ML-Agents maps `InferenceDevice.Burst` to `BackendType.CPU`. |
| Build | Unity 6000.5.9f1, IL2CPP Release, Minimal managed stripping, engine code stripping on, link-time optimization off. Explicitly thrown exceptions only. WebGL threads off. |
| Delivery | Unity compression disabled, decompression fallback off, data caching on. |
| WebAssembly memory | 32 MiB initial, 2,048 MiB maximum. Geometric growth of 20% per step, capped at 96 MiB per step. |

Chrome launched with a fresh profile and these flags.

```text
--headless=new --no-first-run --disable-background-networking --disable-sync --disable-extensions --enable-unsafe-swiftshader --remote-debugging-port=0 --user-data-dir=<temporary-directory> about:blank
```

### Application size and GitHub Pages transfer

The uncompressed static application totals 87.58 MB, including 64.50 MB of WebAssembly and 22.70 MB of Unity data.

The GitHub Pages check measured downloads through the start of the first match. On 26 December 2026, curl requested each file with `Accept-Encoding: br, gzip`. GitHub Pages served all seven files with gzip. Transfer sizes count response bodies only, excluding headers. One MB equals 1,000,000 bytes.

| File | Uncompressed bytes | MB | GitHub Pages bytes | MB | HTTP encoding |
| --- | ---: | ---: | ---: | ---: | --- |
| `Build/WebGL_Build.wasm` | 64,495,691 | 64.495691 | 16,551,250 | 16.551250 | gzip |
| `Build/WebGL_Build.data` | 22,704,062 | 22.704062 | 12,092,988 | 12.092988 | gzip |
| `Build/WebGL_Build.framework.js` | 340,691 | 0.340691 | 79,716 | 0.079716 | gzip |
| `Build/WebGL_Build.loader.js` | 27,222 | 0.027222 | 9,439 | 0.009439 | gzip |
| `index.html` | 3,043 | 0.003043 | 1,275 | 0.001275 | gzip |
| `TemplateData/sandbox.css` | 4,420 | 0.004420 | 1,703 | 0.001703 | gzip |
| `TemplateData/sandbox.js` | 5,502 | 0.005502 | 2,177 | 0.002177 | gzip |
| **Total** | **87,580,631** | **87.58** | **28,738,548** | **28.74** | gzip |

With a cold cache, Chrome downloaded 14,594 bytes for the home page, styles, interface script and loader. Selecting **Play** fetched the framework, data and WebAssembly. Chrome's `encodedBodySize` matched curl's `size_download` for every file. Each `decodedBodySize` matched the local file size. The seven requests totaled 28,757,037 bytes by DevTools `encodedDataLength`, including protocol overhead.

Unity packs four frozen policies into `WebGL_Build.data`. The source files `B6.onnx`, `B8.onnx`, `P6.onnx` and `P8.onnx` are each 960,660 bytes (3,842,640 bytes total). Unity's build report attributes 957,980 bytes to each imported policy, or 3,831,920 bytes combined (16.88% of the uncompressed data bundle). The browser makes no separate model requests.

## Scope and limitations

- Each method used one training seed. The shared imitation-based start and unequal budgets limit claims about whether demonstrations reduce the steps needed to learn a task.
- The head-to-head win rate applies only to that pairing. Both teams earned less than 40% of points against the two scripted controllers at Stage 8.
- Wind, friction, and cover changed together. The tests cannot isolate each factor's effect. Unequal held-out round counts also limit comparisons.
- The feedforward policy has no recurrent memory. The controller sets throw elevation and speed. The physics model omits aerodynamic spin.
- A recorded miss can come from poor aim or a successful dodge. The evaluation did not reconstruct incoming trajectories to distinguish them.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `index.html` | Match setup, arena container, and results screen |
| `TemplateData/sandbox.js` | Policy selection, Unity bridge, telemetry, and rematch handling |
| `TemplateData/sandbox.css` | Browser interface styling |
| `Build/` | Unity loader, framework, WebAssembly, and game data including policies |
| `docs/images/` | Match screenshot and experimental charts |
| `.nojekyll` | Serves the static release on GitHub Pages without Jekyll processing |

