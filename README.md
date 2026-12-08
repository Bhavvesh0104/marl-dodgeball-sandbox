# Interactive MARL Dodgeball Sandbox

A browser-based 3v3 Unity WebGL simulation built to compare **BC+PPO** (Behavioural Cloning + Proximal Policy Optimization) and **PPO** reinforcement learning policies under controlled physical disturbances.

## Live Demo
- **GitHub Pages:** https://bhavvesh0104.github.io/marl-dodgeball-sandbox/
- **itch.io:** https://marl-studio.itch.io/dodgeball-marl

## Features
- **Selectable Frozen ONNX Policies:** Pit **Base BC+PPO**, **Final BC+PPO**, **Base PPO**, and **Final PPO** against each other on the Blue (`Blue 1–3`) and Green (`Green 1–3`) teams using local browser inference (Unity Sentis / ML-Agents on WebGL 2).
- **Configurable Match Rules:** Customize the target score limit and match duration directly from the launch screen.
- **Live Physics Perturbations:** Toggle **Wind & Friction** (with directional wind streaks and friction-reactive court shading) and **Movable Cover Boxes**.
- **Post-Match Breakdown & Rematch:** View the winning policy, team score, and individual player leaderboard alongside live browser FPS, frame time, and memory telemetry, with one-click **Rematch** support.

## Model Choices (Base vs. Final)
**Base** models are trained up to clean 3v3 play (no wind, default floor friction, and no cover boxes). **Final** models complete the full curriculum, adding wind, variable floor friction, and movable cover boxes.

- **Base BC+PPO:** Clean 3v3 policy trained with Behavioural Cloning (scripted demonstrations) alongside PPO.
- **Final BC+PPO:** Full-curriculum BC+PPO policy trained to play under wind, changing floor friction, and movable cover.
- **Base PPO:** Clean 3v3 policy trained with PPO reinforcement learning updates (without ongoing imitation loss).
- **Final PPO:** Full-curriculum PPO policy trained to handle wind, changing floor friction, and movable cover.

## Authors
- **Developed by:** Bhavvesh Sharma, Umang Jain, and Kabir Kumar
