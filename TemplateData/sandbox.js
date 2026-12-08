"use strict";
const byId = id => document.getElementById(id);
const policies = [
  ["base_bc_ppo", "Base BC+PPO"], ["final_bc_ppo", "Final BC+PPO"],
  ["base_ppo", "Base PPO"], ["final_ppo", "Final PPO"]
];
for (const select of [byId("blue"), byId("green")]) {
  for (const [key, label] of policies) select.add(new Option(label, key));
}
byId("blue").value = "final_bc_ppo";
byId("green").value = "final_ppo";

let view = "home", player, loadingPlayer, lastConfig, request = 0, playing = false;
let signalReady;
const sceneReady = new Promise(resolve => { signalReady = resolve; });
function show(name) {
  for (const id of ["home", "active", "result"]) byId(id).hidden = id !== name;
  view = name;
}
function memoryMB() {
  const bytes = performance.memory?.usedJSHeapSize;
  return Number.isFinite(bytes) ? bytes / 1048576 : null;
}
const format = (n, places = 1) => Number.isFinite(n) ? n.toFixed(places) : "N/A";
let startTime, previousFrame, lastUpdate, intervals, frameTotal;
window.dodgeballTelemetry = {
  ready: signalReady,
  start(state) {
    startTime = performance.now();
    previousFrame = undefined;
    lastUpdate = startTime;
    intervals = [];
    frameTotal = 0;
    playing = true;
    byId("loading").hidden = true;
    byId("telemetry").textContent = "Measuring performance…";
    window.dispatchEvent(new CustomEvent("dodgeballmatchstart", {detail: state}));
  },
  frame() {
    const now = performance.now();
    if (previousFrame !== undefined) {
      const ms = now - previousFrame;
      if (ms > 0) {
        intervals.push(ms);
        frameTotal += ms;
      }
    }
    previousFrame = now;
    if (now - lastUpdate >= 500 && intervals.length) {
      const sample = intervals.slice(-30);
      const ms = sample.reduce((a, b) => a + b, 0) / sample.length;
      byId("telemetry").textContent = format(1000 / ms, 0) + " FPS · " + format(ms) + " ms · JS heap " + format(memoryMB()) + " MB";
      lastUpdate = now;
    }
  },
  finish(latency, api) {
    const durationSec = (performance.now() - startTime) / 1000;
    const sorted = intervals.slice().sort((a, b) => a - b);
    const avgFrameMs = sorted.length ? frameTotal / sorted.length : null;
    return {avgFps: avgFrameMs ? 1000 / avgFrameMs : null, avgFrameMs,
      p95FrameMs: sorted[Math.ceil(sorted.length * .95) - 1] ?? null,
      avgInferenceMs: latency >= 0 ? latency : null, durationSec,
      graphicsApi: api === "OpenGLES3" ? "WebGL 2" : api, memoryMB: memoryMB()};
  }
};

function loadPlayer() {
  if (!loadingPlayer) {
    loadingPlayer = createUnityInstance(byId("canvas"), unityConfig, progress => {
      byId("progress").value = progress;
    }).then(async instance => {
      player = instance;
      await sceneReady;
      return player;
    });
  }
  return loadingPlayer;
}
async function start(config) {
  const current = ++request;
  lastConfig = config;
  show("active");
  byId("issue").hidden = true;
  byId("loading").hidden = false;
  byId("telemetry").textContent = "Preparing arena…";
  try {
    const instance = await loadPlayer();
    if (current !== request) return;
    instance.SendMessage("WebGLMatchController", "StartConfiguredMatch", JSON.stringify(config));
    if (!playing) throw new Error("Unity did not confirm match startup.");
    byId("canvas").focus();
  } catch (error) {
    if (current !== request) return;
    show("home");
    byId("issue").textContent = "Arena could not start. " + error + " Reload the page to retry.";
    byId("issue").hidden = false;
  }
}
function home() {
  ++request;
  if (player && (playing || view === "result"))
    player.SendMessage("WebGLMatchController", "ReturnToMenu");
  playing = false;
  show("home");
  byId("setup").querySelector("button").focus();
}
byId("setup").addEventListener("submit", event => {
  event.preventDefault();
  start({blueModelKey: byId("blue").value, greenModelKey: byId("green").value,
    scoreLimit: byId("goal").valueAsNumber, matchTimeSeconds: byId("time").valueAsNumber,
    enableWindFriction: byId("weather").checked, enableCoverBoxes: byId("cover").checked});
});
byId("exit").onclick = byId("back").onclick = home;
byId("rematch").onclick = () => start(lastConfig);
window.onDodgeballMatchEnd = json => {
  if (view !== "active" || !playing) return;
  playing = false;
  const result = JSON.parse(json), m = result.metrics;
  const winner = byId("winner");
  winner.textContent = result.winnerSide === "draw" ? "MATCH DRAW!" : result.winnerModelName + " WON!";
  winner.className = result.winnerSide;
  byId("score").firstElementChild.textContent = result.blueScore;
  byId("score").lastElementChild.textContent = result.greenScore;
  const body = document.querySelector("tbody");
  body.replaceChildren();
  // The bridge emits blue slots 1–3, then green slots 1–3. Stable sort preserves tie order.
  for (const seat of result.agents.slice().sort((a, b) => b.score - a.score)) {
    const row = body.insertRow();
    row.className = seat.team;
    row.insertCell().textContent = seat.name;
    row.insertCell().textContent = seat.score;
  }
  document.querySelector(".legend .blue").textContent = "Blue: " + result.blueModelName;
  document.querySelector(".legend .green").textContent = "Green: " + result.greenModelName;
  byId("benchmark").textContent = "Avg FPS " + format(m.avgFps) + " · Frame " + format(m.avgFrameMs) +
    " ms · Inference " + format(m.avgInferenceMs, 2) + " ms · JS heap " + format(m.memoryMB) + " MB";
  show("result");
  winner.focus();
};
