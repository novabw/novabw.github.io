# Nova · StarCraft: Brood War AI (Playable Web Demo)

Play full *StarCraft: Brood War* against **Nova v9** — or watch **Nova vs Nova** self-play live — 100% locally in your browser via WebAssembly + ONNX Runtime Web.

**Live demo (GitHub Pages):** `https://novabw.github.io/`

## What is Nova v9?

- **Pure RL, zero-handicap full Brood War:** No build-order scripts, no macro managers, no micro heuristics — every command (mining, production, building placement, upgrades, spells, unit groups, attacks) comes directly from a single neural network.
- **All 3 races (Terran, Protoss, Zerg):** One shared **4.94M-parameter** recurrent network (`NovaV9Policy`: entity QK-Norm Transformer + 32×32 spatial patch attention + 2-layer MinGRU memory + autoregressive factored action heads).
- **Zero-server browser inference:**
  - **Engine:** OpenBW + Nova's native C++ observation/action bridge (`web/nova_bridge.h`) compiled to a single `2.35 MiB` `openbw.wasm` with WASI SDK (no BWAPI needed).
  - **Neural network:** `web/models/nova_v9_s49c.onnx` (`18.83 MiB` FP32 ONNX) running off-thread in `web/nova-worker.js` via `onnxruntime-web` (WASM SIMD, ~6–20 ms/step at 1 decision per 24 frames).
  - **Modes:**
    - **Play vs Nova:** Play Terran, Protoss, or Zerg against Nova on *Fighting Spirit*, *Destination*, *Circuit Breaker*, *Heartbreak Ridge*, *Benzene*, *Lost Temple*, or any `.scx`/`.scm` map.
    - **Nova vs Nova (Self-Play):** Full-map spectator mode with live dual-player economy/supply HUD, live win-probability bar (`v_win`), `1×`–`8×` speed controls, and `.rep` replay download.
  - **Game assets:** No copyrighted Blizzard data is stored in this repository. On first launch the browser fetches the MPQs client-side and caches them in IndexedDB (identical to [openbw.heiner.ai](https://openbw.heiner.ai/)).

## Repository Layout

| Path | Description |
| :--- | :--- |
| `nova/nova_v9_s49c_u3000.pt` | Conserved PyTorch checkpoint (`s49c`, update 3000, `19.49 MiB`) |
| `nova/checkpoint_receipt.json` | Training metrics, SHA-256, and model metadata receipt |
| `nova/model_v9.py` | Standalone ONNX-compatible `NovaV9Policy` inference code |
| `nova/constants.py` | Observation/action dimensions, vocabularies, and ability routing tables |
| `nova/export_onnx.py` | Reproducible PyTorch → ONNX exporter + numerical parity verifier |
| `web/models/nova_v9_s49c.onnx` | Single-file browser ONNX model (`18.83 MiB`, verified exact vs PyTorch) |
| `web/nova_bridge.h` | Native C++ OpenBW ↔ Nova v9 observation extractor & action executor |
| `web/nova-worker.js` | Off-thread ONNX Runtime Web inference worker (maintains MinGRU state) |
| `web/index.html`, `web/openbw.js` | Playable OpenBW Web UI + Nova Self-Play HUD |
| `web/maps/` | Nova's 5 Brood War training maps + CC-licensed *Weave* |
| `.github/workflows/pages.yml` | Automated WASI SDK build & GitHub Pages deployment |

## Local Development

### 1. Build `web/openbw.wasm`
Requires [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases) (33+):
```bash
WASI_SDK=/path/to/wasi-sdk-33.0-x86_64-linux bash web/build-wasm.sh
```

### 2. Serve locally
```bash
python3 -m http.server -d web 8080
```
Open `http://127.0.0.1:8080/` in your browser.

### 3. Re-export ONNX from PyTorch checkpoint
```bash
python3 -m nova.export_onnx --ckpt nova/nova_v9_s49c_u3000.pt --out web/models/nova_v9_s49c.onnx
```

## Publishing to GitHub Pages

1. Push `main` to `https://github.com/novabw/novabw.github.io`.
2. In GitHub repo **Settings → Pages**, set **Source** to **GitHub Actions**.
3. The `.github/workflows/pages.yml` workflow builds `openbw.wasm` and deploys the site to `https://novabw.github.io/`.

## Credits

- Built on **[OpenBW](https://github.com/OpenBW/openbw)** (open-source *StarCraft: Brood War* engine).
- Browser UI, WebAssembly backend, and playable HUD reused and adapted from **Heinrich Küttler's [heiner/openbw](https://github.com/heiner/openbw)** ([openbw.heiner.ai](https://openbw.heiner.ai/)).
