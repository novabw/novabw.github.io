Nova v9 — End-to-End Neural StarCraft: Brood War Bot
=====================================================

Architecture
------------
Nova is a pure end-to-end neural network agent trained from scratch via
reinforcement learning (PPO + self-play + opponent play) without any
hard-coded build orders, scripted micro, or search. It supports all three
races (Protoss, Terran, Zerg) and Random.

- Model: Nova v9 (s49c_u3000), ~4.9M parameters
  - Spatial CNN (32x32 map grid) + Entity Transformer (up to 256 visible units)
  - 2-layer MinGRU recurrent memory (hidden dim 384)
  - Factored autoregressive action head (macro, build, train, research,
    abilities, squad/unit control)
- Inference: Single-threaded CPU ONNX Runtime (onnxruntime.dll, Win32 x86)
  running one forward pass every 24 frames (~6 ms/step on a single CPU core,
  < 0.3 ms/frame average).
- BWAPI Version: 4.4.0 (Win32 DLL, pure BWAPI — no CompleteMapInformation).

Package Contents (extracted into Starcraft/bwapi-data/AI/)
----------------------------------------------------------
- Nova.dll             : 32-bit BWAPI 4.4.0 AIModule DLL (sole top-level bot DLL)
- BWAPI.dll            : Official BWAPI 4.4.0 runtime DLL
- nova_v9_s49c.onnx    : Exported FP32 policy network weights (18.8 MiB)
- lib/onnxruntime.dll  : Official Microsoft ONNX Runtime 1.21.0 (win-x86)
- lib/msvcp140_1.dll   : Microsoft VC++ 2019/2022 runtime helper (win-x86)
- README.txt           : This file

Playable Web Demo
-----------------
https://novabw.github.io/
