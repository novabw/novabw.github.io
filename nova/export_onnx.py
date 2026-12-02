#!/usr/bin/env python3
"""Export Nova v9 PyTorch checkpoint to a single-file ONNX model for browser inference."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .constants import (
    ARG_DIM,
    ARG_MASK_ROWS,
    ENT_DIM,
    GLOB_DIM,
    GRID_CELLS,
    MAX_ENT,
    NUM_ACTS,
    POS_MASK_CH,
    RAND_U_DIM,
    SPATIAL_CH,
)
from .model_v9 import load_nova_v9

INPUT_NAMES = [
    "globals",
    "entities",
    "ent_mask",
    "worker_mask",
    "mobile_mask",
    "combat_mask",
    "res_mask",
    "enemy_mask",
    "spatial",
    "act_mask",
    "arg_mask",
    "pos_mask",
    "state",
    "rand_u",
    "temperature",
]
OUTPUT_NAMES = ["actions", "next_state", "v_win"]


def make_dummy_inputs(batch_size: int = 1, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    globals_ = torch.randn((batch_size, GLOB_DIM), generator=g, dtype=torch.float32) * 0.2
    entities = torch.zeros((batch_size, MAX_ENT, ENT_DIM), dtype=torch.float32)
    entities[:, :12, 0] = 1.0
    entities[:, :12, 4] = torch.rand((batch_size, 12), generator=g)
    entities[:, :12, 5] = torch.rand((batch_size, 12), generator=g)
    entities[:, :12, 8] = 1.0
    entities[:, :12, 11] = 1.0
    entities[:, :12, 23] = 7.0
    ent_mask = torch.zeros((batch_size, MAX_ENT), dtype=torch.uint8)
    ent_mask[:, :12] = 1
    worker_mask = ent_mask.clone()
    mobile_mask = ent_mask.clone()
    combat_mask = torch.zeros((batch_size, MAX_ENT), dtype=torch.uint8)
    res_mask = torch.zeros((batch_size, MAX_ENT), dtype=torch.uint8)
    res_mask[:, 12:20] = 1
    ent_mask[:, 12:20] = 1
    enemy_mask = torch.zeros((batch_size, MAX_ENT), dtype=torch.uint8)
    spatial = torch.zeros((batch_size, SPATIAL_CH, 32, 32), dtype=torch.float32)
    act_mask = torch.ones((batch_size, NUM_ACTS), dtype=torch.uint8)
    arg_mask = torch.ones((batch_size, ARG_MASK_ROWS, ARG_DIM), dtype=torch.uint8)
    pos_mask = torch.ones((batch_size, POS_MASK_CH, GRID_CELLS), dtype=torch.uint8)
    state = torch.zeros((2, batch_size, 384), dtype=torch.float32)
    rand_u = torch.rand((batch_size, RAND_U_DIM), generator=g, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
    temperature = torch.tensor([0.0], dtype=torch.float32)
    return (
        globals_,
        entities,
        ent_mask,
        worker_mask,
        mobile_mask,
        combat_mask,
        res_mask,
        enemy_mask,
        spatial,
        act_mask,
        arg_mask,
        pos_mask,
        state,
        rand_u,
        temperature,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("nova/nova_v9_s49c_u3000.pt"))
    p.add_argument("--out", type=Path, default=Path("web/models/nova_v9_s49c.onnx"))
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    pol, meta = load_nova_v9(args.ckpt, device="cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    dummy = make_dummy_inputs(batch_size=1, seed=42)
    dynamic_axes = {name: {0: "batch"} for name in INPUT_NAMES if name not in ("state", "temperature")}
    dynamic_axes["state"] = {1: "batch"}
    dynamic_axes["actions"] = {0: "batch"}
    dynamic_axes["next_state"] = {1: "batch"}
    dynamic_axes["v_win"] = {0: "batch"}

    with torch.no_grad():
        torch.onnx.export(
            pol,
            dummy,
            str(args.out),
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # Ensure single self-contained .onnx file (inline any external data if emitted)
    model = onnx.load(str(args.out))
    onnx.checker.check_model(model)
    onnx.save_model(model, str(args.out), save_as_external_data=False)

    # Verify exact parity on B=1 (Human vs Nova) and B=2 (Self-Play)
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    for bsz in (1, 2):
        for temp in (0.0, 1.0):
            inp = list(make_dummy_inputs(batch_size=bsz, seed=100 + bsz + int(temp * 10)))
            inp[-1] = torch.tensor([temp], dtype=torch.float32)
            with torch.no_grad():
                pt_act, pt_st, pt_vw = pol(*inp)
            ort_in = {name: t.numpy() for name, t in zip(INPUT_NAMES, inp)}
            ort_act, ort_st, ort_vw = sess.run(OUTPUT_NAMES, ort_in)
            act_match = bool(np.array_equal(pt_act.numpy(), ort_act))
            st_diff = float(np.max(np.abs(pt_st.numpy() - ort_st)))
            vw_diff = float(np.max(np.abs(pt_vw.numpy() - ort_vw)))
            print(f"Verify B={bsz} temp={temp:.1f}: actions_exact={act_match} max_state_diff={st_diff:.2e} max_vwin_diff={vw_diff:.2e}")
            assert act_match, f"Action mismatch: pt={pt_act.numpy()} vs ort={ort_act}"
            assert st_diff < 1e-4 and vw_diff < 1e-4

    # Benchmark CPU inference latency (1-thread, mimicking single-thread browser WASM)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess1 = ort.InferenceSession(str(args.out), sess_options=so, providers=["CPUExecutionProvider"])
    ort_in1 = {name: t.numpy() for name, t in zip(INPUT_NAMES, make_dummy_inputs(1, seed=7))}
    for _ in range(5):
        sess1.run(OUTPUT_NAMES, ort_in1)
    t0 = time.perf_counter()
    for _ in range(30):
        sess1.run(OUTPUT_NAMES, ort_in1)
    ms_1t = (time.perf_counter() - t0) * 1000.0 / 30.0
    print(f"Exported {args.out} ({args.out.stat().st_size:,} bytes / {args.out.stat().st_size / 1024 / 1024:.2f} MiB) | 1-thread CPU: {ms_1t:.1f} ms/step")


if __name__ == "__main__":
    main()
