// web/nova-worker.js — Off-thread ONNX Runtime Web inference worker for Nova v9.
// Runs single-threaded WASM SIMD (works on GitHub Pages without COOP/COEP headers)
// and maintains Nova's 2-layer MinGRU recurrent hidden state across steps.

const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
importScripts(ORT_BASE + 'ort.wasm.min.js');

ort.env.wasm.wasmPaths = ORT_BASE;
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const GLOB_DIM = 315;
const MAX_ENT = 192;
const ENT_DIM = 36;
const SPATIAL_CH = 23;
const GRID_CELLS = 1024;
const NUM_ACTS = 10;
const ARG_MASK_ROWS = 5;
const ARG_DIM = 80;
const POS_MASK_CH = 6;
const RAND_U_DIM = 558;
const MEM_LAYERS = 2;
const MEM_WIDTH = 384;

let session = null;
let stateBuf = null;
let stateBatch = 0;

function resetState(B) {
  stateBatch = B;
  stateBuf = new Float32Array(MEM_LAYERS * B * MEM_WIDTH);
}

function concatTyped(Ctor, list, perLen) {
  if (list.length === 1) return list[0];
  const out = new Ctor(list.length * perLen);
  for (let i = 0; i < list.length; i++) out.set(list[i], i * perLen);
  return out;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      session = await ort.InferenceSession.create(msg.modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      resetState(msg.batchSize || 1);
      self.postMessage({ type: 'ready', loadMs: Math.round(performance.now() - t0) });
      return;
    }

    if (msg.type === 'reset') {
      resetState(msg.batchSize || 1);
      self.postMessage({ type: 'reset_ok' });
      return;
    }

    if (msg.type === 'infer') {
      if (!session) throw new Error('Nova ONNX session not initialized');
      const obsList = msg.obs;
      const B = obsList.length;
      if (!stateBuf || stateBatch !== B) resetState(B);

      const randU = new Float32Array(B * RAND_U_DIM);
      for (let i = 0; i < randU.length; i++) {
        randU[i] = 1e-5 + Math.random() * (1.0 - 2e-5);
      }
      const temp = new Float32Array([typeof msg.temperature === 'number' ? msg.temperature : 1.0]);

      const feeds = {
        globals:     new ort.Tensor('float32', concatTyped(Float32Array, obsList.map(o => o.globals), GLOB_DIM), [B, GLOB_DIM]),
        entities:    new ort.Tensor('float32', concatTyped(Float32Array, obsList.map(o => o.entities), MAX_ENT * ENT_DIM), [B, MAX_ENT, ENT_DIM]),
        ent_mask:    new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.ent_mask), MAX_ENT), [B, MAX_ENT]),
        worker_mask: new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.worker_mask), MAX_ENT), [B, MAX_ENT]),
        mobile_mask: new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.mobile_mask), MAX_ENT), [B, MAX_ENT]),
        combat_mask: new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.combat_mask), MAX_ENT), [B, MAX_ENT]),
        res_mask:    new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.res_mask), MAX_ENT), [B, MAX_ENT]),
        enemy_mask:  new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.enemy_mask), MAX_ENT), [B, MAX_ENT]),
        spatial:     new ort.Tensor('float32', concatTyped(Float32Array, obsList.map(o => o.spatial), SPATIAL_CH * GRID_CELLS), [B, SPATIAL_CH, 32, 32]),
        act_mask:    new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.act_mask), NUM_ACTS), [B, NUM_ACTS]),
        arg_mask:    new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.arg_mask), ARG_MASK_ROWS * ARG_DIM), [B, ARG_MASK_ROWS, ARG_DIM]),
        pos_mask:    new ort.Tensor('uint8',   concatTyped(Uint8Array,   obsList.map(o => o.pos_mask), POS_MASK_CH * GRID_CELLS), [B, POS_MASK_CH, GRID_CELLS]),
        state:       new ort.Tensor('float32', stateBuf, [MEM_LAYERS, B, MEM_WIDTH]),
        rand_u:      new ort.Tensor('float32', randU, [B, RAND_U_DIM]),
        temperature: new ort.Tensor('float32', temp, [1]),
      };

      const t0 = performance.now();
      const out = await session.run(feeds);
      const ms = performance.now() - t0;

      // Persist recurrent MinGRU hidden state for next step
      stateBuf = new Float32Array(out.next_state.data);

      // BigInt64Array -> plain Int32Array for clean transfer
      const rawAct = out.actions.data;
      const actions = new Int32Array(rawAct.length);
      for (let i = 0; i < rawAct.length; i++) actions[i] = Number(rawAct[i]);
      const vWin = new Float32Array(out.v_win.data);

      self.postMessage(
        { type: 'result', seq: msg.seq, seats: msg.seats, actions, vWin, ms },
        [actions.buffer, vWin.buffer]
      );
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.stack || err) });
  }
};
