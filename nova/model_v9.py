"""Standalone Nova v9 inference model (ONNX-exportable, zero-handicap full Brood War)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .constants import (
    ABILITY_IS_ENEMY_TGT,
    ABILITY_IS_GROUND,
    ABILITY_IS_OWN_TGT,
    ABILITY_IS_UTILITY,
    ABILITY_POS_CH,
    ACT_ABILITY,
    ACT_ATTACK_MOVE,
    ACT_ATTACK_UNIT,
    ACT_BUILD,
    ACT_GATHER,
    ACT_MORPH_ADDON,
    ACT_MOVE,
    ACT_RESEARCH_UPG,
    ACT_TRAIN,
    ARG_DIM,
    BUILD_POS_CH_V4,
    ENT_DIM,
    GLOB_DIM,
    GRID_CELLS,
    HIST_LEN,
    MAX_ENT,
    N_ABILITY,
    NUM_ACTS,
    SPATIAL_CH,
    TRAIN_VOCAB,
)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def _bool_where(cond: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (cond & x) | ((~cond) & y)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_dim: int, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.bool()
    has_any = m.any(dim=-1, keepdim=True)
    safe_m = _bool_where(has_any, m, torch.ones_like(m))
    return logits.float().masked_fill(~safe_m, -1e9)


def _gumbel_sample(logits: torch.Tensor, mask: torch.Tensor, rand_u: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """Exact categorical sampling via Gumbel-max (temperature=0 -> greedy argmax, temperature=1 -> Categorical)."""
    masked = _masked_logits(logits, mask)
    u = rand_u.clamp(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    score = masked + temperature * gumbel
    return score.argmax(dim=-1)


def _cosine_bmm_nk(q: torch.Tensor, k: torch.Tensor, log_scale: torch.Tensor, max_scale: float) -> torch.Tensor:
    qn = F.normalize(q.float(), dim=-1, eps=1e-5)
    kn = F.normalize(k.float(), dim=-1, eps=1e-5)
    scale = log_scale.float().clamp(min=math.log(0.5), max=math.log(max_scale)).exp()
    return torch.bmm(kn, qn.unsqueeze(-1)).squeeze(-1) * scale


def _cosine_bmm_cn(q: torch.Tensor, k_map: torch.Tensor, log_scale: torch.Tensor, max_scale: float) -> torch.Tensor:
    qn = F.normalize(q.float(), dim=-1, eps=1e-5)
    kn = F.normalize(k_map.float(), dim=1, eps=1e-5)
    scale = log_scale.float().clamp(min=math.log(0.5), max=math.log(max_scale)).exp()
    return torch.bmm(qn.unsqueeze(1), kn).squeeze(1) * scale


class MinGRUBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = int(width)
        self.norm1 = nn.LayerNorm(width)
        self.inp = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward_step(self, x: torch.Tensor, state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.norm1(x)
        val, gate = self.inp(z).float().chunk(2, dim=-1)
        cand = torch.where(val >= 0.0, val + 0.5, torch.sigmoid(val))
        a = torch.sigmoid(-gate)
        b = torch.sigmoid(gate) * cand
        new_s = b if state is None else (a * state.float() + b)
        x = x + self.out(new_s.to(x.dtype))
        x = x + self.ff(self.norm2(x))
        return x, new_s


class _QKNormAttentionBlock(nn.Module):
    def __init__(self, width: int, n_heads: int = 4) -> None:
        super().__init__()
        self.width = int(width)
        self.n_heads = int(n_heads)
        self.head_dim = self.width // self.n_heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.out_proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: torch.Tensor, ent_mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        m = ent_mask.bool()
        has_any = m.any(dim=-1, keepdim=True)
        safe_m = _bool_where(has_any, m, torch.ones_like(m))
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _rms_norm(q.reshape(b, n, self.n_heads, self.head_dim), self.q_norm_w.to(q.dtype)).transpose(1, 2)
        k = _rms_norm(k.reshape(b, n, self.n_heads, self.head_dim), self.k_norm_w.to(k.dtype)).transpose(1, 2)
        v = v.reshape(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        y = _sdpa(q, k, v, self.head_dim, mask=safe_m[:, None, None, :])
        y = y.transpose(1, 2).reshape(b, n, d)
        mf = m.unsqueeze(-1).to(x.dtype)
        x = x + self.out_proj(y) * mf
        x = x + self.ff(self.norm2(x)) * mf
        return x


class _SpatialAttn8x8V8(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.dim // self.n_heads
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.proj = nn.Linear(self.dim, self.dim)
        self.norm2 = nn.LayerNorm(self.dim)
        self.ff = nn.Sequential(
            nn.Linear(self.dim, 2 * self.dim),
            nn.GELU(),
            nn.Linear(2 * self.dim, self.dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _rms_norm(q.reshape(bsz, n_tok, self.n_heads, self.head_dim), self.q_norm_w.to(q.dtype)).transpose(1, 2)
        k = _rms_norm(k.reshape(bsz, n_tok, self.n_heads, self.head_dim), self.k_norm_w.to(k.dtype)).transpose(1, 2)
        v = v.reshape(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        y = _sdpa(q, k, v, self.head_dim).transpose(1, 2).reshape(bsz, n_tok, dim)
        x = x + self.proj(y)
        x = x + self.ff(self.norm2(x))
        return x


class FastSpatialPatchAttnV8(nn.Module):
    def __init__(self, in_ch: int, c: int, *, ps_ch: int = 0) -> None:
        super().__init__()
        self.c = int(c)
        self.ps_ch = int(ps_ch) if int(ps_ch) > 0 else max(16, self.c // 2)
        c8 = 2 * self.c
        n_heads = max(2, c8 // 32) if (c8 >= 64 and c8 % 32 == 0) else (4 if (c8 % 4 == 0) else 2)

        self.patch = nn.Conv2d(in_ch, c8, kernel_size=4, stride=4)
        self.conv8 = nn.Sequential(
            nn.Conv2d(c8, c8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c8, c8, kernel_size=3, padding=1),
        )
        self.pos8 = nn.Parameter(torch.randn(1, 64, c8) * 0.02)
        self.attn8 = nn.ModuleList([_SpatialAttn8x8V8(c8, n_heads=n_heads) for _ in range(2)])

        self.up4 = nn.Conv2d(c8, self.ps_ch * 16, kernel_size=1)
        self.loc1 = nn.Conv2d(in_ch, self.c, kernel_size=1)
        self.fuse = nn.Conv2d(self.c + self.ps_ch, self.c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        e8 = F.gelu(self.patch(x))
        e8 = F.gelu(e8 + self.conv8(e8))
        tok = e8.flatten(2).transpose(1, 2) + self.pos8.to(e8.dtype)
        for blk in self.attn8:
            tok = blk(tok)
        e8_map = tok.transpose(1, 2).reshape(bsz, 2 * self.c, 8, 8)
        # Exact pixel_shuffle(scale=4) using reshape + permute for universal ONNX/WebGPU support
        up_raw = self.up4(e8_map).reshape(bsz, self.ps_ch, 4, 4, 8, 8)
        up = up_raw.permute(0, 1, 4, 2, 5, 3).reshape(bsz, self.ps_ch, 32, 32)
        loc = F.gelu(self.loc1(x))
        s_map = F.gelu(self.fuse(torch.cat((loc, up), dim=1)))
        return s_map, e8_map


def _build_v9_ability_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_ab = N_ABILITY
    n_ut = 232
    caster_ok = np.zeros((n_ab, n_ut), dtype=np.bool_)
    tgt_ok = np.zeros((n_ab, n_ut), dtype=np.bool_)
    min_energy = np.zeros((n_ab,), dtype=np.float32)
    groupable = np.zeros((n_ab,), dtype=np.bool_)

    all_mobile_non_wk = {
        0, 1, 2, 3, 5, 8, 9, 11, 12, 32, 34, 58,
        37, 38, 39, 43, 44, 45, 46, 47, 50, 62, 103,
        60, 61, 63, 65, 66, 67, 68, 69, 70, 71, 72, 83, 84,
    }
    all_mobile = all_mobile_non_wk | {7, 41, 42, 64}
    all_ground_loadable = {
        0, 1, 2, 3, 5, 7, 32, 34,
        37, 38, 39, 41, 46, 50, 103,
        61, 63, 64, 65, 66, 67, 68, 83,
    }
    terran_bldgs = set(range(106, 126))
    mech_units = {2, 3, 5, 7, 8, 9, 11, 12, 30, 58, 60, 64, 66, 69, 70, 71, 72, 83, 84}
    organic_units = {
        0, 1, 7, 32, 34,
        35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 50, 59, 62, 97, 103,
        61, 63, 65, 67, 68,
    }
    broodling_targets = {0, 1, 2, 3, 5, 7, 30, 32, 34, 37, 38, 39, 41, 46, 50, 103, 61, 65, 66, 67}
    protoss_shielded = {60, 61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 83, 84}
    factories = {106, 111, 113, 114, 130, 131, 132, 133, 154, 155, 160, 167}
    flying_bldgs = {106, 111, 113, 114, 116, 130}
    zerg_non_egg = {37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 50, 62, 103}
    mc_targets = all_mobile | {30}

    def set_c(ab: int, ids) -> None:
        for i in ids:
            caster_ok[ab, i] = True

    def set_t(ab: int, ids) -> None:
        for i in ids:
            tgt_ok[ab, i] = True

    set_c(0, {5})
    set_c(1, {30})
    set_c(2, {0, 32})
    set_c(3, {37, 38, 41, 46, 103})
    set_c(4, {37, 38, 41, 46, 103})
    set_c(5, {1, 8}); min_energy[5] = 25.0
    set_c(6, {1, 8})
    set_c(7, all_mobile_non_wk)
    set_c(8, all_mobile_non_wk)
    set_c(9, {67})
    set_c(10, {72, 83})
    set_c(11, {67}); min_energy[11] = 75.0
    set_c(12, {107}); min_energy[12] = 50.0
    set_c(13, {2})
    set_c(14, {46}); min_energy[14] = 100.0
    set_c(15, {46}); min_energy[15] = 150.0
    set_c(16, {61})
    set_c(17, {108})
    set_c(18, {11, 42, 69, 125})
    set_c(19, flying_bldgs)
    caster_ok[20, :] = True
    caster_ok[21, :] = True
    caster_ok[22, :] = True
    set_c(23, {11, 42, 69})
    set_c(24, flying_bldgs)
    set_c(25, {9}); min_energy[25] = 100.0
    set_c(26, {71}); min_energy[26] = 150.0
    set_c(27, {71}); min_energy[27] = 100.0
    set_c(28, {60}); min_energy[28] = 125.0
    set_c(29, {45}); min_energy[29] = 75.0
    set_c(30, {63}); min_energy[30] = 100.0
    set_c(31, {1})
    set_c(32, {134})
    set_c(33, factories)
    set_c(34, {11, 42, 69, 125}); set_t(34, all_ground_loadable)
    set_c(35, {7}); set_t(35, mech_units | terran_bldgs)
    set_c(36, {172}); min_energy[36] = 10.0; set_t(36, protoss_shielded)
    set_c(37, {46}); set_t(37, zerg_non_egg)
    set_c(38, {9}); min_energy[38] = 100.0; set_t(38, mc_targets)
    set_c(39, {34}); min_energy[39] = 50.0; set_t(39, mc_targets)
    set_c(40, all_ground_loadable); set_t(40, {134})
    set_c(41, {9}); min_energy[41] = 75.0; set_t(41, organic_units)
    set_c(42, {1}); min_energy[42] = 100.0; set_t(42, mech_units)
    set_c(43, {12}); min_energy[43] = 150.0; tgt_ok[43, :] = True
    set_c(44, {45}); min_energy[44] = 150.0; set_t(44, broodling_targets)
    set_c(45, {45}); min_energy[45] = 75.0; set_t(45, mc_targets)
    set_c(46, {45}); set_t(46, {106})
    set_c(47, {67}); min_energy[47] = 100.0; set_t(47, mc_targets)
    set_c(48, {63}); min_energy[48] = 50.0; set_t(48, mc_targets)
    set_c(49, {63}); min_energy[49] = 150.0; set_t(49, mc_targets)
    set_c(50, {34}); min_energy[50] = 75.0; set_t(50, mc_targets)
    set_c(51, all_mobile_non_wk | {42})
    set_c(52, all_mobile); set_t(52, mc_targets)
    set_c(53, factories); tgt_ok[53, :] = True
    set_c(54, {36, 59, 97, 131, 132, 141, 143})

    for ab in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 51, 52):
        groupable[ab] = True

    return caster_ok, tgt_ok, min_energy, groupable


class NovaV9Policy(nn.Module):
    """Zero-handicap full Brood War recurrent policy network (Nova v9, 4.94M params)."""

    def __init__(
        self,
        d_model: int = 192,
        spatial_ch: int = 40,
        memory_width: int = 384,
        ent_attn_layers: int = 3,
        memory_layers: int = 2,
    ) -> None:
        super().__init__()
        self.arch = "v9"
        self.is_recurrent = True
        self.d_model = int(d_model)
        self.spatial_ch = int(spatial_ch)
        self.memory_width = int(memory_width)
        self.ent_attn_layers = int(ent_attn_layers)
        self.memory_layers = int(memory_layers)
        self.state_layers = self.memory_layers
        d = self.d_model
        mw = self.memory_width

        self.type_emb = nn.Embedding(232, 24)
        self.order_emb = nn.Embedding(12, 8)
        self.btgt_emb = nn.Embedding(40, 12)
        self.v9_ent_extra = ENT_DIM - 24
        self.unit_input = nn.Sequential(
            nn.Linear(20 + 24 + 8 + 12 + self.v9_ent_extra, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        self.unit_grid_ch = 24
        self.unit_grid = nn.Linear(d, self.unit_grid_ch)
        self.spat_unet = FastSpatialPatchAttnV8(SPATIAL_CH + self.unit_grid_ch + 1, self.spatial_ch)
        self.unit_local = nn.Linear(self.spatial_ch, d)

        n_heads = max(2, d // 32) if (d >= 64 and d % 32 == 0) else (4 if (d % 4 == 0) else 2)
        self.ent_attn = nn.ModuleList([_QKNormAttentionBlock(d, n_heads=n_heads) for _ in range(self.ent_attn_layers)])
        self.n_ent_pools = 4
        self.ent_pool_q = nn.Linear(d, self.n_ent_pools)
        self.ent_pool_proj = nn.Linear(self.n_ent_pools * d, d)

        self.glob_cont_dim = GLOB_DIM - 2 * HIST_LEN
        self.register_buffer("counter_scale", torch.tensor(1.0 / 1024.0))
        self.glob_enc = nn.Sequential(
            nn.Linear(self.glob_cont_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.bldg_inv_dim = 39 * 3 + 2 + 4
        self.bldg_inv_enc = nn.Sequential(
            nn.Linear(self.bldg_inv_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
        )
        self.hist_act_emb = nn.Embedding(NUM_ACTS + 1, 8)
        self.hist_arg_emb = nn.Embedding(ARG_DIM + 1, 8)
        summary_in = d + 10 * self.spatial_ch + d + d + HIST_LEN * 16
        self.summary = nn.Sequential(
            nn.Linear(summary_in, mw),
            nn.LayerNorm(mw),
        )
        self.memory = nn.ModuleList([MinGRUBlock(mw) for _ in range(self.memory_layers)])

        self.n_train = len(TRAIN_VOCAB)
        self.legality_dim = self.n_train + 39 + 39 + 11 + 75 + N_ABILITY
        self.legality_enc = nn.Sequential(
            nn.Linear(self.legality_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.act_head = nn.Linear(mw + 96, NUM_ACTS)
        self.act_emb = nn.Embedding(NUM_ACTS, d)

        self.train_arg_head = nn.Linear(mw + d, ARG_DIM)
        self.build_arg_head = nn.Linear(mw + d, ARG_DIM)
        self.morph_arg_head = nn.Linear(mw + d, ARG_DIM)
        self.res_arg_head = nn.Linear(mw, ARG_DIM)
        self.ab_arg_head = nn.Linear(mw, ARG_DIM)
        self.arg_emb = nn.Embedding(ARG_DIM, d)

        self.unit_q = nn.Linear(mw + 2 * d, d)
        self.unit_k = nn.Linear(d, d)
        self.log_scale_unit = nn.Parameter(torch.tensor(math.log(4.0)))

        self.target_q = nn.Linear(mw + 3 * d, d)
        self.target_k = nn.Linear(d, d)
        self.log_scale_tgt = nn.Parameter(torch.tensor(math.log(4.0)))

        c_coarse = 2 * self.spatial_ch
        self.build_coarse_proj = nn.Conv2d(c_coarse, self.spatial_ch, kernel_size=1)
        self.move_coarse_proj = nn.Conv2d(c_coarse, self.spatial_ch, kernel_size=1)
        self.build_coarse_q = nn.Linear(mw + 2 * d, self.spatial_ch)
        self.move_coarse_q = nn.Linear(mw + 3 * d, self.spatial_ch)
        self.log_scale_bc = nn.Parameter(torch.tensor(math.log(4.0)))
        self.log_scale_mc = nn.Parameter(torch.tensor(math.log(4.0)))

        self.build_fine_proj = nn.Conv2d(self.spatial_ch, self.spatial_ch, kernel_size=1)
        self.move_fine_proj = nn.Conv2d(self.spatial_ch, self.spatial_ch, kernel_size=1)
        self.build_fine_q = nn.Linear(mw + 2 * d + self.spatial_ch, self.spatial_ch)
        self.move_fine_q = nn.Linear(mw + 3 * d + self.spatial_ch, self.spatial_ch)
        self.log_scale_bf = nn.Parameter(torch.tensor(math.log(4.0)))
        self.log_scale_mf = nn.Parameter(torch.tensor(math.log(4.0)))

        self.group_head = nn.Linear(mw + 3 * d, 4)

        self.v_dense_head = nn.Sequential(nn.LayerNorm(mw), nn.Linear(mw, d), nn.GELU(), nn.Linear(d, 1))
        self.v_win_head = nn.Sequential(nn.LayerNorm(mw), nn.Linear(mw, d), nn.GELU(), nn.Linear(d, 1))

        self.register_buffer("build_pos_ch", torch.from_numpy(BUILD_POS_CH_V4.copy()), persistent=False)
        self.register_buffer("ab_is_ground", torch.from_numpy(ABILITY_IS_GROUND.copy()), persistent=False)
        self.register_buffer("ab_is_own_tgt", torch.from_numpy(ABILITY_IS_OWN_TGT.copy()), persistent=False)
        self.register_buffer("ab_is_enemy_tgt", torch.from_numpy(ABILITY_IS_ENEMY_TGT.copy()), persistent=False)
        self.register_buffer("ab_pos_ch", torch.from_numpy(ABILITY_POS_CH.copy()), persistent=False)
        self.register_buffer("ab_is_utility", torch.from_numpy(ABILITY_IS_UTILITY.copy()), persistent=False)

        caster_ok, tgt_ok, min_energy, groupable = _build_v9_ability_tables()
        self.register_buffer("ab_caster_id_ok", torch.from_numpy(caster_ok), persistent=False)
        self.register_buffer("ab_tgt_id_ok", torch.from_numpy(tgt_ok), persistent=False)
        self.register_buffer("ab_caster_min_e", torch.from_numpy((min_energy - 0.5) / 200.0), persistent=False)
        self.register_buffer("ab_is_groupable", torch.from_numpy(groupable), persistent=False)
        self.register_buffer("ent_arange", torch.arange(MAX_ENT, dtype=torch.long), persistent=False)
        self.register_buffer("g_mask_all", torch.tensor([[True, True, True, True]], dtype=torch.bool), persistent=False)
        self.register_buffer("g_mask_gather", torch.tensor([[True, False, True, True]], dtype=torch.bool), persistent=False)
        self.register_buffer("g_mask_single", torch.tensor([[True, False, False, False]], dtype=torch.bool), persistent=False)

    def init_state(self, batch_size: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        return torch.zeros((self.state_layers, batch_size, self.memory_width), dtype=torch.float32, device=device)

    def _ability_caster_mask(self, ents: torch.Tensor, own_ent_mask: torch.Tensor, safe_ab_arg: torch.Tensor) -> torch.Tensor:
        type_id = ents[..., 23].round().long().clamp(0, 231)
        id_ok = self.ab_caster_id_ok[safe_ab_arg].gather(1, type_id)

        hp = ents[..., 8]
        energy = ents[..., 10]
        comp = ents[..., 11] > 0.5
        idle = ents[..., 12] > 0.5
        is_bl = ents[..., 15] > 0.5
        busy_wk = ents[..., 21] > 0.5
        is_cloak = ents[..., 24] > 0.5
        is_burr = ents[..., 25] > 0.5
        cargo = ents[..., 28]
        ammo = ents[..., 29]
        stim_dmat = ents[..., 30]
        b_fly = ents[..., 33] > 0.5
        b_busy = ents[..., 34]
        b_addon = ents[..., 35] > 0.5

        ab = safe_ab_arg.unsqueeze(-1)
        min_e = self.ab_caster_min_e[safe_ab_arg].unsqueeze(-1)

        ok = own_ent_mask & id_ok & (energy >= min_e)
        is_cancel_bldg = ab == 20
        is_cancel_morph = ab == 54
        egg_id = (type_id == 36) | (type_id == 59) | (type_id == 97)
        morph_ok = egg_id | (comp & (b_busy > 0.05))
        comp_ok = _bool_where(is_cancel_bldg, is_bl & (~comp), _bool_where(is_cancel_morph, morph_ok, comp))
        ok = ok & comp_ok

        ok = _bool_where(ab == 2, ok & (hp > 0.25) & (stim_dmat < 0.25), ok)
        ok = _bool_where((ab == 3) | (ab == 7) | (ab == 8) | (ab == 51) | (ab == 52), ok & (~is_burr), ok)
        ok = _bool_where(ab == 4, ok & is_burr, ok)
        ok = _bool_where(ab == 5, ok & (~is_cloak), ok)
        ok = _bool_where(ab == 6, ok & is_cloak, ok)
        ok = _bool_where(ab == 8, ok & (~idle), ok)
        ok = _bool_where(ab == 13, ok & (ammo > 0.01), ok)
        ok = _bool_where(ab == 17, ok & (ammo < 0.25), ok)
        ok = _bool_where((ab == 18) | (ab == 23), ok & (cargo > 0.01), ok)
        ok = _bool_where(ab == 19, ok & (~b_fly) & (b_busy < 0.05), ok)
        ok = _bool_where(ab == 21, ok & is_bl & (b_busy > 0.05) & (type_id != 131) & (type_id != 132) & (type_id != 141) & (type_id != 143), ok)
        ok = _bool_where(ab == 22, ok & is_bl & (b_busy >= 0.45), ok)
        ok = _bool_where(ab == 24, ok & b_fly, ok)
        ok = _bool_where(ab == 32, ok & (~b_addon), ok)
        ok = _bool_where((ab == 33) | (ab == 53), ok & (~b_fly), ok)
        ok = _bool_where(ab == 34, ok & (cargo < 0.99), ok)
        ok = _bool_where((ab == 35) | (ab == 52), ok & (~busy_wk), ok)

        return _bool_where(ok.any(dim=-1, keepdim=True), ok, own_ent_mask)

    def _ability_target_mask(
        self,
        ents: torch.Tensor,
        own_ent_mask: torch.Tensor,
        enemy_mask: torch.Tensor,
        res_mask: torch.Tensor,
        safe_ab_arg: torch.Tensor,
        u_idx: torch.Tensor,
    ) -> torch.Tensor:
        type_id = ents[..., 23].round().long().clamp(0, 231)
        id_ok = self.ab_tgt_id_ok[safe_ab_arg].gather(1, type_id)
        not_self = self.ent_arange.unsqueeze(0) != u_idx.unsqueeze(1)

        hp = ents[..., 8]
        sh = ents[..., 9]
        energy = ents[..., 10]
        comp = ents[..., 11] > 0.5
        is_bl = ents[..., 15] > 0.5
        is_burr = ents[..., 25] > 0.5
        is_halluc = ents[..., 27] > 0.5
        debuff_any = (ents[..., 31] > 0.5) | (ents[..., 32] > 0.5)
        b_addon = ents[..., 35] > 0.5

        ab = safe_ab_arg.unsqueeze(-1)
        is_own = self.ab_is_own_tgt[safe_ab_arg].unsqueeze(-1)

        own_ok = own_ent_mask & id_ok & comp
        caster_tid = type_id.gather(1, u_idx.unsqueeze(1))
        is_bunker_load = (ab == 34) & (caster_tid == 125)
        infantry = (type_id == 0) | (type_id == 1) | (type_id == 32) | (type_id == 34)
        own_ok = _bool_where(ab == 34, own_ok & not_self & (~is_burr) & _bool_where(is_bunker_load, infantry, torch.ones_like(infantry)), own_ok)
        own_ok = _bool_where(ab == 35, own_ok & not_self & (hp < 0.999), own_ok)
        own_ok = _bool_where(ab == 36, own_ok & (sh < 0.999), own_ok)
        own_ok = _bool_where((ab == 37) | (ab == 52), own_ok & not_self, own_ok)
        own_ok = _bool_where(ab == 39, own_ok & debuff_any, own_ok)
        own_ok = _bool_where(ab == 40, own_ok & b_addon, own_ok)
        own_ok = _bool_where(ab == 47, own_ok & (~is_halluc), own_ok)
        own_ok = _bool_where(ab == 53, res_mask | (own_ent_mask & comp & (~is_bl)), own_ok)
        own_fallback = _bool_where(ab == 53, res_mask | own_ent_mask, own_ent_mask)
        own_ok = _bool_where(own_ok.any(dim=-1, keepdim=True), own_ok, own_fallback)

        en_ok = enemy_mask & id_ok
        en_ok = _bool_where(ab == 46, en_ok & (hp < 0.5), en_ok)
        en_ok = _bool_where(ab == 48, en_ok & (~is_bl) & (energy > 0.002), en_ok)
        en_ok = _bool_where(en_ok.any(dim=-1, keepdim=True), en_ok, enemy_mask)

        return _bool_where(is_own, own_ok, en_ok)

    def forward(
        self,
        globals_: torch.Tensor,
        entities: torch.Tensor,
        ent_mask: torch.Tensor,
        worker_mask: torch.Tensor,
        mobile_mask: torch.Tensor,
        combat_mask: torch.Tensor,
        res_mask: torch.Tensor,
        enemy_mask: torch.Tensor,
        spatial: torch.Tensor,
        act_mask: torch.Tensor,
        arg_mask_rows: torch.Tensor,
        pos_mask_all: torch.Tensor,
        state: torch.Tensor,
        rand_u: torch.Tensor,
        temperature: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step ONNX-exportable recurrent inference.

        Returns:
            actions: [B, 6] int64 (act, arg, unit_idx, target_idx, pos_idx, group_mode)
            next_state: [2, B, 384] float32
            v_win: [B] float32 in [-1, 1]
        """
        bsz = entities.shape[0]
        emask = ent_mask.bool()

        cont = entities[..., :20]
        order_id = entities[..., 20].round().long().clamp(0, 11)
        btgt_id = entities[..., 22].round().long().clamp(0, 39)
        type_id = entities[..., 23].round().long().clamp(0, 231)
        extra = entities[..., 24 : 24 + self.v9_ent_extra]

        x = self.unit_input(
            torch.cat((cont, self.type_emb(type_id), self.order_emb(order_id), self.btgt_emb(btgt_id), extra), dim=-1)
        )

        # Exact scatter-add via one_hot matmul (100% WebGPU/WASM portable, zero ScatterElements quirks)
        gx = (entities[..., 4] * 32.0).long().clamp(0, 31)
        gy = (entities[..., 5] * 32.0).long().clamp(0, 31)
        cells = gy * 32 + gx
        mf = emask.unsqueeze(-1).float()
        proj = self.unit_grid(x).float() * mf
        vals = torch.cat((proj, mf), dim=-1)  # [B, E, 25]
        cell_oh = F.one_hot(cells, GRID_CELLS).to(vals.dtype)  # [B, E, 1024]
        grid = torch.bmm(cell_oh.transpose(1, 2), vals)  # [B, 1024, 25]
        cnt = grid[..., -1:]
        norm_feat = grid[..., :-1] / cnt.clamp_min(1.0).sqrt()
        grid_map = torch.cat((norm_feat, cnt.log1p()), dim=-1).transpose(1, 2).reshape(bsz, self.unit_grid_ch + 1, 32, 32)

        s_in = torch.cat((spatial, grid_map.to(spatial.dtype)), dim=1)
        s_map, e8 = self.spat_unet(s_in)

        local = s_map.flatten(2).gather(2, cells.unsqueeze(1).expand(-1, self.spatial_ch, -1)).transpose(1, 2)
        x = x + self.unit_local(local) * emask.unsqueeze(-1).to(x.dtype)

        for blk in self.ent_attn:
            x = blk(x, emask)

        e_scores = self.ent_pool_q(x).transpose(1, 2)
        e_scores = e_scores.masked_fill(~emask.unsqueeze(1), -1e4)
        e_w = F.softmax(e_scores.float(), dim=-1) * emask.unsqueeze(1).float()
        e_pool = self.ent_pool_proj(torch.bmm(e_w.to(x.dtype), x).reshape(bsz, self.n_ent_pools * self.d_model))

        # Exact 2x2 average pool on [B, 80, 8, 8] -> [B, 320]
        reg_avg = e8.reshape(bsz, 2 * self.spatial_ch, 2, 4, 2, 4).mean(dim=(3, 5)).flatten(1)
        reg_max = e8.amax(dim=(-2, -1))

        g_cont = torch.cat((globals_[:, :171], globals_[:, 179:272], globals_[:, 272:273] * self.counter_scale, globals_[:, 273:]), dim=-1)
        g_emb = self.glob_enc(g_cont)
        bldg_inv = torch.cat((globals_[:, 96:135], globals_[:, 192:272], globals_[:, 4:8]), dim=-1)
        inv_e = self.bldg_inv_enc(bldg_inv)
        h_act = globals_[:, 171 : 171 + HIST_LEN].round().long().clamp(0, NUM_ACTS)
        h_arg = globals_[:, 175 : 175 + HIST_LEN].round().long().clamp(0, ARG_DIM)
        hist_e = torch.cat((self.hist_act_emb(h_act), self.hist_arg_emb(h_arg)), dim=-1).flatten(1)

        summary = self.summary(torch.cat((e_pool, reg_avg, reg_max, g_emb, inv_e, hist_e), dim=-1))

        # Recurrent MinGRU step
        h = summary
        new_gru = []
        for i, blk in enumerate(self.memory):
            h, ns = blk.forward_step(h, state[i])
            new_gru.append(ns)
        next_state = torch.stack(new_gru, dim=0)

        # Slice Gumbel uniforms
        u_act = rand_u[:, 0:10]
        u_arg = rand_u[:, 10:90]
        u_unit = rand_u[:, 90:282]
        u_tgt = rand_u[:, 282:474]
        u_coarse = rand_u[:, 474:538]
        u_fine = rand_u[:, 538:554]
        u_grp = rand_u[:, 554:558]

        arg_m_rows = arg_mask_rows.bool()

        # 1. Action type head
        unbuilt_b = (globals_[:, 231:270] < 0.5).to(h.dtype)
        b_m = arg_m_rows[:, 1, :39].to(h.dtype)
        leg_vec = torch.cat(
            (
                arg_m_rows[:, 0, : self.n_train].to(h.dtype),
                b_m,
                b_m * unbuilt_b,
                arg_m_rows[:, 2, :11].to(h.dtype),
                arg_m_rows[:, 3, :75].to(h.dtype),
                arg_m_rows[:, 4, :N_ABILITY].to(h.dtype),
            ),
            dim=-1,
        )
        leg_e = self.legality_enc(leg_vec)
        act_logits = self.act_head(torch.cat((h, leg_e), dim=-1))
        act = _gumbel_sample(act_logits, act_mask, u_act, temperature)
        act_e = self.act_emb(act)

        # 2. Argument head
        morph_mask = arg_m_rows[:, 2]
        ab_bits = arg_m_rows[:, 4, :N_ABILITY]
        has_ab_bits = ab_bits.any(dim=-1, keepdim=True)
        ab_active = _bool_where(has_ab_bits, ab_bits, torch.ones_like(ab_bits))
        ab_pad = torch.zeros((bsz, ARG_DIM - N_ABILITY), device=h.device, dtype=torch.bool)
        ab_mask = torch.cat((ab_active, ab_pad), dim=-1)

        is_gather = act == ACT_GATHER
        is_train = act == ACT_TRAIN
        is_build = act == ACT_BUILD
        is_morph = act == ACT_MORPH_ADDON
        is_res = act == ACT_RESEARCH_UPG
        is_ab = act == ACT_ABILITY

        arg_mask = torch.zeros((bsz, ARG_DIM), device=h.device, dtype=torch.bool)
        arg_mask = _bool_where(is_train.unsqueeze(-1), arg_m_rows[:, 0], arg_mask)
        arg_mask = _bool_where(is_build.unsqueeze(-1), arg_m_rows[:, 1], arg_mask)
        arg_mask = _bool_where(is_morph.unsqueeze(-1), morph_mask, arg_mask)
        arg_mask = _bool_where(is_res.unsqueeze(-1), arg_m_rows[:, 3], arg_mask)
        arg_mask = _bool_where(is_ab.unsqueeze(-1), ab_mask, arg_mask)
        need_arg = is_train | is_build | is_morph | is_res | is_ab

        h_inv = torch.cat((h, inv_e), dim=-1)
        arg_logits = torch.where(is_train.unsqueeze(-1), self.train_arg_head(h_inv), self.ab_arg_head(h))
        arg_logits = torch.where(is_build.unsqueeze(-1), self.build_arg_head(h_inv), arg_logits)
        arg_logits = torch.where(is_morph.unsqueeze(-1), self.morph_arg_head(h_inv), arg_logits)
        arg_logits = torch.where(is_res.unsqueeze(-1), self.res_arg_head(h), arg_logits)

        arg = _gumbel_sample(arg_logits, arg_mask, u_arg, temperature)
        arg_e = torch.where(need_arg.unsqueeze(-1), self.arg_emb(arg), torch.zeros_like(act_e))
        safe_ab_arg = arg.clamp(0, N_ABILITY - 1)

        # 3. Anchor unit pointer
        is_atk = (act == ACT_ATTACK_MOVE) | (act == ACT_ATTACK_UNIT)
        need_unit = is_gather | (act == ACT_MOVE) | is_atk | is_ab
        own_ent_mask = (entities[..., 0] > 0.5) & emask
        cb_mask = combat_mask.bool()
        mob_mask = mobile_mask.bool()
        cb_or_mob = _bool_where(cb_mask.any(dim=-1, keepdim=True), cb_mask, mob_mask)
        ab_caster_mask = self._ability_caster_mask(entities, own_ent_mask, safe_ab_arg)
        unit_mask = _bool_where(
            is_gather.unsqueeze(-1),
            worker_mask.bool(),
            _bool_where(is_ab.unsqueeze(-1), ab_caster_mask, _bool_where(is_atk.unsqueeze(-1), cb_or_mob, mob_mask)),
        )
        uq = self.unit_q(torch.cat((h, act_e, arg_e), dim=-1))
        uk = self.unit_k(x)
        u_logits = _cosine_bmm_nk(uq, uk, self.log_scale_unit, 14.0)
        u_idx = _gumbel_sample(u_logits, unit_mask, u_unit, temperature)
        u_idx = torch.where(need_unit, u_idx, torch.zeros_like(u_idx))

        picked_u_emb = x.gather(1, u_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)).squeeze(1)
        picked_u_emb = torch.where(need_unit.unsqueeze(-1), picked_u_emb, torch.zeros_like(act_e))

        # 4. Target entity pointer
        is_ab_own_tgt = is_ab & self.ab_is_own_tgt[safe_ab_arg]
        is_ab_enemy_tgt = is_ab & self.ab_is_enemy_tgt[safe_ab_arg]
        need_tgt = is_gather | (act == ACT_ATTACK_UNIT) | is_ab_own_tgt | is_ab_enemy_tgt
        ab_tgt_mask = self._ability_target_mask(entities, own_ent_mask, enemy_mask.bool(), res_mask.bool(), safe_ab_arg, u_idx)
        tgt_mask = _bool_where(
            is_gather.unsqueeze(-1),
            res_mask.bool(),
            _bool_where(is_ab.unsqueeze(-1), ab_tgt_mask, enemy_mask.bool()),
        )
        tq = self.target_q(torch.cat((h, act_e, picked_u_emb, arg_e), dim=-1))
        tk = self.target_k(x)
        t_logits = _cosine_bmm_nk(tq, tk, self.log_scale_tgt, 14.0)
        t_idx = _gumbel_sample(t_logits, tgt_mask, u_tgt, temperature)
        t_idx = torch.where(need_tgt, t_idx, torch.zeros_like(t_idx))

        # 5. Hierarchical Coarse (8x8) + Fine (4x4) Spatial Head
        is_ab_ground = is_ab & self.ab_is_ground[safe_ab_arg]
        pos_masks_all = pos_mask_all.bool()
        safe_b_arg = arg.clamp(0, 38)
        b_ch = self.build_pos_ch[safe_b_arg]
        ab_ch = self.ab_pos_ch[safe_ab_arg]
        pos_ch = torch.where(is_build, b_ch, torch.where(is_ab_ground, ab_ch, torch.zeros_like(b_ch)))
        pos_mask = pos_masks_all.gather(1, pos_ch.view(bsz, 1, 1).expand(bsz, 1, GRID_CELLS)).squeeze(1)

        pm_blk = pos_mask.view(bsz, 8, 4, 8, 4).permute(0, 1, 3, 2, 4).reshape(bsz, 64, 16)
        coarse_mask = pm_blk.any(dim=-1)

        c_b_map = self.build_coarse_proj(e8).reshape(bsz, self.spatial_ch, 64)
        c_m_map = self.move_coarse_proj(e8).reshape(bsz, self.spatial_ch, 64)
        c_b_q = self.build_coarse_q(torch.cat((h, arg_e, inv_e), dim=-1))
        c_m_q = self.move_coarse_q(torch.cat((h, act_e, picked_u_emb, arg_e), dim=-1))
        c_logits = torch.where(
            is_build.unsqueeze(-1),
            _cosine_bmm_cn(c_b_q, c_b_map, self.log_scale_bc, 10.0),
            _cosine_bmm_cn(c_m_q, c_m_map, self.log_scale_mc, 8.0),
        )
        c_idx = _gumbel_sample(c_logits, coarse_mask, u_coarse, temperature)

        fine_mask = pm_blk.gather(1, c_idx.view(bsz, 1, 1).expand(bsz, 1, 16)).squeeze(1)
        c_feat_map = torch.where(is_build.view(bsz, 1, 1), c_b_map, c_m_map)
        picked_c_feat = c_feat_map.gather(2, c_idx.view(bsz, 1, 1).expand(bsz, self.spatial_ch, 1)).squeeze(2)

        s_blk = s_map.view(bsz, self.spatial_ch, 8, 4, 8, 4).permute(0, 2, 4, 3, 5, 1).reshape(bsz, 64, 16, self.spatial_ch)
        s_sel = s_blk.gather(1, c_idx.view(bsz, 1, 1, 1).expand(bsz, 1, 16, self.spatial_ch)).squeeze(1)
        f_b_sel = F.linear(s_sel, self.build_fine_proj.weight.squeeze(-1).squeeze(-1), self.build_fine_proj.bias).transpose(1, 2)
        f_m_sel = F.linear(s_sel, self.move_fine_proj.weight.squeeze(-1).squeeze(-1), self.move_fine_proj.bias).transpose(1, 2)

        f_b_q = self.build_fine_q(torch.cat((h, arg_e, inv_e, picked_c_feat), dim=-1))
        f_m_q = self.move_fine_q(torch.cat((h, act_e, picked_u_emb, picked_c_feat, arg_e), dim=-1))
        f_logits = torch.where(
            is_build.unsqueeze(-1),
            _cosine_bmm_cn(f_b_q, f_b_sel, self.log_scale_bf, 10.0),
            _cosine_bmm_cn(f_m_q, f_m_sel, self.log_scale_mf, 8.0),
        )
        f_idx = _gumbel_sample(f_logits, fine_mask, u_fine, temperature)
        p_idx = ((c_idx // 8) * 4 + (f_idx // 4)) * 32 + ((c_idx % 8) * 4 + (f_idx % 4))

        # 6. Group selection head
        g_all = self.g_mask_all.expand(bsz, 4)
        g_gather = self.g_mask_gather.expand(bsz, 4)
        g_single = self.g_mask_single.expand(bsz, 4)
        ab_grp_mask = _bool_where(self.ab_is_groupable[safe_ab_arg].unsqueeze(-1), g_all, g_single)
        sq_mask = _bool_where(is_gather.unsqueeze(-1), g_gather, _bool_where(is_ab.unsqueeze(-1), ab_grp_mask, g_all))
        sq_logits = self.group_head(torch.cat((h, act_e, picked_u_emb, arg_e), dim=-1))
        sq_flag = _gumbel_sample(sq_logits, sq_mask, u_grp, temperature)

        v_win = torch.tanh(self.v_win_head(h).squeeze(-1))
        actions = torch.stack((act, arg, u_idx, t_idx, p_idx, sq_flag), dim=-1)
        return actions, next_state, v_win


def load_nova_v9(ckpt_path: str | Path, device: str | torch.device = "cpu") -> Tuple[NovaV9Policy, Dict]:
    ck = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    pol = NovaV9Policy(
        d_model=ck.get("d_model", 192),
        spatial_ch=ck.get("spatial_ch", 40),
        ent_attn_layers=ck.get("ent_attn_layers", 3),
        memory_width=ck.get("memory_width", 384),
        memory_layers=ck.get("memory_layers", 2),
    )
    pol.load_state_dict(ck["model"], strict=True)
    pol.to(device).eval()
    return pol, ck
