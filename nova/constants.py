"""Nova v9 observation/action dimensions, vocabularies, and ability routing tables."""

from __future__ import annotations

import numpy as np

MAX_ENT = 192
ENT_DIM = 36
GLOB_DIM = 315
GRID_SIDE = 32
GRID_CELLS = GRID_SIDE * GRID_SIDE
SPATIAL_CH = 23
NUM_ACTS = 10
ARG_DIM = 80
ARG_MASK_ROWS = 5
POS_MASK_CH = 6
N_ABILITY = 55
HIST_LEN = 4

ACT_NOOP = 0
ACT_GATHER = 1
ACT_TRAIN = 2
ACT_BUILD = 3
ACT_MORPH_ADDON = 4
ACT_RESEARCH_UPG = 5
ACT_MOVE = 6
ACT_ATTACK_MOVE = 7
ACT_ATTACK_UNIT = 8
ACT_ABILITY = 9

ACT_NAMES = (
    "NOOP",
    "GATHER",
    "TRAIN",
    "BUILD",
    "MORPH_ADDON",
    "RESEARCH_UPG",
    "MOVE",
    "ATTACK_MOVE",
    "ATTACK_UNIT",
    "ABILITY",
)

TRAIN_VOCAB = (
    7, 0, 34, 32, 1, 2, 5, 3, 8, 11, 9, 12,
    64, 65, 66, 67, 61, 69, 83, 84, 70, 60, 72, 71,
    41, 42, 37, 38, 103, 43, 47, 45, 46, 39, 44, 62,
    58, 50,
)

BUILD_VOCAB = (
    106, 109, 110, 111, 112, 122, 125, 124, 113, 123, 114, 116,
    154, 156, 157, 160, 166, 162, 164, 172, 155, 159, 171, 163, 165, 167,
    131, 149, 142, 139, 135, 143, 141, 138, 140, 136, 134,
    169, 170,
)

_GAS_IDS = {110, 157, 149}
_DEPOT_IDS = {106, 154, 131}
_PYLON_REQ_IDS = {160, 166, 162, 164, 172, 155, 159, 171, 163, 165, 167, 169, 170}
_CREEP_REQ_IDS = {142, 139, 135, 143, 141, 138, 140, 136, 134}

BUILD_POS_CH_V4 = np.array(
    [
        4 if tid in _GAS_IDS else (5 if tid in _DEPOT_IDS else (2 if tid in _PYLON_REQ_IDS else (3 if tid in _CREEP_REQ_IDS else 1)))
        for tid in BUILD_VOCAB
    ],
    dtype=np.int64,
)

ABILITY_IS_GROUND = np.array(
    [(((11 <= i <= 15) or (23 <= i <= 33) or i == 51)) for i in range(N_ABILITY)],
    dtype=np.bool_,
)
ABILITY_IS_OWN_TGT = np.array(
    [(((34 <= i <= 40) or i in (47, 52, 53))) for i in range(N_ABILITY)],
    dtype=np.bool_,
)
ABILITY_IS_ENEMY_TGT = np.array(
    [(((41 <= i <= 46) or (48 <= i <= 50))) for i in range(N_ABILITY)],
    dtype=np.bool_,
)
ABILITY_POS_CH = np.array(
    [3 if i == 32 else (1 if i == 24 else 0) for i in range(N_ABILITY)],
    dtype=np.int64,
)
_UTILITY_ABILITY_IDS = {7, 8, 19, 20, 21, 22, 24, 33, 35, 51, 52, 53, 54}
ABILITY_IS_UTILITY = np.array([i in _UTILITY_ABILITY_IDS for i in range(N_ABILITY)], dtype=np.bool_)

# Total uniform random numbers consumed per step by Gumbel-max sampling:
# act(10) + arg(80) + unit(192) + target(192) + coarse(64) + fine(16) + group(4) = 558
RAND_U_DIM = NUM_ACTS + ARG_DIM + MAX_ENT + MAX_ENT + 64 + 16 + 4
