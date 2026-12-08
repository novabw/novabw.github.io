// Pure-BWAPI Nova v9 constants, vocabularies, and ability helpers (zero OpenBW headers).
#pragma once

#include <memory>
#include <BWAPI.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace nova_bot {

static constexpr int MAX_ENT = 192;
static constexpr int ENT_DIM = 36;
static constexpr int GLOB_DIM = 315;
static constexpr int GRID_SIDE = 32;
static constexpr int GRID_CELLS = GRID_SIDE * GRID_SIDE;  // 1024
static constexpr int SPATIAL_CH = 23;
static constexpr int NUM_ACTS = 10;
static constexpr int ARG_DIM = 80;
static constexpr int ARG_MASK_ROWS = 5;
static constexpr int POS_MASK_CH = 6;
static constexpr int HIST_LEN = 4;
static constexpr int RAND_U_DIM = 558;
static constexpr int MEM_LAYERS = 2;
static constexpr int MEM_WIDTH = 384;
static constexpr int STEP_FRAMES = 24;
static constexpr int REF_MAX_FRAMES = 43200;

enum ActId : int {
    ACT_NOOP = 0,
    ACT_GATHER = 1,
    ACT_TRAIN = 2,
    ACT_BUILD = 3,
    ACT_MORPH_ADDON = 4,
    ACT_RESEARCH_UPG = 5,
    ACT_MOVE = 6,
    ACT_ATTACK_MOVE = 7,
    ACT_ATTACK_UNIT = 8,
    ACT_ABILITY = 9,
};

static constexpr int N_TRAIN = 38;
static constexpr int TRAIN_VOCAB[N_TRAIN] = {
    7, 0, 34, 32, 1, 2, 5, 3, 8, 11, 9, 12,
    64, 65, 66, 67, 61, 69, 83, 84, 70, 60, 72, 71,
    41, 42, 37, 38, 103, 43, 47, 45, 46, 39, 44, 62,
    58, 50,
};
static constexpr int TRAIN_RACE[N_TRAIN] = {
    1,1,1,1,1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,
    0,0,0,0,0,0,0,0,0,0,0,0,
    1,0,
};

static constexpr int N_BUILD = 39;
static constexpr int BUILD_VOCAB[N_BUILD] = {
    106, 109, 110, 111, 112, 122, 125, 124, 113, 123, 114, 116,
    154, 156, 157, 160, 166, 162, 164, 172, 155, 159, 171, 163, 165, 167,
    131, 149, 142, 139, 135, 143, 141, 138, 140, 136, 134,
    169, 170,
};

static constexpr int N_ADDON_MORPH = 11;
static constexpr int ADDON_MORPH_VOCAB[N_ADDON_MORPH] = {
    107, 120, 115, 117, 118,
    132, 133, 137, 146, 144,
    108,
};
static constexpr int ADDON_MORPH_RACE[N_ADDON_MORPH] = {
    1,1,1,1,1, 0,0,0,0,0, 1,
};

static constexpr int N_TECH = 25;
static constexpr int TECH_VOCAB[N_TECH] = {
    0,  // Stim_Packs
    5,  // Tank_Siege_Mode
    1,  // Lockdown
    3,  // Spider_Mines
    9,  // Cloaking_Field
    10, // Personnel_Cloaking
    19, // Psionic_Storm
    11, // Burrowing
    32, // Lurker_Aspect
    15, // Plague
    17, // Ensnare
    16, // Consume
    8,  // Yamato_Gun
    7,  // Irradiate
    2,  // EMP_Shockwave
    24, // Restoration
    30, // Optical_Flare
    20, // Hallucination
    21, // Recall
    22, // Stasis_Field
    25, // Disruption_Web
    27, // Mind_Control
    31, // Maelstrom
    13, // Spawn_Broodlings
    18, // Parasite
};
static constexpr int TECH_RACE[N_TECH] = {
    1,1,1,1,1,1, 2, 0,0,0,0,0,
    1,1,1,1,1, 2,2,2,2,2,2, 0,0,
};

static constexpr int N_UPG = 50;
static constexpr int UPG_VOCAB[N_UPG] = {
    0, 7, 1, 8, 16, 17, 54,
    5, 13, 15, 33, 34, 35, 37,
    3, 10, 11, 4, 12, 24, 25, 26, 27, 28,
    2, 9, 22, 51, 23, 21, 20, 19,
    6, 14, 36, 43, 39, 38, 41, 42, 40, 44, 47, 49,
    29, 30, 52, 53, 31, 32,
};
static constexpr int UPG_RACE[N_UPG] = {
    1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,
    0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,
    0,0,0,0,0,0,
};

enum AbilityIdx : int {
    AB_SIEGE = 0,
    AB_UNSIEGE = 1,
    AB_STIM = 2,
    AB_BURROW = 3,
    AB_UNBURROW = 4,
    AB_CLOAK = 5,
    AB_DECLOAK = 6,
    AB_HOLD = 7,
    AB_STOP = 8,
    AB_MORPH_ARCHON = 9,
    AB_TRAIN_FIGHTER = 10,
    AB_PSIONIC_STORM = 11,
    AB_SCANNER_SWEEP = 12,
    AB_SPIDER_MINE = 13,
    AB_DARK_SWARM = 14,
    AB_PLAGUE = 15,
    AB_MORPH_DARK_ARCHON = 16,
    AB_ARM_NUKE = 17,
    AB_UNLOAD_ALL = 18,
    AB_LIFTOFF = 19,
    AB_CANCEL_BLDG = 20,
    AB_CANCEL_QUEUE = 21,
    AB_CANCEL_RES_UPG = 22,
    AB_UNLOAD_AT_POS = 23,
    AB_LAND = 24,
    AB_EMP = 25,
    AB_RECALL = 26,
    AB_STASIS = 27,
    AB_DISRUPTION_WEB = 28,
    AB_ENSNARE = 29,
    AB_MAELSTROM = 30,
    AB_NUKE_STRIKE = 31,
    AB_NYDUS_EXIT = 32,
    AB_RALLY_POS = 33,
    AB_LOAD = 34,
    AB_REPAIR = 35,
    AB_RECHARGE_SHIELDS = 36,
    AB_CONSUME = 37,
    AB_DEFENSIVE_MATRIX = 38,
    AB_RESTORATION = 39,
    AB_ENTER_NYDUS = 40,
    AB_IRRADIATE = 41,
    AB_LOCKDOWN = 42,
    AB_YAMATO = 43,
    AB_BROODLING = 44,
    AB_PARASITE = 45,
    AB_INFEST_CC = 46,
    AB_HALLUCINATION = 47,
    AB_FEEDBACK = 48,
    AB_MIND_CONTROL = 49,
    AB_OPTICAL_FLARE = 50,
    AB_PATROL = 51,
    AB_FOLLOW = 52,
    AB_RALLY_UNIT = 53,
    AB_CANCEL_MORPH = 54,
    N_ABILITY = 55,
};

static constexpr int ABILITY_TOGGLE_CD = 240;
static constexpr int ABILITY_UNIT_TOGGLE_CD = 48;
static constexpr int ABILITY_UNIT_BURROW_CD = 120;
static constexpr int ABILITY_RALLY_CD = 240;
static constexpr int ABILITY_STANCE_CD = 240;
static constexpr int ABILITY_LAND_CD = 240;
static constexpr int ABILITY_CANCEL_CD = 720;
static constexpr int ABILITY_TRANSPORT_CD = 120;
static constexpr int ABILITY_REPAIR_CD = 240;

// Compact tracked own unit/building types for globals[40..95] (56 slots) — MUST match nova_env.cpp!
static constexpr int SUMMARY_TYPES[56] = {
    // Workers (0..2)
    7, 64, 41,
    // Depots (3..7)
    106, 154, 131, 132, 133,
    // Supply & gas (8..13)
    109, 156, 42, 110, 157, 149,
    // Production (14..20)
    111, 113, 114, 160, 155, 167, 120,
    // Key tech (21..33)
    112, 122, 123, 116, 164, 166, 163, 165, 159, 142, 135, 141, 139,
    // Static defense (34..38)
    124, 125, 162, 146, 144,
    // Core combat units (39..55)
    0, 34, 32, 2, 5, 3, 8,
    65, 66, 67, 61, 83, 84,
    37, 38, 103, 43,
};

static inline bool is_cancel_ability(int ab) {
    return ab == AB_CANCEL_BLDG || ab == AB_CANCEL_QUEUE || ab == AB_CANCEL_RES_UPG || ab == AB_CANCEL_MORPH;
}
static inline bool is_toggle_ability(int ab) {
    return ab == AB_LIFTOFF;
}
static inline bool is_unit_toggle_ability(int ab) {
    return ab == AB_SIEGE || ab == AB_UNSIEGE || ab == AB_BURROW || ab == AB_UNBURROW ||
           ab == AB_CLOAK || ab == AB_DECLOAK;
}
static inline bool is_ground_ability(int ab) {
    return (ab >= AB_PSIONIC_STORM && ab <= AB_PLAGUE) || (ab >= AB_UNLOAD_AT_POS && ab <= AB_RALLY_POS) || ab == AB_PATROL;
}
static inline bool is_own_tgt_ability(int ab) {
    return (ab >= AB_LOAD && ab <= AB_ENTER_NYDUS) || ab == AB_HALLUCINATION || ab == AB_FOLLOW || ab == AB_RALLY_UNIT;
}
static inline bool is_enemy_tgt_ability(int ab) {
    return (ab >= AB_IRRADIATE && ab <= AB_INFEST_CC) || (ab >= AB_FEEDBACK && ab <= AB_OPTICAL_FLARE);
}
static inline bool is_burrowable_zerg_id(int id) {
    return id == 37 || id == 38 || id == 41 || id == 46 || id == 103;
}
static inline bool is_worker_id(int id) { return id == 7 || id == 64 || id == 41; }
static inline bool is_gas_bldg_id(int id) { return id == 110 || id == 157 || id == 149; }
static inline bool is_depot_id(int id) { return id == 106 || id == 154 || id == 131 || id == 132 || id == 133; }
static inline bool is_mineral_id(int id) { return id == 176 || id == 177 || id == 178; }
static inline bool is_geyser_id(int id) { return id == 188; }
static inline bool is_passive_bldg_id(int id) {
    return id == 109 || id == 110 || id == 124 || id == 125 ||
           id == 156 || id == 157 || id == 162 || id == 172 ||
           id == 149 || id == 144 || id == 146 || id == 134;
}
static inline bool is_factory_bldg_id(int id) {
    return id == 106 || id == 111 || id == 113 || id == 114 || id == 130 ||
           id == 131 || id == 132 || id == 133 ||
           id == 154 || id == 155 || id == 160 || id == 167;
}
static inline bool is_priority_combat_id(int id) {
    switch (id) {
        case 1: case 2: case 5: case 8: case 9: case 11: case 12: case 30: case 34: case 58:
        case 45: case 46: case 103:
        case 60: case 63: case 67: case 68: case 69: case 71: case 72: case 83: case 84:
            return true;
        default:
            return false;
    }
}
static inline bool is_noncombat_support_id(int id) {
    return id == 67 || id == 63 || id == 69 || id == 11 || id == 84 || id == 9 || id == 46 || id == 45;
}
static inline int build_vocab_index(int unit_id) {
    for (int i = 0; i < N_BUILD; ++i) {
        if (BUILD_VOCAB[i] == unit_id) return i;
    }
    return -1;
}
static inline int race_to_nova_id(BWAPI::Race r) {
    if (r == BWAPI::Races::Zerg) return 0;
    if (r == BWAPI::Races::Terran) return 1;
    if (r == BWAPI::Races::Protoss) return 2;
    return -1;
}
static inline float unit_material_value(BWAPI::UnitType ut) {
    int id = ut.getID();
    if (id == 35 || id == 36 || id == 40 || id == 73 || id == 85) return 0.0f;
    float v = float(ut.mineralPrice()) + 1.5f * float(ut.gasPrice());
    if (id == 37 || id == 47) v *= 0.5f;
    if (id == 68) v = 400.0f;
    if (id == 63) v = 550.0f;
    return v;
}
static inline bool unit_has_removable_debuff(BWAPI::Unit u) {
    if (!u || !u->exists()) return false;
    return u->isLockedDown() || u->isPlagued() || u->isIrradiated() || u->isEnsnared() ||
           u->isBlind() || u->isParasited() || u->isMaelstrommed() || u->getAcidSporeCount() > 0;
}
static inline bool is_worker_inflight_build(BWAPI::Unit u) {
    if (!u || !u->exists()) return false;
    auto oid = u->getOrder().getID();
    return oid == BWAPI::Orders::Enum::PlaceBuilding ||
           oid == BWAPI::Orders::Enum::DroneBuild || oid == BWAPI::Orders::Enum::DroneStartBuild ||
           oid == BWAPI::Orders::Enum::DroneLand ||
           oid == BWAPI::Orders::Enum::PlaceProtossBuilding || oid == BWAPI::Orders::Enum::CreateProtossBuilding;
}
static inline bool is_worker_busy_building(BWAPI::Unit u) {
    if (!u || !u->exists()) return false;
    return is_worker_inflight_build(u) || u->getOrder().getID() == BWAPI::Orders::Enum::ConstructingBuilding;
}
static inline bool is_worker_free_for_build(BWAPI::Unit u) {
    if (!u || !u->exists() || !u->isCompleted() || u->isBurrowed() || u->isLoaded()) return false;
    if (!is_worker_id(u->getType().getID())) return false;
    if (u->getOrder().getID() == BWAPI::Orders::Enum::HarvestGas) return false;
    return !is_worker_busy_building(u);
}
static inline bool is_unit_idle(BWAPI::Unit u) {
    if (!u || !u->exists()) return true;
    auto oid = u->getOrder().getID();
    return oid == BWAPI::Orders::Enum::PlayerGuard || oid == BWAPI::Orders::Enum::Nothing ||
           oid == BWAPI::Orders::Enum::Stop || oid == BWAPI::Orders::Enum::Guard;
}
static inline int worker_inflight_build_idx(BWAPI::Unit u) {
    if (!is_worker_inflight_build(u)) return -1;
    BWAPI::UnitType bt = u->getBuildType();
    // In BWAPI 4.4.0, getBuildType() returns None for DroneBuild/DroneStartBuild/CreateProtossBuilding,
    // while getTrainingQueue() still exposes buildQueue[buildQueueSlot % 5].
    if (bt == BWAPI::UnitTypes::None || bt == BWAPI::UnitTypes::Unknown) {
        const auto& tq = u->getTrainingQueue();
        if (!tq.empty()) bt = tq.front();
    }
    if (bt == BWAPI::UnitTypes::None || bt == BWAPI::UnitTypes::Unknown) return -1;
    return build_vocab_index(bt.getID());
}
static inline int classify_order_cat(BWAPI::Unit u) {
    if (!u || !u->exists()) return 0;
    auto oid = u->getOrder().getID();
    if (oid == BWAPI::Orders::Enum::PlayerGuard || oid == BWAPI::Orders::Enum::Nothing ||
        oid == BWAPI::Orders::Enum::Stop || oid == BWAPI::Orders::Enum::Guard) return 0;
    if (oid == BWAPI::Orders::Enum::MoveToMinerals || oid == BWAPI::Orders::Enum::WaitForMinerals ||
        oid == BWAPI::Orders::Enum::MiningMinerals || oid == BWAPI::Orders::Enum::ReturnMinerals) return 1;
    if (oid == BWAPI::Orders::Enum::MoveToGas || oid == BWAPI::Orders::Enum::WaitForGas ||
        oid == BWAPI::Orders::Enum::HarvestGas || oid == BWAPI::Orders::Enum::ReturnGas) return 2;
    if (is_worker_inflight_build(u)) return 3;
    if (oid == BWAPI::Orders::Enum::ConstructingBuilding || oid == BWAPI::Orders::Enum::BuildingLand) return 4;
    if (oid == BWAPI::Orders::Enum::Move || oid == BWAPI::Orders::Enum::Follow || oid == BWAPI::Orders::Enum::Patrol) return 5;
    if (oid == BWAPI::Orders::Enum::AttackMove || oid == BWAPI::Orders::Enum::AttackTile) return 6;
    if (oid == BWAPI::Orders::Enum::AttackUnit || oid == BWAPI::Orders::Enum::HoldPosition) return 7;
    if (oid == BWAPI::Orders::Enum::Train || oid == BWAPI::Orders::Enum::TrainFighter ||
        oid == BWAPI::Orders::Enum::ZergUnitMorph || oid == BWAPI::Orders::Enum::ZergBuildingMorph ||
        oid == BWAPI::Orders::Enum::PlaceAddon) return 8;
    if (oid == BWAPI::Orders::Enum::ResearchTech || oid == BWAPI::Orders::Enum::Upgrade) return 9;
    if (oid == BWAPI::Orders::Enum::Sieging || oid == BWAPI::Orders::Enum::Unsieging ||
        oid == BWAPI::Orders::Enum::Burrowing || oid == BWAPI::Orders::Enum::Unburrowing ||
        oid == BWAPI::Orders::Enum::CastPsionicStorm || oid == BWAPI::Orders::Enum::PlaceMine ||
        oid == BWAPI::Orders::Enum::Cloak || oid == BWAPI::Orders::Enum::Decloak ||
        oid == BWAPI::Orders::Enum::ArchonWarp) return 10;
    return 11;
}

}  // namespace nova_bot
