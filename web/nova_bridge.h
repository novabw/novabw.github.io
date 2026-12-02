// web/nova_bridge.h — Native Nova v9 observation extractor & action executor
// operating directly on OpenBW's live bwgame::state + bwgame::action_functions.
// Zero BWAPI dependency; compiles cleanly to wasm32-wasi with -fno-exceptions.
#pragma once

#include "bwgame.h"
#include "actions.h"
#include "replay_saver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace nova_web {

using namespace bwgame;

#ifndef NOVA_MAX_ENT
#define NOVA_MAX_ENT 192
#endif

static constexpr int MAX_ENT = NOVA_MAX_ENT;
static constexpr int ENT_DIM = 36;
static constexpr int GLOB_DIM = 315;
static constexpr int GRID_SIDE = 32;
static constexpr int GRID_CELLS = GRID_SIDE * GRID_SIDE;  // 1024
static constexpr int SPATIAL_CH = 23;
static constexpr int NUM_ACTS = 10;
static constexpr int ARG_DIM = 80;
static constexpr int ARG_MASK_ROWS = 5;
static constexpr int POS_MASK_CH = 6;
static constexpr int METRIC_DIM = 19;
static constexpr int HIST_LEN = 4;
static constexpr int PRIV_GLOB_DIM = 64;
static constexpr int PRIV_GRID_DIM = 64;  // 8x8 coarse true enemy presence

// Atomic factored action IDs (zero scripts, strictly legality-masked).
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

// arg_mask rows (ARG_MASK_ROWS=5 rows of ARG_DIM=80):
//   row 0 -> ACT_TRAIN (38 trainable/morphable unit types, incl. Infested Terran)
//   row 1 -> ACT_BUILD (39 buildable structure types, incl. Nydus Canal)
//   row 2 -> ACT_MORPH_ADDON (11 building morphs + Terran addons, incl. Nuclear Silo)
//   row 3 -> ACT_RESEARCH_UPG (all 25 Brood War techs [0..24] + all 50 upgrades [25..74])
//   row 4 -> ACT_ABILITY (all 55 Brood War abilities/spells/transports/patrol/follow/rally/cancels)
static constexpr int TRAIN_VOCAB[38] = {
    // Terran (0..11)
    7,   // SCV
    0,   // Marine
    34,  // Medic
    32,  // Firebat
    1,   // Ghost
    2,   // Vulture
    5,   // Siege Tank
    3,   // Goliath
    8,   // Wraith
    11,  // Dropship
    9,   // Science Vessel
    12,  // Battlecruiser
    // Protoss (12..23)
    64,  // Probe
    65,  // Zealot
    66,  // Dragoon
    67,  // High Templar
    61,  // Dark Templar
    69,  // Shuttle
    83,  // Reaver
    84,  // Observer
    70,  // Scout
    60,  // Corsair
    72,  // Carrier
    71,  // Arbiter
    // Zerg (24..35)
    41,  // Drone
    42,  // Overlord
    37,  // Zergling
    38,  // Hydralisk
    103, // Lurker
    43,  // Mutalisk
    47,  // Scourge
    45,  // Queen
    46,  // Defiler
    39,  // Ultralisk
    44,  // Guardian
    62,  // Devourer
    // Appended BW units (36..37) — preserves legacy 0..36 checkpoint indices!
    58,  // Terran Valkyrie
    50,  // Zerg Infested Terran
};
static constexpr int N_TRAIN = 38;
static constexpr int TRAIN_RACE[N_TRAIN] = {
    1,1,1,1,1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,
    0,0,0,0,0,0,0,0,0,0,0,0,
    1,0,
};

static constexpr int BUILD_VOCAB[39] = {
    // Terran (0..11)
    106, // Command Center
    109, // Supply Depot
    110, // Refinery
    111, // Barracks
    112, // Academy
    122, // Engineering Bay
    125, // Bunker
    124, // Missile Turret
    113, // Factory
    123, // Armory
    114, // Starport
    116, // Science Facility
    // Protoss (12..25)
    154, // Nexus
    156, // Pylon
    157, // Assimilator
    160, // Gateway
    166, // Forge
    162, // Photon Cannon
    164, // Cybernetics Core
    172, // Shield Battery
    155, // Robotics Facility
    159, // Observatory
    171, // Robotics Support Bay
    163, // Citadel of Adun
    165, // Templar Archives
    167, // Stargate
    // Zerg (26..36)
    131, // Hatchery
    149, // Extractor
    142, // Spawning Pool
    139, // Evolution Chamber
    135, // Hydralisk Den
    143, // Creep Colony
    141, // Spire
    138, // Queens Nest
    140, // Ultralisk Cavern
    136, // Defiler Mound
    134, // Nydus Canal
    // Appended Protoss T3 (37..38) — preserves existing 0..36 checkpoint indices!
    169, // Fleet Beacon
    170, // Arbiter Tribunal
};
static constexpr int N_BUILD = 39;

static constexpr int ADDON_MORPH_VOCAB[11] = {
    // Terran addons (0..4)
    107, // Comsat Station
    120, // Machine Shop
    115, // Control Tower
    117, // Covert Ops
    118, // Physics Lab
    // Zerg building morphs (5..9)
    132, // Lair
    133, // Hive
    137, // Greater Spire
    146, // Sunken Colony
    144, // Spore Colony
    // Appended Terran addon (10)
    108, // Nuclear Silo
};
static constexpr int N_ADDON_MORPH = 11;
static constexpr int ADDON_MORPH_RACE[N_ADDON_MORPH] = {
    1,1,1,1,1, 0,0,0,0,0, 1,
};

// All 25 Brood War tech researches [0..24] (legacy 0..11 preserved verbatim!)
static constexpr int TECH_VOCAB[25] = {
    // Legacy 0..11
    int(TechTypes::Stim_Packs),          // 0  T
    int(TechTypes::Tank_Siege_Mode),     // 1  T
    int(TechTypes::Lockdown),            // 2  T
    int(TechTypes::Spider_Mines),        // 3  T
    int(TechTypes::Cloaking_Field),      // 4  T
    int(TechTypes::Personnel_Cloaking),  // 5  T
    int(TechTypes::Psionic_Storm),       // 6  P
    int(TechTypes::Burrowing),           // 7  Z
    int(TechTypes::Lurker_Aspect),       // 8  Z
    int(TechTypes::Plague),              // 9  Z
    int(TechTypes::Ensnare),             // 10 Z
    int(TechTypes::Consume),             // 11 Z
    // Appended 13 missing BW techs (12..24)
    int(TechTypes::Yamato_Gun),          // 12 T
    int(TechTypes::Irradiate),           // 13 T
    int(TechTypes::EMP_Shockwave),       // 14 T
    int(TechTypes::Restoration),         // 15 T
    int(TechTypes::Optical_Flare),       // 16 T
    int(TechTypes::Hallucination),       // 17 P
    int(TechTypes::Recall),              // 18 P
    int(TechTypes::Stasis_Field),        // 19 P
    int(TechTypes::Disruption_Web),      // 20 P
    int(TechTypes::Mind_Control),        // 21 P
    int(TechTypes::Maelstrom),           // 22 P
    int(TechTypes::Spawn_Broodlings),    // 23 Z
    int(TechTypes::Parasite),            // 24 Z
};
static constexpr int N_TECH = 25;
static constexpr int TECH_RACE[N_TECH] = {
    1,1,1,1,1,1, 2, 0,0,0,0,0,
    1,1,1,1,1, 2,2,2,2,2,2, 0,0,
};

// All 50 Brood War upgrades [0..49] -> arg_mask row 3 slot = N_TECH + idx (25..74)
// Legacy 0..23 preserved in exact order!
static constexpr int UPG_VOCAB[50] = {
    // Legacy Terran (0..6)
    int(UpgradeTypes::Terran_Infantry_Armor),
    int(UpgradeTypes::Terran_Infantry_Weapons),
    int(UpgradeTypes::Terran_Vehicle_Plating),
    int(UpgradeTypes::Terran_Vehicle_Weapons),
    int(UpgradeTypes::U_238_Shells),
    int(UpgradeTypes::Ion_Thrusters),
    int(UpgradeTypes::Charon_Boosters),
    // Legacy Protoss (7..13)
    int(UpgradeTypes::Protoss_Ground_Armor),
    int(UpgradeTypes::Protoss_Ground_Weapons),
    int(UpgradeTypes::Protoss_Plasma_Shields),
    int(UpgradeTypes::Singularity_Charge),
    int(UpgradeTypes::Leg_Enhancements),
    int(UpgradeTypes::Scarab_Damage),
    int(UpgradeTypes::Gravitic_Drive),
    // Legacy Zerg (14..23)
    int(UpgradeTypes::Zerg_Carapace),
    int(UpgradeTypes::Zerg_Melee_Attacks),
    int(UpgradeTypes::Zerg_Missile_Attacks),
    int(UpgradeTypes::Zerg_Flyer_Carapace),
    int(UpgradeTypes::Zerg_Flyer_Attacks),
    int(UpgradeTypes::Ventral_Sacs),
    int(UpgradeTypes::Antennae),
    int(UpgradeTypes::Pneumatized_Carapace),
    int(UpgradeTypes::Metabolic_Boost),
    int(UpgradeTypes::Adrenal_Glands),
    // Appended Terran (24..31)
    int(UpgradeTypes::Terran_Ship_Plating),
    int(UpgradeTypes::Terran_Ship_Weapons),
    int(UpgradeTypes::Apollo_Reactor),
    int(UpgradeTypes::Caduceus_Reactor),
    int(UpgradeTypes::Colossus_Reactor),
    int(UpgradeTypes::Moebius_Reactor),
    int(UpgradeTypes::Ocular_Implants),
    int(UpgradeTypes::Titan_Reactor),
    // Appended Protoss (32..43)
    int(UpgradeTypes::Protoss_Air_Armor),
    int(UpgradeTypes::Protoss_Air_Weapons),
    int(UpgradeTypes::Reaver_Capacity),
    int(UpgradeTypes::Carrier_Capacity),
    int(UpgradeTypes::Gravitic_Boosters),
    int(UpgradeTypes::Sensor_Array),
    int(UpgradeTypes::Apial_Sensors),
    int(UpgradeTypes::Gravitic_Thrusters),
    int(UpgradeTypes::Khaydarin_Amulet),
    int(UpgradeTypes::Khaydarin_Core),
    int(UpgradeTypes::Argus_Jewel),
    int(UpgradeTypes::Argus_Talisman),
    // Appended Zerg (44..49)
    int(UpgradeTypes::Muscular_Augments),
    int(UpgradeTypes::Grooved_Spines),
    int(UpgradeTypes::Chitinous_Plating),
    int(UpgradeTypes::Anabolic_Synthesis),
    int(UpgradeTypes::Gamete_Meiosis),
    int(UpgradeTypes::Metasynaptic_Node),
};
static constexpr int N_UPG = 50;
static constexpr int UPG_RACE[N_UPG] = {
    1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,
    0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,
    0,0,0,0,0,0,
};

// Complete Brood War unit/building abilities [0..50] in dedicated arg_mask row 4.
// Legacy 0..15 preserved at exact indices!
enum AbilityIdx : int {
    // Legacy no-target (0..10)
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
    // Legacy ground-targeted (11..15)
    AB_PSIONIC_STORM = 11,
    AB_SCANNER_SWEEP = 12,
    AB_SPIDER_MINE = 13,
    AB_DARK_SWARM = 14,
    AB_PLAGUE = 15,
    // New no-target (16..22)
    AB_MORPH_DARK_ARCHON = 16,
    AB_ARM_NUKE = 17,
    AB_UNLOAD_ALL = 18,
    AB_LIFTOFF = 19,
    AB_CANCEL_BLDG = 20,
    AB_CANCEL_QUEUE = 21,
    AB_CANCEL_RES_UPG = 22,
    // New ground-targeted (23..33)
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
    // New own-unit-targeted (34..40)
    AB_LOAD = 34,
    AB_REPAIR = 35,
    AB_RECHARGE_SHIELDS = 36,
    AB_CONSUME = 37,
    AB_DEFENSIVE_MATRIX = 38,
    AB_RESTORATION = 39,
    AB_ENTER_NYDUS = 40,
    // New enemy-unit-targeted (41..46)
    AB_IRRADIATE = 41,
    AB_LOCKDOWN = 42,
    AB_YAMATO = 43,
    AB_BROODLING = 44,
    AB_PARASITE = 45,
    AB_INFEST_CC = 46,
    // New own-unit-targeted (47) + enemy-unit-targeted (48..50)
    AB_HALLUCINATION = 47,
    AB_FEEDBACK = 48,
    AB_MIND_CONTROL = 49,
    AB_OPTICAL_FLARE = 50,
    // v9 full Brood War player commands (51..54) — strictly appended!
    AB_PATROL = 51,
    AB_FOLLOW = 52,
    AB_RALLY_UNIT = 53,
    AB_CANCEL_MORPH = 54,
    N_ABILITY = 55,
};

static constexpr int ABILITY_TOGGLE_CD = 240;     // 10s per-seat cooldown on AB_LIFTOFF
static constexpr int ABILITY_UNIT_TOGGLE_CD = 48; // 2s per-unit cooldown on Siege/Cloak/Lurker-Burrow
static constexpr int ABILITY_UNIT_BURROW_CD = 120;// 5s per-unit cooldown on non-Lurker burrow toggle
static constexpr int ABILITY_RALLY_CD = 240;      // 10s per-seat cooldown on AB_RALLY_POS/UNIT
static constexpr int ABILITY_STANCE_CD = 240;     // 10s per-seat cooldown on AB_HOLD/AB_STOP
static constexpr int ABILITY_LAND_CD = 240;       // 10s per-seat cooldown on AB_LAND
static constexpr int ABILITY_CANCEL_CD = 720;     // 30s per-seat cooldown on AB_CANCEL_*
static constexpr int ABILITY_TRANSPORT_CD = 120;  // 5s Bunker-only cooldown on AB_LOAD/AB_UNLOAD_ALL (flying transports unthrottled!)
static constexpr int ABILITY_REPAIR_CD = 240;     // 10s per-seat cooldown on AB_REPAIR
static inline bool unit_has_removable_debuff(const unit_t* u) {
    return u && (u->plague_timer > 0 || u->ensnare_timer > 0 || u->irradiate_timer > 0 ||
                 u->lockdown_timer > 0 || u->blinded_by != 0 || u->parasite_flags != 0 ||
                 u->maelstrom_timer > 0 || u->acid_spore_count > 0);
}
static inline bool is_cancel_ability(int ab) {
    return ab == AB_CANCEL_BLDG || ab == AB_CANCEL_QUEUE || ab == AB_CANCEL_RES_UPG || ab == AB_CANCEL_MORPH;
}
static inline bool is_toggle_ability(int ab) {
    return ab == AB_LIFTOFF;
}
static inline bool is_unit_toggle_ability(int ab) {
    return ab == AB_SIEGE || ab == AB_UNSIEGE ||
           ab == AB_BURROW || ab == AB_UNBURROW ||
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
    return id == 37 || id == 38 || id == 41 || id == 46 || id == 103;  // Zergling, Hydra, Drone, Defiler, Lurker
}
static inline bool is_noncombat_support_id(int id) {
    // Weaponless casters, transports, detectors that would suicide if swept into mixed ATTACK_MOVE/ATTACK_UNIT waves
    return id == 67 || id == 63 || id == 69 || id == 11 || id == 84 || id == 9 || id == 46 || id == 45;
}
static inline bool is_priority_combat_id(int id) {
    // Casters, transports, detectors, siege/capital/tech units that must NEVER be evicted from entity caps
    switch (id) {
        case 1: case 2: case 5: case 8: case 9: case 11: case 12: case 30: case 34: case 58:
        case 45: case 46: case 103:
        case 60: case 63: case 67: case 68: case 69: case 71: case 72: case 83: case 84:
            return true;
        default: return false;
    }
}

// Compact tracked own unit/building types for globals[40..95] (56 slots)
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

static inline bool is_worker_id(int id) { return id == 7 || id == 64 || id == 41; }
static inline bool is_gas_bldg_id(int id) { return id == 110 || id == 157 || id == 149; }
static inline bool is_depot_id(int id) { return id == 106 || id == 154 || id == 131 || id == 132 || id == 133; }
static inline bool is_prod_bldg_id(int id) {
    return id == 111 || id == 113 || id == 114 || id == 160 || id == 155 || id == 167 ||
           id == 131 || id == 132 || id == 133;
}
static inline bool is_tech_bldg_id(int id) {
    switch (id) {
        case 112: case 113: case 114: case 116: case 117: case 118: case 120: case 122: case 123:
        case 164: case 163: case 165: case 166: case 155: case 159: case 171: case 167: case 169: case 170:
        case 142: case 135: case 132: case 133: case 141: case 137: case 138: case 139: case 140: case 136:
            return true;
        default: return false;
    }
}

static inline bool is_passive_bldg_id(int id) {
    // Buildings that can never train, morph/addon, or research/upgrade -> skip 82-entry check in pack_seat
    switch (id) {
        case 109: case 110: case 124: case 125: // Supply Depot, Refinery, Turret, Bunker
        case 156: case 157: case 162: case 172: // Pylon, Assimilator, Cannon, Shield Battery
        case 149: case 146: case 144: case 134: // Extractor, Sunken, Spore, Nydus
        case 107:                               // Comsat
            return true;
        default: return false;
    }
}

static inline int norm_tech_bldg_unlock_bit(int id) {
    // Maps 28 unique tech buildings onto 128-bit unlocks_mask: bits [38..63] + [100..101]
    static constexpr int TECH_BLDG_IDS[28] = {
        // Terran (9): 38..46
        112, 122, 113, 120, 123, 114, 116, 118, 117,
        // Protoss (10): 47..56
        166, 164, 155, 171, 159, 163, 165, 167, 169, 170,
        // Zerg (9): 57..63 + 100..101
        139, 135, 132, 141, 138, 133, 140, 136, 137,
    };
    for (int i = 0; i < 28; ++i) {
        if (TECH_BLDG_IDS[i] == id) {
            return (i < 26) ? (38 + i) : (100 + (i - 26));
        }
    }
    return -1;
}

static inline int norm_combat_unlock_bit(int id) {
    if (id == 30) id = 5;  // Siege Tank siege mode -> Siege Tank
    // Map combat/specialist unit types onto bit index [0..37] (bits 0,12,24,25 are unused worker/overlord slots)
    for (int i = 0; i < N_TRAIN; ++i) {
        if (TRAIN_VOCAB[i] == id) {
            if (is_worker_id(id) || id == 42) return -1;
            return i;  // 36 = Terran_Valkyrie
        }
    }
    if (id == 68) return 37;  // Archon
    if (id == 63) return 25;  // Dark Archon (reuses unused Overlord slot)
    return -1;
}

static inline float unit_material_value(const unit_type_t* ut) {
    if (!ut) return 0.0f;
    int id = (int)ut->id;
    if (id == 35 || id == 36 || id == 40 || id == 73 || id == 85) return 0.0f;  // larva/egg/broodling/scarab/interceptor
    float v = float(ut->mineral_cost) + 1.5f * float(ut->gas_cost);
    if (id == 37 || id == 47) v *= 0.5f;  // Zergling & Scourge: 2 per egg
    if (id == 68) v = 400.0f;  // Archon (2 HT)
    if (id == 63) v = 550.0f;  // Dark Archon (2 DT)
    return v;
}


struct NovaActionFunctions : public action_functions {
    int p_slots[2] = {0, 1};
    NovaActionFunctions(state& st, action_state& ast, int s0, int s1)
        : action_functions(st, ast) {
        p_slots[0] = s0;
        p_slots[1] = s1;
    }
};

struct GameInstance {
    state* st = nullptr;
    const game_state* game = nullptr;
    action_state* ast = nullptr;
    replay_saver_state* replay = nullptr;
    int slots[2] = {0, 1};
    int races[2] = {1, 1};
    int map_w = 128;
    int map_h = 128;
    xy starts[2]{};
    std::vector<int> playable_slots;
    std::array<xy, 12> all_start_pos{};

    std::array<float, 4 * GRID_CELLS> static_grid{};
    struct BaseSpot {
        int tx = 0;
        int ty = 0;
        int cell = 0;
        xy center_px{0, 0};
    };
    std::vector<BaseSpot> base_spots;

    std::array<std::array<unit_t*, MAX_ENT>, 2> ent_ptrs{};
    std::array<int, 2> ent_count{};
    std::array<std::array<unit_t*, N_TRAIN>, 2> train_producer{};
    std::array<std::array<unit_t*, N_ADDON_MORPH>, 2> morph_producer{};
    std::array<std::array<unit_t*, N_TECH + N_UPG>, 2> res_producer{};
    std::array<std::array<unit_t*, N_ABILITY>, 2> ability_unit{};
    std::array<std::array<unit_t*, N_ABILITY>, 2> ability_target{};
    std::array<unit_t*, 2> ability_ht2{};
    std::array<unit_t*, 2> ability_dt2{};

    int ability_toggle_cd_until[2] = {0, 0};
    int ability_rally_cd_until[2] = {0, 0};
    int ability_stance_cd_until[2] = {0, 0};
    int ability_land_cd_until[2] = {0, 0};
    int ability_cancel_cd_until[2] = {0, 0};
    int ability_stim_cd_until[2] = {0, 0};
    int ability_transport_cd_until[2] = {0, 0};
    int ability_repair_cd_until[2] = {0, 0};
    std::unordered_map<uint32_t, int> unit_toggle_cd[2];

    std::array<std::array<uint8_t, GRID_CELLS>, 2> last_seen_enemy_bldg{};
    std::array<std::array<float, GRID_CELLS>, 2> fog_staleness{};
    std::array<std::array<float, GRID_CELLS>, 2> remembered_resources{};
    std::array<std::array<int, HIST_LEN>, 2> hist_act{};
    std::array<std::array<int, HIST_LEN>, 2> hist_arg{};
};

struct ObsBuffers {
    std::array<float, 2 * GLOB_DIM> globals_arr{};
    std::array<float, 2 * MAX_ENT * ENT_DIM> entities_arr{};
    std::array<uint8_t, 2 * MAX_ENT> ent_mask_arr{};
    std::array<uint8_t, 2 * MAX_ENT> worker_mask_arr{};
    std::array<uint8_t, 2 * MAX_ENT> mobile_mask_arr{};
    std::array<uint8_t, 2 * MAX_ENT> combat_mask_arr{};
    std::array<uint8_t, 2 * MAX_ENT> res_mask_arr{};
    std::array<uint8_t, 2 * MAX_ENT> enemy_mask_arr{};
    std::array<float, 2 * SPATIAL_CH * GRID_CELLS> spatial_arr{};
    std::array<uint8_t, 2 * NUM_ACTS> act_mask_arr{};
    std::array<uint8_t, 2 * ARG_MASK_ROWS * ARG_DIM> arg_mask_arr{};
    std::array<uint8_t, 2 * POS_MASK_CH * GRID_CELLS> pos_mask_arr{};

    float* globals = nullptr;
    float* entities = nullptr;
    uint8_t* ent_mask = nullptr;
    uint8_t* worker_mask = nullptr;
    uint8_t* mobile_mask = nullptr;
    uint8_t* combat_mask = nullptr;
    uint8_t* res_mask = nullptr;
    uint8_t* enemy_mask = nullptr;
    float* spatial = nullptr;
    uint8_t* act_mask = nullptr;
    uint8_t* arg_mask = nullptr;
    uint8_t* pos_mask = nullptr;

    ObsBuffers() {
        globals = globals_arr.data();
        entities = entities_arr.data();
        ent_mask = ent_mask_arr.data();
        worker_mask = worker_mask_arr.data();
        mobile_mask = mobile_mask_arr.data();
        combat_mask = combat_mask_arr.data();
        res_mask = res_mask_arr.data();
        enemy_mask = enemy_mask_arr.data();
        spatial = spatial_arr.data();
        act_mask = act_mask_arr.data();
        arg_mask = arg_mask_arr.data();
        pos_mask = pos_mask_arr.data();
    }
};

class NovaBridge {
public:
    GameInstance inst_;
    ObsBuffers bufs_;
    bool ready_ = false;
    std::string hud_buf_;

    void init(state* st, const game_state* gs, action_state* ast, replay_saver_state* rep, int s0, int r0, int s1, int r1) {
        inst_ = GameInstance{};
        inst_.st = st;
        inst_.game = gs;
        inst_.ast = ast;
        inst_.replay = rep;
        inst_.slots[0] = s0;
        inst_.slots[1] = s1;
        inst_.races[0] = r0;
        inst_.races[1] = r1;
        inst_.map_w = (int)gs->map_tile_width;
        inst_.map_h = (int)gs->map_tile_height;
        inst_.starts[0] = gs->start_locations[s0];
        inst_.starts[1] = gs->start_locations[s1];
        for (int i = 0; i < 8; ++i) {
            inst_.all_start_pos[i] = gs->start_locations[i];
            if (gs->start_locations[i] != xy()) {
                inst_.playable_slots.push_back(i);
            }
        }
        for (int s = 0; s < 2; ++s) {
            inst_.hist_act[s].fill(NUM_ACTS);
            inst_.hist_arg[s].fill(ARG_DIM);
        }
        auto& g = inst_;
        // Precompute static 32x32 map channels (walkable, buildable, height, resources)
        g.static_grid.fill(0.0f);
        for (int cy = 0; cy < GRID_SIDE; ++cy) {
            int ty0 = (cy * g.map_h) / GRID_SIDE;
            int ty1 = std::max(ty0 + 1, ((cy + 1) * g.map_h) / GRID_SIDE);
            for (int cx = 0; cx < GRID_SIDE; ++cx) {
                int tx0 = (cx * g.map_w) / GRID_SIDE;
                int tx1 = std::max(tx0 + 1, ((cx + 1) * g.map_w) / GRID_SIDE);
                int cnt = 0, walk = 0, build = 0;
                float hsum = 0.0f;
                for (int ty = ty0; ty < ty1 && ty < g.map_h; ++ty) {
                    for (int tx = tx0; tx < tx1 && tx < g.map_w; ++tx) {
                        const auto& tile = g.st->tiles[ty * g.map_w + tx];
                        ++cnt;
                        if (tile.flags & tile_t::flag_walkable) ++walk;
                        if (!(tile.flags & (tile_t::flag_unbuildable | tile_t::flag_partially_walkable))) ++build;
                        int lv = (tile.flags & tile_t::flag_very_high) ? 2 : ((tile.flags & tile_t::flag_high) ? 1 : 0);
                        hsum += float(lv) * 0.5f;
                    }
                }
                int cell = cy * GRID_SIDE + cx;
                float inv = cnt > 0 ? (1.0f / float(cnt)) : 0.0f;
                g.static_grid[0 * GRID_CELLS + cell] = float(walk) * inv;
                g.static_grid[1 * GRID_CELLS + cell] = float(build) * inv;
                g.static_grid[2 * GRID_CELLS + cell] = hsum * inv;
            }
        }
        // Mark mineral/geyser cells on static channel 3 (weighted by initial capacity) and seed per-seat memory
        struct ResBox { xy pos; int x0, y0, x1, y1; bool is_min; int res_cnt; };
        std::vector<ResBox> all_res;
        std::vector<size_t> min_idxs;
        std::vector<size_t> gas_idxs;
        for (unit_t* u : ptr(g.st->visible_units)) {
            if (!u || !u->unit_type || !u->sprite) continue;
            if (!(u->unit_type->flags & unit_type_t::flag_resource)) continue;
            int cx = std::clamp((u->sprite->position.x / 32) * GRID_SIDE / std::max(1, g.map_w), 0, GRID_SIDE - 1);
            int cy = std::clamp((u->sprite->position.y / 32) * GRID_SIDE / std::max(1, g.map_h), 0, GRID_SIDE - 1);
            int cell = cy * GRID_SIDE + cx;
            float rval = float(u->building.resource.resource_count) / 1500.0f;
            g.static_grid[3 * GRID_CELLS + cell] = std::min(1.0f, g.static_grid[3 * GRID_CELLS + cell] + std::max(0.15f, rval));
            int id = (int)u->unit_type->id;
            bool is_min = (id == (int)UnitTypes::Resource_Mineral_Field ||
                           id == (int)UnitTypes::Resource_Mineral_Field_Type_2 ||
                           id == (int)UnitTypes::Resource_Mineral_Field_Type_3);
            bool is_gas = (id == (int)UnitTypes::Resource_Vespene_Geyser);
            if (is_min || is_gas) {
                int hw = u->unit_type->placement_size.x / 2;
                int hh = u->unit_type->placement_size.y / 2;
                xy p = u->sprite->position;
                size_t idx = all_res.size();
                all_res.push_back(ResBox{p, p.x - hw, p.y - hh, p.x + hw, p.y + hh, is_min, u->building.resource.resource_count});
                if (is_min && u->building.resource.resource_count >= 100) min_idxs.push_back(idx);
                if (is_gas) gas_idxs.push_back(idx);
            }
        }
        std::memcpy(g.remembered_resources[0].data(), g.static_grid.data() + 3 * GRID_CELLS, GRID_CELLS * sizeof(float));
        std::memcpy(g.remembered_resources[1].data(), g.static_grid.data() + 3 * GRID_CELLS, GRID_CELLS * sizeof(float));

        // Precompute exact single-best 4x3 depot tile for every mineral cluster (>=4 patches) using 8x8 mini-tile ground BFS
        g.base_spots.clear();
        const int mmw = g.map_w * 4, mmh = g.map_h * 4;
        auto mini_flags = [&](int mx, int my) -> uint16_t {
            size_t idx = (size_t)(my / 4) * (size_t)g.map_w + (size_t)(mx / 4);
            return g.st->game->vf4[g.st->tiles_mega_tile_index[idx]].flags[(my & 3) * 4 + (mx & 3)];
        };
        auto mini_walk = [&](int mx, int my) -> bool {
            if (mx < 0 || my < 0 || mx >= mmw || my >= mmh) return false;
            return (mini_flags(mx, my) & vf4_entry::flag_walkable) != 0;
        };
        auto mini_elev = [&](int mx, int my) -> int {
            uint16_t f = mini_flags(mx, my);
            return (f & vf4_entry::flag_very_high) ? 3
                 : ((f & vf4_entry::flag_high) ? 2 : ((f & vf4_entry::flag_middle) ? 1 : 0));
        };
        std::vector<uint8_t> res_block(mmw * mmh, 0);
        for (const auto& r : all_res) {
            int mx0 = std::max(0, r.x0 / 8), mx1 = std::min(mmw, (r.x1 + 7) / 8);
            int my0 = std::max(0, r.y0 / 8), my1 = std::min(mmh, (r.y1 + 7) / 8);
            for (int my = my0; my < my1; ++my)
                for (int mx = mx0; mx < mx1; ++mx) res_block[my * mmw + mx] = 1;
        }
        std::vector<uint8_t> vis(min_idxs.size(), 0);
        for (size_t i = 0; i < min_idxs.size(); ++i) {
            if (vis[i]) continue;
            std::vector<size_t> cl;
            std::vector<size_t> q = {i};
            vis[i] = 1;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                size_t cur = q[qi];
                cl.push_back(min_idxs[cur]);
                xy cp = all_res[min_idxs[cur]].pos;
                for (size_t j = 0; j < min_idxs.size(); ++j) {
                    if (vis[j]) continue;
                    xy np = all_res[min_idxs[j]].pos;
                    int64_t dx = np.x - cp.x, dy = np.y - cp.y;
                    if (dx * dx + dy * dy <= 320LL * 320LL) {
                        vis[j] = 1;
                        q.push_back(j);
                    }
                }
            }
            if (cl.size() < 4) continue;
            int min_tx = g.map_w, max_tx = 0, min_ty = g.map_h, max_ty = 0;
            for (size_t ri : cl) {
                int tx = all_res[ri].pos.x / 32;
                int ty = all_res[ri].pos.y / 32;
                min_tx = std::min(min_tx, tx); max_tx = std::max(max_tx, tx);
                min_ty = std::min(min_ty, ty); max_ty = std::max(max_ty, ty);
            }
            int xlo = std::max(0, min_tx - 10);
            int xhi = std::min(g.map_w - 4, max_tx + 7);
            int ylo = std::max(0, min_ty - 9);
            int yhi = std::min(g.map_h - 3, max_ty + 7);
            int mlx = std::max(0, (xlo - 2) * 4), mhx = std::min(mmw - 1, (xhi + 6) * 4);
            int mly = std::max(0, (ylo - 2) * 4), mhy = std::min(mmh - 1, (yhi + 5) * 4);
            int lw = mhx - mlx + 1, lh = mhy - mly + 1;

            int elev_cnt[4] = {0, 0, 0, 0};
            for (size_t ri : cl) {
                int cx_m = std::clamp(all_res[ri].pos.x / 8, 0, mmw - 1);
                int cy_m = std::clamp(all_res[ri].pos.y / 8, 0, mmh - 1);
                ++elev_cnt[mini_elev(cx_m, cy_m)];
            }
            int cl_elev = 0;
            for (int e = 1; e < 4; ++e) if (elev_cnt[e] > elev_cnt[cl_elev]) cl_elev = e;

            std::vector<size_t> cl_res = cl;
            std::vector<double> cl_w(cl.size(), 1.0);
            for (size_t gi : gas_idxs) {
                xy gp = all_res[gi].pos;
                int gmx = std::clamp(gp.x / 8, 0, mmw - 1), gmy = std::clamp(gp.y / 8, 0, mmh - 1);
                if (mini_elev(gmx, gmy) != cl_elev) continue;
                for (size_t ri : cl) {
                    xy mp = all_res[ri].pos;
                    int64_t dx = gp.x - mp.x, dy = gp.y - mp.y;
                    if (dx * dx + dy * dy <= 384LL * 384LL) {
                        cl_res.push_back(gi);
                        cl_w.push_back(1.5);
                        break;
                    }
                }
            }

            std::vector<int> reach_cnt(lw * lh, 0);
            std::vector<double> dist_sum(lw * lh, 0.0);
            std::vector<int> dmap(lw * lh);
            std::vector<std::pair<int, int>> bq;
            bq.reserve(lw * lh);
            for (size_t k = 0; k < cl_res.size(); ++k) {
                const auto& r = all_res[cl_res[k]];
                std::fill(dmap.begin(), dmap.end(), 999);
                bq.clear();
                int rx0 = std::max(mlx, r.x0 / 8 - 1), rx1 = std::min(mhx, (r.x1 + 7) / 8);
                int ry0 = std::max(mly, r.y0 / 8 - 1), ry1 = std::min(mhy, (r.y1 + 7) / 8);
                for (int my = ry0; my <= ry1; ++my) {
                    for (int mx = rx0; mx <= rx1; ++mx) {
                        if (res_block[my * mmw + mx] || !mini_walk(mx, my) || mini_elev(mx, my) != cl_elev) continue;
                        int li = (my - mly) * lw + (mx - mlx);
                        if (dmap[li] > 0) { dmap[li] = 0; bq.emplace_back(mx, my); }
                    }
                }
                for (size_t bi = 0; bi < bq.size(); ++bi) {
                    auto [cx_m, cy_m] = bq[bi];
                    int d = dmap[(cy_m - mly) * lw + (cx_m - mlx)];
                    if (d >= 48) continue;
                    static constexpr int D4[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
                    for (int dir = 0; dir < 4; ++dir) {
                        int nx = cx_m + D4[dir][0], ny = cy_m + D4[dir][1];
                        if (nx < mlx || nx > mhx || ny < mly || ny > mhy) continue;
                        int ni = (ny - mly) * lw + (nx - mlx);
                        if (dmap[ni] <= d + 1 || res_block[ny * mmw + nx] || !mini_walk(nx, ny) || mini_elev(nx, ny) != cl_elev) continue;
                        dmap[ni] = d + 1;
                        bq.emplace_back(nx, ny);
                    }
                }
                double w = cl_w[k];
                for (int idx = 0; idx < lw * lh; ++idx) {
                    if (dmap[idx] < 999) {
                        reach_cnt[idx] += 1;
                        dist_sum[idx] += w * double(dmap[idx]) * double(dmap[idx]);
                    }
                }
            }

            int best_tx = -1, best_ty = -1, best_reach = -1;
            double best_score = 1e30;
            for (int ty = ylo; ty <= yhi; ++ty) {
                for (int tx = xlo; tx <= xhi; ++tx) {
                    bool ok = true;
                    for (int dy = 0; dy < 3 && ok; ++dy) {
                        for (int dx = 0; dx < 4; ++dx) {
                            const auto& t = g.st->tiles[(ty + dy) * g.map_w + (tx + dx)];
                            if (t.flags & (tile_t::flag_unbuildable | tile_t::flag_partially_walkable)) { ok = false; break; }
                        }
                    }
                    if (!ok) continue;
                    if (mini_elev(tx * 4 + 8, ty * 4 + 6) != cl_elev) continue;
                    int bx0 = 32 * (tx - 3), by0 = 32 * (ty - 3);
                    int bx1 = 32 * (tx + 7), by1 = 32 * (ty + 6);
                    for (const auto& r : all_res) {
                        if (r.x0 < bx1 && r.x1 > bx0 && r.y0 < by1 && r.y1 > by0) { ok = false; break; }
                    }
                    if (!ok) continue;
                    int c_reach = 0;
                    double c_dist = 1e30;
                    int dmx0 = tx * 4, dmy0 = ty * 4;
                    for (int dy = 0; dy < 12; dy += 2) {
                        for (int dx = 0; dx < 16; dx += 2) {
                            int li = (dmy0 + dy - mly) * lw + (dmx0 + dx - mlx);
                            if (reach_cnt[li] > c_reach || (reach_cnt[li] == c_reach && dist_sum[li] < c_dist)) {
                                c_reach = reach_cnt[li];
                                c_dist = dist_sum[li];
                            }
                        }
                    }
                    if (c_reach < (int)cl.size() / 2) continue;
                    double cx = tx * 32.0 + 64.0, cy = ty * 32.0 + 48.0, euc = 0.0;
                    for (size_t k = 0; k < cl_res.size(); ++k) {
                        double dx = cx - all_res[cl_res[k]].pos.x, dy = cy - all_res[cl_res[k]].pos.y;
                        euc += cl_w[k] * (dx * dx + dy * dy);
                    }
                    double sc = c_dist * 64.0 + 0.15 * euc;
                    if (c_reach > best_reach || (c_reach == best_reach && sc < best_score)) {
                        best_reach = c_reach; best_score = sc; best_tx = tx; best_ty = ty;
                    }
                }
            }
            if (best_tx >= 0) {
                xy cpx(best_tx * 32 + 64, best_ty * 32 + 48);
                bool dup = false;
                for (const auto& prev : g.base_spots) {
                    int64_t dx = prev.center_px.x - cpx.x, dy = prev.center_px.y - cpx.y;
                    if (dx * dx + dy * dy <= 160LL * 160LL) { dup = true; break; }
                }
                if (!dup) g.base_spots.push_back(GameInstance::BaseSpot{best_tx, best_ty, px_to_cell(g, cpx), cpx});
            }
        }
        ready_ = true;
    }

    void set_replay(replay_saver_state* rep) { inst_.replay = rep; }

    xy cell_to_center_px(const GameInstance& g, int cell) const {
        int cx = cell % GRID_SIDE;
        int cy = cell / GRID_SIDE;
        int tx = std::clamp(((cx * 2 + 1) * g.map_w) / (2 * GRID_SIDE), 0, g.map_w - 1);
        int ty = std::clamp(((cy * 2 + 1) * g.map_h) / (2 * GRID_SIDE), 0, g.map_h - 1);
        return xy(tx * 32 + 16, ty * 32 + 16);
    }

    int px_to_cell(const GameInstance& g, xy pos) const {
        int tx = std::clamp(pos.x / 32, 0, g.map_w - 1);
        int ty = std::clamp(pos.y / 32, 0, g.map_h - 1);
        int cx = std::clamp((tx * GRID_SIDE) / std::max(1, g.map_w), 0, GRID_SIDE - 1);
        int cy = std::clamp((ty * GRID_SIDE) / std::max(1, g.map_h), 0, GRID_SIDE - 1);
        return cy * GRID_SIDE + cx;
    }

    const order_type_t* build_order_for_race(const NovaActionFunctions& af, int race_id) const {
        if (race_id == 0) return af.get_order_type(Orders::DroneStartBuild);
        if (race_id == 2) return af.get_order_type(Orders::PlaceProtossBuilding);
        return af.get_order_type(Orders::PlaceBuilding);
    }

    bool find_legal_build_tile_in_cell(
        const GameInstance& g,
        const NovaActionFunctions& af,
        int owner,
        unit_t* worker,
        const unit_type_t* ut,
        int cell,
        xy_t<size_t>& out_tile
    ) const {
        // Special case: gas buildings snap to the exact visible geyser inside or near the cell
        if (is_gas_bldg_id((int)ut->id)) {
            xy cpx = cell_to_center_px(g, cell);
            unit_t* best_g = nullptr;
            int64_t best_d2 = 1LL << 60;
            for (unit_t* u : ptr(g.st->visible_units)) {
                if (!u || !u->unit_type || !u->sprite) continue;
                if (u->unit_type->id != UnitTypes::Resource_Vespene_Geyser) continue;
                if (!(u->sprite->visibility_flags & (1 << owner))) continue;
                xy_t<size_t> tp((size_t)(u->sprite->position.x - ut->placement_size.x / 2) / 32u,
                                (size_t)(u->sprite->position.y - ut->placement_size.y / 2) / 32u);
                xy place_px(int(tp.x * 32) + ut->placement_size.x / 2, int(tp.y * 32) + ut->placement_size.y / 2);
                if (!af.can_place_building(worker, owner, ut, place_px, false, false)) continue;
                int64_t dx = u->sprite->position.x - cpx.x;
                int64_t dy = u->sprite->position.y - cpx.y;
                int64_t d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_g = u;
                    out_tile = tp;
                }
            }
            return best_g != nullptr;
        }

        int cx = cell % GRID_SIDE;
        int cy = cell / GRID_SIDE;
        int tx0 = (cx * g.map_w) / GRID_SIDE;
        int ty0 = (cy * g.map_h) / GRID_SIDE;
        int tx1 = std::max(tx0 + 1, ((cx + 1) * g.map_w) / GRID_SIDE);
        int ty1 = std::max(ty0 + 1, ((cy + 1) * g.map_h) / GRID_SIDE);
        int pw = ut->placement_size.x / 32;
        int ph = ut->placement_size.y / 32;

        bool snap_min = is_depot_id((int)ut->id);
        if (snap_min && !g.base_spots.empty()) {
            const GameInstance::BaseSpot* best_bs = nullptr;
            int best_cd = 999;
            for (const auto& bs : g.base_spots) {
                int bcx = bs.cell % GRID_SIDE;
                int bcy = bs.cell / GRID_SIDE;
                int cd = std::max(std::abs(bcx - cx), std::abs(bcy - cy));
                if (cd <= 1 && cd < best_cd) {
                    if (af.can_place_building(worker, owner, ut, bs.center_px, false, false)) {
                        best_cd = cd;
                        best_bs = &bs;
                        if (cd == 0) break;
                    }
                }
            }
            if (best_bs) {
                out_tile = xy_t<size_t>((size_t)best_bs->tx, (size_t)best_bs->ty);
                return true;
            }
        }
        xy min_ref(0, 0);
        bool has_min_ref = false;
        if (snap_min) {
            xy cpx = cell_to_center_px(g, cell);
            int64_t best_m_d2 = 384LL * 384LL;  // 12 tiles
            uint8_t own_bit = uint8_t(1u << owner);
            for (unit_t* u : ptr(g.st->visible_units)) {
                if (!u || !u->unit_type || !u->sprite) continue;
                int uid = (int)u->unit_type->id;
                if (uid != (int)UnitTypes::Resource_Mineral_Field &&
                    uid != (int)UnitTypes::Resource_Mineral_Field_Type_2 &&
                    uid != (int)UnitTypes::Resource_Mineral_Field_Type_3) continue;
                int mtx = std::clamp(u->sprite->position.x / 32, 0, g.map_w - 1);
                int mty = std::clamp(u->sprite->position.y / 32, 0, g.map_h - 1);
                if ((~g.st->tiles[mty * g.map_w + mtx].explored & own_bit) == 0) continue;
                int64_t dx = u->sprite->position.x - cpx.x;
                int64_t dy = u->sprite->position.y - cpx.y;
                int64_t d2 = dx * dx + dy * dy;
                if (d2 < best_m_d2) {
                    best_m_d2 = d2;
                    min_ref = u->sprite->position;
                    has_min_ref = true;
                }
            }
        }

        // First search inside the chosen 4x4 cell, then expand by 2, 4, or 6 tiles if needed (helps 4x3 Protoss buildings)
        for (int pad : {0, 2, 4, 6}) {
            int xlo = std::max(0, tx0 - pad);
            int ylo = std::max(0, ty0 - pad);
            int xhi = std::min(g.map_w - pw, tx1 + pad);
            int yhi = std::min(g.map_h - ph, ty1 + pad);
            bool found = false;
            int64_t best_d2 = 1LL << 60;
            for (int ty = ylo; ty < yhi; ++ty) {
                for (int tx = xlo; tx < xhi; ++tx) {
                    xy place_px(tx * 32 + ut->placement_size.x / 2, ty * 32 + ut->placement_size.y / 2);
                    if (af.can_place_building(worker, owner, ut, place_px, false, false)) {
                        if (!has_min_ref) {
                            out_tile = xy_t<size_t>((size_t)tx, (size_t)ty);
                            return true;
                        }
                        int64_t dx = place_px.x - min_ref.x;
                        int64_t dy = place_px.y - min_ref.y;
                        int64_t d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            out_tile = xy_t<size_t>((size_t)tx, (size_t)ty);
                            found = true;
                        }
                    }
                }
            }
            if (found) return true;
        }
        return false;
    }

    static bool is_worker_busy_building(const unit_t* u) {
        if (!u || !u->order_type) return false;
        auto oid = u->order_type->id;
        return oid == Orders::PlaceBuilding || oid == Orders::ConstructingBuilding ||
               oid == Orders::DroneBuild || oid == Orders::DroneStartBuild || oid == Orders::DroneLand ||
               oid == Orders::PlaceProtossBuilding || oid == Orders::CreateProtossBuilding;
    }

    static bool is_worker_free_for_build(const unit_t* u) {
        if (!u || !u->unit_type || !u->order_type) return false;
        if (!(u->unit_type->flags & unit_type_t::flag_worker)) return false;
        if (!(u->status_flags & unit_t::status_flag_completed)) return false;
        if (is_worker_busy_building(u)) return false;
        return true;
    }

    static bool is_unit_idle(const unit_t* u) {
        if (!u || !u->order_type) return false;
        auto oid = u->order_type->id;
        return oid == Orders::PlayerGuard || oid == Orders::Nothing || oid == Orders::Stop || oid == Orders::ComputerAI;
    }

    static int build_vocab_index(int unit_id) {
        for (int bi = 0; bi < N_BUILD; ++bi) {
            if (BUILD_VOCAB[bi] == unit_id) return bi;
        }
        return -1;
    }

    static bool is_worker_inflight_build(const unit_t* u) {
        if (!u || !u->order_type) return false;
        auto oid = u->order_type->id;
        return oid == Orders::PlaceBuilding ||
               oid == Orders::DroneBuild || oid == Orders::DroneStartBuild || oid == Orders::DroneLand ||
               oid == Orders::PlaceProtossBuilding || oid == Orders::CreateProtossBuilding;
    }

    static int worker_inflight_build_idx(const unit_t* u) {
        if (!is_worker_inflight_build(u)) return -1;
        if (u->build_queue.empty() || !u->build_queue.front()) return -1;
        return build_vocab_index((int)u->build_queue.front()->id);
    }

    static int classify_order_cat(const unit_t* u) {
        if (!u || !u->order_type) return 0;
        auto oid = u->order_type->id;
        if (oid == Orders::PlayerGuard || oid == Orders::Nothing || oid == Orders::Stop || oid == Orders::ComputerAI) return 0;
        if (oid == Orders::MoveToMinerals || oid == Orders::WaitForMinerals || oid == Orders::MiningMinerals || oid == Orders::ReturnMinerals) return 1;
        if (oid == Orders::MoveToGas || oid == Orders::WaitForGas || oid == Orders::HarvestGas || oid == Orders::ReturnGas) return 2;
        if (is_worker_inflight_build(u)) return 3;
        if (oid == Orders::ConstructingBuilding || oid == Orders::BuildingLand) return 4;
        if (oid == Orders::Move || oid == Orders::Follow || oid == Orders::Patrol) return 5;
        if (oid == Orders::AttackMove || oid == Orders::AttackTile) return 6;
        if (oid == Orders::AttackUnit || oid == Orders::HoldPosition) return 7;
        if (oid == Orders::Train || oid == Orders::TrainFighter || oid == Orders::ZergUnitMorph || oid == Orders::ZergBuildingMorph || oid == Orders::PlaceAddon) return 8;
        if (oid == Orders::ResearchTech || oid == Orders::Upgrade) return 9;
        if (oid == Orders::Sieging || oid == Orders::Unsieging || oid == Orders::Burrowing || oid == Orders::Unburrowing ||
            oid == Orders::CastPsionicStorm || oid == Orders::PlaceMine || oid == Orders::Cloak || oid == Orders::Decloak || oid == Orders::ArchonWarp) return 10;
        return 11;
    }

    static void rec_bytes(GameInstance& g, int owner, const uint8_t* data, size_t n) {
        if (g.replay) {
            replay_saver_functions(*g.replay).add_action(g.st->current_frame, owner, data, n);
        }
    }

    static void rec_select_one(GameInstance& g, const NovaActionFunctions& af, int owner, unit_t* u) {
        if (!g.replay || !u) return;
        uint8_t buf[4];
        uint16_t uid = af.get_unit_id(u).raw_value;
        buf[0] = 9;
        buf[1] = 1;
        buf[2] = uint8_t(uid & 0xff);
        buf[3] = uint8_t((uid >> 8) & 0xff);
        rec_bytes(g, owner, buf, 4);
    }

    static void rec_select_group(GameInstance& g, const NovaActionFunctions& af, int owner, const static_vector<unit_t*, 12>& grp) {
        if (!g.replay || grp.empty()) return;
        uint8_t buf[2 + 24];
        buf[0] = 9;
        buf[1] = uint8_t(grp.size());
        for (size_t i = 0; i < grp.size(); ++i) {
            uint16_t uid = af.get_unit_id(grp[i]).raw_value;
            buf[2 + 2 * i] = uint8_t(uid & 0xff);
            buf[2 + 2 * i + 1] = uint8_t((uid >> 8) & 0xff);
        }
        rec_bytes(g, owner, buf, 2 + 2 * grp.size());
    }

    static void put_u16(uint8_t* p, uint16_t v) {
        p[0] = uint8_t(v & 0xff);
        p[1] = uint8_t((v >> 8) & 0xff);
    }

    static void collect_unit_groups(
        NovaActionFunctions& af,
        GameInstance& g,
        int owner,
        unit_t* anchor,
        int group_mode,
        bool is_gather,
        std::vector<static_vector<unit_t*, 12>>& out_chunks,
        bool is_attack = false,
        bool force_same_type = false
    ) {
        out_chunks.clear();
        if (!anchor || !anchor->sprite || !anchor->unit_type) return;
        if (group_mode <= 0 || !af.unit_can_be_multi_selected(anchor) || (is_gather && group_mode == 1)) {
            static_vector<unit_t*, 12> single;
            single.push_back(anchor);
            out_chunks.push_back(single);
            return;
        }
        std::vector<std::pair<int64_t, unit_t*>> cand;
        cand.reserve(48);
        xy apos = anchor->sprite->position;
        int aid = (int)anchor->unit_type->id;
        bool anchor_is_wk = is_worker_id(aid);

        int max_total = 12;
        int64_t r2 = 384LL * 384LL;  // 12 tiles
        if (is_gather) {
            max_total = 12;
            r2 = (group_mode == 2) ? (1LL << 60) : (384LL * 384LL);  // mode 2: all idle workers; mode 3: nearby free workers
        } else if (group_mode == 1) {
            max_total = 12;
            r2 = 384LL * 384LL;  // 12-tile same-type squad (exact v1-v4 compat)
        } else if (group_mode == 2) {
            max_total = 12;
            r2 = anchor_is_wk ? (384LL * 384LL) : (448LL * 448LL);  // 14-tile mixed combat army!
        } else {
            max_total = 36;
            r2 = 1024LL * 1024LL;  // 32-tile front wave (up to 3 legal 12-unit BW packets!)
        }

        for (unit_t* u : ptr(g.st->visible_units)) {
            if (!u || u == anchor || u->owner != owner || !u->sprite || !u->unit_type) continue;
            if (!af.unit_can_be_multi_selected(u)) continue;
            if (!(u->status_flags & unit_t::status_flag_completed)) continue;
            int uid = (int)u->unit_type->id;
            bool u_is_wk = is_worker_id(uid);
            if (u_is_wk && is_worker_busy_building(u)) continue;

            if (is_gather) {
                if (!u_is_wk) continue;
                if (group_mode == 2 && !is_unit_idle(u)) continue;
            } else if (group_mode == 1 || force_same_type) {
                if (u->unit_type != anchor->unit_type) continue;
            } else {
                // Mixed group: keep workers with workers and combat units with combat units (exclude Overlord/Larva/Egg)
                if (anchor_is_wk) {
                    if (!u_is_wk) continue;
                } else {
                    if (u_is_wk || uid == 42 || uid == 35 || uid == 36) continue;
                    if (u->unit_type->flags & unit_type_t::flag_building) continue;
                    if (is_attack && is_noncombat_support_id(uid)) continue;
                }
            }
            int64_t dx = u->sprite->position.x - apos.x;
            int64_t dy = u->sprite->position.y - apos.y;
            int64_t d2 = dx * dx + dy * dy;
            if (d2 <= r2) {
                cand.emplace_back(d2, u);
            }
        }
        bool drop_busy_anchor = (is_gather && group_mode == 2 && !is_unit_idle(anchor) && !cand.empty());
        int cand_cap = drop_busy_anchor ? max_total : (max_total - 1);
        if ((int)cand.size() > cand_cap) {
            std::partial_sort(cand.begin(), cand.begin() + cand_cap, cand.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
            cand.resize(cand_cap);
        }
        static_vector<unit_t*, 12> cur;
        if (!drop_busy_anchor) cur.push_back(anchor);
        for (const auto& kv : cand) {
            if (cur.size() >= 12) {
                out_chunks.push_back(cur);
                cur.clear();
            }
            cur.push_back(kv.second);
        }
        if (!cur.empty()) out_chunks.push_back(cur);
    }

    static void select_unit_or_squad(
        NovaActionFunctions& af,
        GameInstance& g,
        int owner,
        unit_t* anchor,
        bool squad_mode
    ) {
        std::vector<static_vector<unit_t*, 12>> chunks;
        collect_unit_groups(af, g, owner, anchor, squad_mode ? 1 : 0, false, chunks);
        if (chunks.empty()) return;
        if (chunks[0].size() == 1) {
            rec_select_one(g, af, owner, chunks[0][0]);
            af.action_select(owner, chunks[0][0]);
        } else {
            rec_select_group(g, af, owner, chunks[0]);
            af.action_select(owner, chunks[0]);
        }
    }

    bool apply_action(GameInstance& g, NovaActionFunctions& af, int seat, const int32_t* act_row) {
        int owner = g.slots[seat];
        int act = act_row[0];
        int arg = act_row[1];
        int u_idx = act_row[2];
        int t_idx = act_row[3];
        int cell = std::clamp((int)act_row[4], 0, GRID_CELLS - 1);
        int group_mode = std::clamp((int)act_row[5], 0, 3);

        // Shift recent action history ring (most recent at index 0)
        for (int k = HIST_LEN - 1; k > 0; --k) {
            g.hist_act[seat][k] = g.hist_act[seat][k - 1];
            g.hist_arg[seat][k] = g.hist_arg[seat][k - 1];
        }
        g.hist_act[seat][0] = std::clamp(act, 0, NUM_ACTS);
        bool uses_arg = (act == ACT_TRAIN || act == ACT_BUILD || act == ACT_MORPH_ADDON || act == ACT_RESEARCH_UPG || act == ACT_ABILITY);
        g.hist_arg[seat][0] = uses_arg ? std::clamp(arg, 0, ARG_DIM - 1) : ARG_DIM;

        auto get_ent = [&](int idx) -> unit_t* {
            if (idx < 0 || idx >= g.ent_count[seat]) return nullptr;
            unit_t* u = g.ent_ptrs[seat][idx];
            if (!u || af.unit_dead(u) || !u->sprite) return nullptr;
            return u;
        };

        switch (act) {
            case ACT_NOOP:
                return true;

            case ACT_GATHER: {
                unit_t* w = get_ent(u_idx);
                unit_t* res = get_ent(t_idx);
                if (!w || w->owner != owner || !(w->unit_type->flags & unit_type_t::flag_worker)) return false;
                if (!res || !res->unit_type) return false;
                std::vector<static_vector<unit_t*, 12>> chunks;
                collect_unit_groups(af, g, owner, w, group_mode, true, chunks);
                auto issue_gather_grp = [&](const static_vector<unit_t*, 12>& grp, unit_t* tgt_res) -> bool {
                    if (grp.empty() || !tgt_res || !tgt_res->sprite) return false;
                    if (grp.size() == 1) {
                        rec_select_one(g, af, owner, grp[0]);
                        af.action_select(owner, grp[0]);
                    } else {
                        rec_select_group(g, af, owner, grp);
                        af.action_select(owner, grp);
                    }
                    if (g.replay) {
                        uint8_t b[10];
                        b[0] = 20;
                        put_u16(b + 1, uint16_t(int16_t(tgt_res->sprite->position.x)));
                        put_u16(b + 3, uint16_t(int16_t(tgt_res->sprite->position.y)));
                        put_u16(b + 5, af.get_unit_id(tgt_res).raw_value);
                        put_u16(b + 7, uint16_t(UnitTypes::None));
                        b[9] = 0;
                        rec_bytes(g, owner, b, 10);
                    }
                    return af.action_default_order(owner, tgt_res->sprite->position, tgt_res, nullptr, false);
                };
                if (is_gas_bldg_id((int)res->unit_type->id)) {
                    int cur_gas_on_res = 0;
                    xy rpos = res->sprite->position;
                    for (unit_t* u : ptr(g.st->visible_units)) {
                        if (!u || u->owner != owner || !u->unit_type || !u->sprite || !u->order_type) continue;
                        if (!is_worker_id((int)u->unit_type->id)) continue;
                        if (!(u->status_flags & unit_t::status_flag_completed)) continue;
                        auto oid = u->order_type->id;
                        if (oid != Orders::MoveToGas && oid != Orders::WaitForGas &&
                            oid != Orders::HarvestGas && oid != Orders::ReturnGas) continue;
                        int64_t dx = u->sprite->position.x - rpos.x;
                        int64_t dy = u->sprite->position.y - rpos.y;
                        if (u->order_target.unit == res || (dx * dx + dy * dy <= 256LL * 256LL)) {
                            ++cur_gas_on_res;
                        }
                    }
                    int gas_slots = std::max(0, 3 - cur_gas_on_res);
                    static_vector<unit_t*, 12> gas_grp;
                    static_vector<unit_t*, 12> ovf_grp;
                    for (const auto& grp : chunks) {
                        for (unit_t* gu : grp) {
                            if ((int)gas_grp.size() < gas_slots) {
                                gas_grp.push_back(gu);
                            } else if (ovf_grp.size() < 12) {
                                ovf_grp.push_back(gu);
                            }
                        }
                    }
                    unit_t* near_min = nullptr;
                    if (!ovf_grp.empty()) {
                        uint8_t own_bit = uint8_t(1u << owner);
                        int64_t best_d2 = 1LL << 60;
                        for (unit_t* u : ptr(g.st->visible_units)) {
                            if (!u || !u->unit_type || !u->sprite) continue;
                            int uid = (int)u->unit_type->id;
                            if (uid != (int)UnitTypes::Resource_Mineral_Field &&
                                uid != (int)UnitTypes::Resource_Mineral_Field_Type_2 &&
                                uid != (int)UnitTypes::Resource_Mineral_Field_Type_3) continue;
                            if (!(u->sprite->visibility_flags & own_bit)) continue;
                            int64_t dx = u->sprite->position.x - rpos.x;
                            int64_t dy = u->sprite->position.y - rpos.y;
                            int64_t d2 = dx * dx + dy * dy;
                            if (d2 < best_d2) { best_d2 = d2; near_min = u; }
                        }
                    }
                    bool any_ok = false;
                    if (!gas_grp.empty()) any_ok |= issue_gather_grp(gas_grp, res);
                    if (!ovf_grp.empty() && near_min) any_ok |= issue_gather_grp(ovf_grp, near_min);
                    else if (gas_grp.empty() && !ovf_grp.empty()) {
                        static_vector<unit_t*, 12> one;
                        one.push_back(ovf_grp[0]);
                        any_ok |= issue_gather_grp(one, res);
                    }
                    return any_ok;
                }
                bool any_ok = false;
                for (const auto& grp : chunks) {
                    any_ok |= issue_gather_grp(grp, res);
                }
                return any_ok;
            }

            case ACT_TRAIN: {
                if (arg < 0 || arg >= N_TRAIN) return false;
                unit_t* prod = g.train_producer[seat][arg];
                if (!prod || af.unit_dead(prod) || prod->owner != owner) return false;
                const unit_type_t* ut = af.get_unit_type((UnitTypes)TRAIN_VOCAB[arg]);
                rec_select_one(g, af, owner, prod);
                af.action_select(owner, prod);
                if (prod->unit_type->id == UnitTypes::Zerg_Larva ||
                    prod->unit_type->id == UnitTypes::Zerg_Hydralisk ||
                    prod->unit_type->id == UnitTypes::Zerg_Mutalisk) {
                    if (g.replay) {
                        uint8_t b[3] = {35, 0, 0};
                        put_u16(b + 1, uint16_t(ut->id));
                        rec_bytes(g, owner, b, 3);
                    }
                    return af.action_morph(owner, ut);
                }
                if (g.replay) {
                    uint8_t b[3] = {31, 0, 0};
                    put_u16(b + 1, uint16_t(ut->id));
                    rec_bytes(g, owner, b, 3);
                }
                return af.action_train(owner, ut);
            }

            case ACT_BUILD: {
                if (arg < 0 || arg >= N_BUILD) return false;
                const unit_type_t* ut = af.get_unit_type((UnitTypes)BUILD_VOCAB[arg]);
                if (g.st->current_minerals[owner] < ut->mineral_cost || g.st->current_gas[owner] < ut->gas_cost) {
                    return false;
                }
                xy cpx = cell_to_center_px(g, cell);
                // Pick nearest free worker to target cell
                unit_t* best_w = nullptr;
                int64_t best_d2 = 1LL << 60;
                for (unit_t* u : ptr(g.st->visible_units)) {
                    if (!u || u->owner != owner || !u->sprite) continue;
                    if (!is_worker_free_for_build(u)) continue;
                    int64_t dx = u->sprite->position.x - cpx.x;
                    int64_t dy = u->sprite->position.y - cpx.y;
                    int64_t d2 = dx * dx + dy * dy;
                    // Prefer idle workers slightly
                    if (is_unit_idle(u)) d2 = d2 / 4;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_w = u;
                    }
                }
                if (!best_w) return false;
                const order_type_t* bo = build_order_for_race(af, g.races[seat]);
                if (!af.unit_build_order_valid(best_w, bo, ut, owner)) return false;
                xy_t<size_t> tile_pos;
                if (!find_legal_build_tile_in_cell(g, af, owner, best_w, ut, cell, tile_pos)) return false;
                rec_select_one(g, af, owner, best_w);
                af.action_select(owner, best_w);
                if (g.replay) {
                    uint8_t b[8];
                    b[0] = 12;
                    b[1] = uint8_t(bo->id);
                    put_u16(b + 2, uint16_t(tile_pos.x));
                    put_u16(b + 4, uint16_t(tile_pos.y));
                    put_u16(b + 6, uint16_t(ut->id));
                    rec_bytes(g, owner, b, 8);
                }
                return af.action_build(owner, bo, ut, tile_pos);
            }

            case ACT_MORPH_ADDON: {
                if (arg < 0 || arg >= N_ADDON_MORPH) return false;
                unit_t* bldg = g.morph_producer[seat][arg];
                if (!bldg || af.unit_dead(bldg) || bldg->owner != owner) return false;
                const unit_type_t* ut = af.get_unit_type((UnitTypes)ADDON_MORPH_VOCAB[arg]);
                rec_select_one(g, af, owner, bldg);
                af.action_select(owner, bldg);
                if (ut->flags & unit_type_t::flag_addon) {
                    const order_type_t* ao = af.get_order_type(Orders::PlaceAddon);
                    xy ap = bldg->sprite->position - xy(bldg->unit_type->placement_size.x / 2, bldg->unit_type->placement_size.y / 2)
                            + ut->addon_position;
                    xy_t<size_t> tp(
                        (size_t)std::clamp(ap.x / 32, 0, std::max(0, g.map_w - 2)),
                        (size_t)std::clamp(ap.y / 32, 0, std::max(0, g.map_h - 2)));
                    if (g.replay) {
                        uint8_t b[8];
                        b[0] = 12;
                        b[1] = uint8_t(ao->id);
                        put_u16(b + 2, uint16_t(tp.x));
                        put_u16(b + 4, uint16_t(tp.y));
                        put_u16(b + 6, uint16_t(ut->id));
                        rec_bytes(g, owner, b, 8);
                    }
                    return af.action_build(owner, ao, ut, tp);
                }
                if (g.replay) {
                    uint8_t b[3] = {53, 0, 0};
                    put_u16(b + 1, uint16_t(ut->id));
                    rec_bytes(g, owner, b, 3);
                }
                return af.action_morph_building(owner, ut);
            }

            case ACT_RESEARCH_UPG: {
                if (arg < 0 || arg >= N_TECH + N_UPG) return false;
                unit_t* bldg = g.res_producer[seat][arg];
                if (!bldg || af.unit_dead(bldg) || bldg->owner != owner) return false;
                rec_select_one(g, af, owner, bldg);
                af.action_select(owner, bldg);
                if (arg < N_TECH) {
                    if (g.replay) {
                        uint8_t b[2] = {48, uint8_t(TECH_VOCAB[arg])};
                        rec_bytes(g, owner, b, 2);
                    }
                    return af.action_research(owner, af.get_tech_type((TechTypes)TECH_VOCAB[arg]));
                }
                if (g.replay) {
                    uint8_t b[2] = {50, uint8_t(UPG_VOCAB[arg - N_TECH])};
                    rec_bytes(g, owner, b, 2);
                }
                return af.action_upgrade(owner, af.get_upgrade_type((UpgradeTypes)UPG_VOCAB[arg - N_TECH]));
            }

            case ACT_MOVE:
            case ACT_ATTACK_MOVE: {
                unit_t* u = get_ent(u_idx);
                if (!u || u->owner != owner) return false;
                auto oid = (act == ACT_MOVE) ? Orders::Move : Orders::AttackMove;
                xy dst = cell_to_center_px(g, cell);
                std::vector<static_vector<unit_t*, 12>> chunks;
                collect_unit_groups(af, g, owner, u, group_mode, false, chunks, act == ACT_ATTACK_MOVE);
                bool any_ok = false;
                for (const auto& grp : chunks) {
                    if (grp.size() == 1) {
                        rec_select_one(g, af, owner, grp[0]);
                        af.action_select(owner, grp[0]);
                    } else {
                        rec_select_group(g, af, owner, grp);
                        af.action_select(owner, grp);
                    }
                    if (g.replay) {
                        uint8_t b[11];
                        b[0] = 21;
                        put_u16(b + 1, uint16_t(int16_t(dst.x)));
                        put_u16(b + 3, uint16_t(int16_t(dst.y)));
                        put_u16(b + 5, 0);
                        put_u16(b + 7, uint16_t(UnitTypes::None));
                        b[9] = uint8_t(oid);
                        b[10] = 0;
                        rec_bytes(g, owner, b, 11);
                    }
                    any_ok |= af.action_order(owner, af.get_order_type(oid), dst, nullptr, nullptr, false);
                }
                return any_ok;
            }

            case ACT_ATTACK_UNIT: {
                unit_t* u = get_ent(u_idx);
                unit_t* tgt = get_ent(t_idx);
                if (!u || u->owner != owner || !tgt || tgt->owner == owner) return false;
                xy tpos(
                    std::clamp(tgt->sprite->position.x, 0, std::max(0, g.map_w * 32 - 1)),
                    std::clamp(tgt->sprite->position.y, 0, std::max(0, g.map_h * 32 - 1)));
                std::vector<static_vector<unit_t*, 12>> chunks;
                collect_unit_groups(af, g, owner, u, group_mode, false, chunks, true);
                bool any_ok = false;
                for (const auto& grp : chunks) {
                    if (grp.size() == 1) {
                        rec_select_one(g, af, owner, grp[0]);
                        af.action_select(owner, grp[0]);
                    } else {
                        rec_select_group(g, af, owner, grp);
                        af.action_select(owner, grp);
                    }
                    if (g.replay) {
                        uint8_t b[11];
                        b[0] = 21;
                        put_u16(b + 1, uint16_t(int16_t(tpos.x)));
                        put_u16(b + 3, uint16_t(int16_t(tpos.y)));
                        put_u16(b + 5, af.get_unit_id(tgt).raw_value);
                        put_u16(b + 7, uint16_t(UnitTypes::None));
                        b[9] = uint8_t(Orders::AttackUnit);
                        b[10] = 0;
                        rec_bytes(g, owner, b, 11);
                    }
                    any_ok |= af.action_order(owner, af.get_order_type(Orders::AttackUnit), tpos, tgt, nullptr, false);
                }
                return any_ok;
            }

            case ACT_ABILITY: {
                if (arg < 0 || arg >= N_ABILITY) return false;
                unit_t* u = get_ent(u_idx);
                auto rec1 = [&](uint8_t op) { uint8_t b[1] = {op}; rec_bytes(g, owner, b, 1); };
                auto rec2 = [&](uint8_t op) { uint8_t b[2] = {op, 0}; rec_bytes(g, owner, b, 2); };
                auto rec_order = [&](Orders oid, xy pos, unit_t* tgt) {
                    if (!g.replay) return;
                    uint8_t b[11];
                    b[0] = 21;
                    put_u16(b + 1, uint16_t(int16_t(pos.x)));
                    put_u16(b + 3, uint16_t(int16_t(pos.y)));
                    put_u16(b + 5, tgt ? af.get_unit_id(tgt).raw_value : 0);
                    put_u16(b + 7, uint16_t(UnitTypes::None));
                    b[9] = uint8_t(oid);
                    b[10] = 0;
                    rec_bytes(g, owner, b, 11);
                };
                auto clamp_pos = [&](unit_t* tgt) -> xy {
                    return xy(
                        std::clamp(tgt->sprite->position.x, 0, std::max(0, g.map_w * 32 - 1)),
                        std::clamp(tgt->sprite->position.y, 0, std::max(0, g.map_h * 32 - 1)));
                };
                auto unit_valid_for_ab = [&](unit_t* x) -> bool {
                    if (!x || af.unit_dead(x) || x->owner != owner || !x->unit_type) return false;
                    int xid = (int)x->unit_type->id;
                    bool xcomp = (x->status_flags & unit_t::status_flag_completed) != 0;
                    switch (arg) {
                        case AB_SIEGE: return xcomp && xid == 5;
                        case AB_UNSIEGE: return xcomp && xid == 30;
                        case AB_STIM: return xcomp && (xid == 0 || xid == 32) && x->hp.integer_part() > 10 && x->stim_timer == 0;
                        case AB_BURROW:
                            return xcomp && !(x->status_flags & unit_t::status_flag_burrowed) &&
                                   (xid == 103 || (is_burrowable_zerg_id(xid) && g.st->tech_researched[owner][TechTypes::Burrowing]));
                        case AB_UNBURROW: return xcomp && (x->status_flags & unit_t::status_flag_burrowed) != 0;
                        case AB_CLOAK: return xcomp && (xid == 8 || xid == 1) && !(x->status_flags & unit_t::status_flag_cloaked) && x->energy.integer_part() >= 25;
                        case AB_DECLOAK: return xcomp && (xid == 8 || xid == 1) && (x->status_flags & unit_t::status_flag_cloaked) != 0;
                        case AB_HOLD:
                            return xcomp && !(x->unit_type->flags & unit_type_t::flag_building) &&
                                   !(x->status_flags & unit_t::status_flag_burrowed) &&
                                   (!x->order_type || x->order_type->id != Orders::HoldPosition) &&
                                   (x->unit_type->flags & unit_type_t::flag_can_move) && !is_worker_id(xid) &&
                                   xid != 42 && xid != 35 && xid != 36 && xid != 59 && xid != 97;
                        case AB_STOP:
                            return xcomp && !(x->unit_type->flags & unit_type_t::flag_building) &&
                                   !(x->status_flags & unit_t::status_flag_burrowed) &&
                                   (x->unit_type->flags & unit_type_t::flag_can_move) && !is_worker_id(xid) &&
                                   !is_unit_idle(x) && xid != 42 && xid != 35 && xid != 36 && xid != 59 && xid != 97;
                        case AB_MORPH_ARCHON: return xcomp && xid == 67 && (!x->order_type || x->order_type->id != Orders::ArchonWarp);
                        case AB_MORPH_DARK_ARCHON: return xcomp && xid == 61 && (!x->order_type || x->order_type->id != Orders::DarkArchonMeld);
                        case AB_TRAIN_FIGHTER:
                            return xcomp && (xid == 72 || xid == 83) && x->build_queue.size() < 5 &&
                                   af.unit_can_build(x, af.get_unit_type(xid == 72 ? UnitTypes::Protoss_Interceptor : UnitTypes::Protoss_Scarab));
                        case AB_ARM_NUKE:
                            return xcomp && xid == 108 && !x->building.silo.nuke && !x->building.silo.ready && x->build_queue.empty();
                        case AB_UNLOAD_ALL:
                            return xcomp && af.unit_provides_space(x) && !af.loaded_units(x).empty();
                        case AB_UNLOAD_AT_POS:
                            return xcomp && (xid == 69 || xid == 11 || xid == 42) && af.unit_provides_space(x) && !af.loaded_units(x).empty();
                        case AB_LIFTOFF:
                            return xcomp && (x->unit_type->flags & unit_type_t::flag_flying_building) && !af.u_flying(x) &&
                                   !af.unit_is_constructing(x) && !af.unit_is_researching(x) && !af.unit_is_upgrading(x) &&
                                   af.unit_can_receive_order(x, af.get_order_type(Orders::BuildingLiftoff), owner);
                        case AB_LAND:
                            return xcomp && (x->unit_type->flags & unit_type_t::flag_building) && af.u_flying(x) &&
                                   (!x->order_type || x->order_type->id != Orders::BuildingLand);
                        case AB_CANCEL_BLDG:
                            return !xcomp && (x->unit_type->flags & unit_type_t::flag_building);
                        case AB_CANCEL_QUEUE:
                            return xcomp && (x->unit_type->flags & unit_type_t::flag_building) && !x->build_queue.empty() &&
                                   xid != 131 && xid != 132 && xid != 141 && xid != 143;
                        case AB_CANCEL_RES_UPG:
                            return xcomp && (x->unit_type->flags & unit_type_t::flag_building) &&
                                   (af.unit_is_researching(x) || af.unit_is_upgrading(x));
                        case AB_PSIONIC_STORM: return xcomp && xid == 67 && x->energy.integer_part() >= 75;
                        case AB_SCANNER_SWEEP: return xcomp && xid == 107 && x->energy.integer_part() >= 50;
                        case AB_SPIDER_MINE: return xcomp && xid == 2 && af.unit_spider_mine_count(x) > 0;
                        case AB_DARK_SWARM: return xcomp && xid == 46 && x->energy.integer_part() >= 100;
                        case AB_PLAGUE: return xcomp && xid == 46 && x->energy.integer_part() >= 150;
                        case AB_EMP: return xcomp && xid == 9 && x->energy.integer_part() >= 100;
                        case AB_RECALL: return xcomp && xid == 71 && x->energy.integer_part() >= 150;
                        case AB_STASIS: return xcomp && xid == 71 && x->energy.integer_part() >= 100;
                        case AB_DISRUPTION_WEB: return xcomp && xid == 60 && x->energy.integer_part() >= 125;
                        case AB_ENSNARE: return xcomp && xid == 45 && x->energy.integer_part() >= 75;
                        case AB_MAELSTROM: return xcomp && xid == 63 && x->energy.integer_part() >= 100;
                        case AB_NUKE_STRIKE: return xcomp && xid == 1;
                        case AB_NYDUS_EXIT: return xcomp && xid == 134 && !x->building.nydus.exit;
                        case AB_RALLY_POS: return xcomp && (x->unit_type->flags & unit_type_t::flag_building) && af.unit_is_factory(x);
                        case AB_LOAD: return xcomp && af.unit_provides_space(x);
                        case AB_REPAIR: return xcomp && xid == 7 && !is_worker_busy_building(x);
                        case AB_RECHARGE_SHIELDS: return xcomp && xid == 172 && x->energy.integer_part() >= 10;
                        case AB_CONSUME: return xcomp && xid == 46;
                        case AB_DEFENSIVE_MATRIX: return xcomp && xid == 9 && x->energy.integer_part() >= 100;
                        case AB_RESTORATION: return xcomp && xid == 34 && x->energy.integer_part() >= 50;
                        case AB_ENTER_NYDUS: return xcomp && !(x->unit_type->flags & unit_type_t::flag_building) && !af.u_flying(x) && xid != 35 && xid != 36;
                        case AB_IRRADIATE: return xcomp && xid == 9 && x->energy.integer_part() >= 75;
                        case AB_LOCKDOWN: return xcomp && xid == 1 && x->energy.integer_part() >= 100;
                        case AB_YAMATO: return xcomp && xid == 12 && x->energy.integer_part() >= 150;
                        case AB_BROODLING: return xcomp && xid == 45 && x->energy.integer_part() >= 150;
                        case AB_PARASITE: return xcomp && xid == 45 && x->energy.integer_part() >= 75;
                        case AB_INFEST_CC: return xcomp && xid == 45;
                        case AB_HALLUCINATION: return xcomp && xid == 67 && x->energy.integer_part() >= 100;
                        case AB_FEEDBACK: return xcomp && xid == 63 && x->energy.integer_part() >= 50;
                        case AB_MIND_CONTROL: return xcomp && xid == 63 && x->energy.integer_part() >= 150;
                        case AB_OPTICAL_FLARE: return xcomp && xid == 34 && x->energy.integer_part() >= 75;
                        case AB_PATROL:
                            return xcomp && !(x->unit_type->flags & unit_type_t::flag_building) &&
                                   !(x->status_flags & unit_t::status_flag_burrowed) &&
                                   (x->unit_type->flags & unit_type_t::flag_can_move) && !is_worker_id(xid) &&
                                   xid != 35 && xid != 36 && xid != 59 && xid != 97;
                        case AB_FOLLOW:
                            return xcomp && !(x->unit_type->flags & unit_type_t::flag_building) &&
                                   !(x->status_flags & unit_t::status_flag_burrowed) &&
                                   (x->unit_type->flags & unit_type_t::flag_can_move) &&
                                   !(is_worker_id(xid) && is_worker_busy_building(x)) &&
                                   xid != 35 && xid != 36 && xid != 59 && xid != 97;
                        case AB_RALLY_UNIT:
                            return xcomp && (x->unit_type->flags & unit_type_t::flag_building) && af.unit_is_factory(x) && !af.u_flying(x);
                        case AB_CANCEL_MORPH:
                            return (xid == 36 || xid == 59 || xid == 97) ||
                                   (xcomp && (xid == 131 || xid == 132 || xid == 141 || xid == 143) && !x->build_queue.empty());
                        default: return false;
                    }
                };
                if (!unit_valid_for_ab(u)) {
                    u = g.ability_unit[seat][arg];
                    if (!u || af.unit_dead(u) || u->owner != owner) return false;
                }

                // 1) Ground-targeted abilities (11..15, 23..33, and 51 AB_PATROL)
                if (is_ground_ability(arg)) {
                    if (arg == AB_LAND || arg == AB_NYDUS_EXIT) {
                        const unit_type_t* place_ut = (arg == AB_NYDUS_EXIT) ? af.get_unit_type(UnitTypes::Zerg_Nydus_Canal) : u->unit_type;
                        Orders bo_id = (arg == AB_NYDUS_EXIT) ? Orders::BuildNydusExit : Orders::BuildingLand;
                        const order_type_t* bo = af.get_order_type(bo_id);
                        if (!af.unit_build_order_valid(u, bo, place_ut, owner)) return false;
                        xy_t<size_t> tp;
                        if (!find_legal_build_tile_in_cell(g, af, owner, u, place_ut, cell, tp)) return false;
                        rec_select_one(g, af, owner, u);
                        af.action_select(owner, u);
                        if (g.replay) {
                            uint8_t b[8];
                            b[0] = 12;
                            b[1] = uint8_t(bo_id);
                            put_u16(b + 2, uint16_t(tp.x));
                            put_u16(b + 4, uint16_t(tp.y));
                            put_u16(b + 6, uint16_t(place_ut->id));
                            rec_bytes(g, owner, b, 8);
                        }
                        bool ok_l = af.action_build(owner, bo, place_ut, tp);
                        if (ok_l && arg == AB_LAND) {
                            g.ability_land_cd_until[seat] = g.st->current_frame + ABILITY_LAND_CD;
                        }
                        return ok_l;
                    }
                    xy dst = cell_to_center_px(g, cell);
                    if (arg == AB_PATROL) {
                        std::vector<static_vector<unit_t*, 12>> chunks;
                        collect_unit_groups(af, g, owner, u, group_mode, false, chunks, false);
                        bool any_ok = false;
                        for (const auto& grp : chunks) {
                            if (grp.size() == 1) { rec_select_one(g, af, owner, grp[0]); af.action_select(owner, grp[0]); }
                            else { rec_select_group(g, af, owner, grp); af.action_select(owner, grp); }
                            rec_order(Orders::Patrol, dst, nullptr);
                            any_ok |= af.action_order(owner, af.get_order_type(Orders::Patrol), dst, nullptr, nullptr, false);
                        }
                        return any_ok;
                    }
                    rec_select_one(g, af, owner, u);
                    af.action_select(owner, u);
                    Orders oid = Orders::Nothing;
                    switch (arg) {
                        case AB_PSIONIC_STORM: oid = Orders::CastPsionicStorm; break;
                        case AB_SCANNER_SWEEP: oid = Orders::CastScannerSweep; break;
                        case AB_SPIDER_MINE: oid = Orders::PlaceMine; break;
                        case AB_DARK_SWARM: oid = Orders::CastDarkSwarm; break;
                        case AB_PLAGUE: oid = Orders::CastPlague; break;
                        case AB_UNLOAD_AT_POS: oid = Orders::MoveUnload; break;
                        case AB_EMP: oid = Orders::CastEMPShockwave; break;
                        case AB_RECALL: oid = Orders::CastRecall; break;
                        case AB_STASIS: oid = Orders::CastStasisField; break;
                        case AB_DISRUPTION_WEB: oid = Orders::CastDisruptionWeb; break;
                        case AB_ENSNARE: oid = Orders::CastEnsnare; break;
                        case AB_MAELSTROM: oid = Orders::CastMaelstrom; break;
                        case AB_NUKE_STRIKE: oid = Orders::CastNuclearStrike; break;
                        case AB_RALLY_POS: oid = Orders::RallyPointTile; break;
                        default: return false;
                    }
                    rec_order(oid, dst, nullptr);
                    bool ok_g = af.action_order(owner, af.get_order_type(oid), dst, nullptr, nullptr, false);
                    if (ok_g && arg == AB_RALLY_POS) {
                        g.ability_rally_cd_until[seat] = g.st->current_frame + ABILITY_RALLY_CD;
                    }
                    return ok_g;
                }

                // 2) Unit-targeted abilities (own-unit 34..40, 47, 52, 53; enemy-unit 41..46, 48..50)
                if (is_own_tgt_ability(arg) || is_enemy_tgt_ability(arg)) {
                    unit_t* tgt = get_ent(t_idx);
                    auto tgt_valid_for_ab = [&](unit_t* x) -> bool {
                        if (!x || af.unit_dead(x) || !x->unit_type || !x->sprite) return false;
                        int xid = (int)x->unit_type->id;
                        bool xcomp = (x->status_flags & unit_t::status_flag_completed) != 0;
                        bool xbl = (x->unit_type->flags & unit_type_t::flag_building) != 0;
                        if (is_own_tgt_ability(arg)) {
                            if (arg == AB_RALLY_UNIT) {
                                bool is_res = (x->unit_type->flags & unit_type_t::flag_resource) != 0 || (x->owner == owner && xcomp && is_gas_bldg_id(xid));
                                return is_res || (x->owner == owner && xcomp && !xbl);
                            }
                            if (x->owner != owner) return false;
                            switch (arg) {
                                case AB_LOAD: return x != u && af.unit_can_load_target(u, x);
                                case AB_REPAIR: return xcomp && af.ut_mechanical(x) && x->hp < x->unit_type->hitpoints && x != u;
                                case AB_RECHARGE_SHIELDS: return xcomp && !xbl && x->unit_type->has_shield && x->shield_points.integer_part() < x->unit_type->shield_points;
                                case AB_CONSUME: return xcomp && !xbl && x != u && xid != 35 && xid != 36;
                                case AB_DEFENSIVE_MATRIX: return xcomp && !xbl;
                                case AB_RESTORATION: return xcomp && !xbl && unit_has_removable_debuff(x);
                                case AB_ENTER_NYDUS: return xcomp && xid == 134 && x->building.nydus.exit && af.u_completed(x->building.nydus.exit);
                                case AB_HALLUCINATION: return xcomp && !xbl && xid != 73 && xid != 85;
                                case AB_FOLLOW: return x != u && xcomp && !xbl;
                                default: return false;
                            }
                        } else {
                            if (x->owner == owner) return false;
                            switch (arg) {
                                case AB_IRRADIATE: return !xbl && af.ut_organic(x);
                                case AB_LOCKDOWN: return !xbl && af.ut_mechanical(x);
                                case AB_YAMATO: return true;
                                case AB_BROODLING: return !xbl && !af.u_flying(x) && !af.ut_robotic(x) && xid != 35 && xid != 36;
                                case AB_PARASITE: return !xbl;
                                case AB_INFEST_CC: return af.unit_can_be_infested(x);
                                case AB_FEEDBACK: return !xbl && x->energy.integer_part() > 0;
                                case AB_MIND_CONTROL: return !xbl && xid != 73 && xid != 85 && xid != 35 && xid != 36;
                                case AB_OPTICAL_FLARE: return !xbl;
                                default: return false;
                            }
                        }
                    };
                    if (!tgt_valid_for_ab(tgt)) {
                        tgt = g.ability_target[seat][arg];
                        if (!tgt_valid_for_ab(tgt)) return false;
                    }
                    xy tpos = clamp_pos(tgt);
                    if (arg == AB_FOLLOW) {
                        std::vector<static_vector<unit_t*, 12>> chunks;
                        collect_unit_groups(af, g, owner, u, group_mode, false, chunks, false);
                        bool any_ok = false;
                        for (const auto& grp : chunks) {
                            if (grp.size() == 1) { rec_select_one(g, af, owner, grp[0]); af.action_select(owner, grp[0]); }
                            else { rec_select_group(g, af, owner, grp); af.action_select(owner, grp); }
                            rec_order(Orders::Follow, tpos, tgt);
                            any_ok |= af.action_order(owner, af.get_order_type(Orders::Follow), tpos, tgt, nullptr, false);
                        }
                        return any_ok;
                    }
                    Orders oid = Orders::Nothing;
                    switch (arg) {
                        case AB_LOAD: oid = ((int)u->unit_type->id == 125) ? Orders::PickupBunker : Orders::PickupTransport; break;
                        case AB_REPAIR: oid = Orders::Repair; break;
                        case AB_RECHARGE_SHIELDS: oid = Orders::RechargeShieldsBattery; break;
                        case AB_CONSUME: oid = Orders::CastConsume; break;
                        case AB_DEFENSIVE_MATRIX: oid = Orders::CastDefensiveMatrix; break;
                        case AB_RESTORATION: oid = Orders::CastRestoration; break;
                        case AB_ENTER_NYDUS: oid = Orders::EnterNydusCanal; break;
                        case AB_HALLUCINATION: oid = Orders::CastHallucination; break;
                        case AB_RALLY_UNIT: oid = Orders::RallyPointUnit; break;
                        case AB_IRRADIATE: oid = Orders::CastIrradiate; break;
                        case AB_LOCKDOWN: oid = Orders::CastLockdown; break;
                        case AB_YAMATO: oid = Orders::FireYamatoGun; break;
                        case AB_BROODLING: oid = Orders::CastSpawnBroodlings; break;
                        case AB_PARASITE: oid = Orders::CastParasite; break;
                        case AB_INFEST_CC: oid = Orders::CastInfestation; break;
                        case AB_FEEDBACK: oid = Orders::CastFeedback; break;
                        case AB_MIND_CONTROL: oid = Orders::CastMindControl; break;
                        case AB_OPTICAL_FLARE: oid = Orders::CastOpticalFlare; break;
                        default: return false;
                    }
                    rec_select_one(g, af, owner, u);
                    af.action_select(owner, u);
                    rec_order(oid, tpos, tgt);
                    bool ok_ut = af.action_order(owner, af.get_order_type(oid), tpos, tgt, nullptr, false);
                    if (ok_ut && arg == AB_LOAD && (int)u->unit_type->id == 125) {
                        g.ability_transport_cd_until[seat] = g.st->current_frame + ABILITY_TRANSPORT_CD;
                    }
                    if (ok_ut && arg == AB_RALLY_UNIT) {
                        g.ability_rally_cd_until[seat] = g.st->current_frame + ABILITY_RALLY_CD;
                    }
                    if (ok_ut && arg == AB_REPAIR) {
                        g.ability_repair_cd_until[seat] = g.st->current_frame + ABILITY_REPAIR_CD;
                    }
                    return ok_ut;
                }

                // 3) No-target / self / toggle / cancel abilities (0..10, 16..22, and 54 AB_CANCEL_MORPH)
                std::vector<static_vector<unit_t*, 12>> ab_chunks;
                if (arg == AB_MORPH_ARCHON || arg == AB_MORPH_DARK_ARCHON) {
                    unit_t* u2 = (arg == AB_MORPH_ARCHON) ? g.ability_ht2[seat] : g.ability_dt2[seat];
                    if (u2 == u) u2 = g.ability_unit[seat][arg];
                    if (!u2 || u2 == u || af.unit_dead(u2) || u2->owner != owner) return false;
                    static_vector<unit_t*, 12> pair_u;
                    pair_u.push_back(u);
                    pair_u.push_back(u2);
                    ab_chunks.push_back(pair_u);
                } else if (arg == AB_ARM_NUKE || arg == AB_UNLOAD_ALL || arg == AB_LIFTOFF ||
                           arg == AB_CANCEL_BLDG || arg == AB_CANCEL_QUEUE || arg == AB_CANCEL_RES_UPG || arg == AB_CANCEL_MORPH) {
                    static_vector<unit_t*, 12> single;
                    single.push_back(u);
                    ab_chunks.push_back(single);
                } else {
                    bool same_t = (arg != AB_HOLD && arg != AB_STOP);
                    collect_unit_groups(af, g, owner, u, group_mode, false, ab_chunks, false, same_t);
                }
                bool ok = false;
                for (const auto& grp : ab_chunks) {
                    if (grp.size() == 1) { rec_select_one(g, af, owner, grp[0]); af.action_select(owner, grp[0]); }
                    else { rec_select_group(g, af, owner, grp); af.action_select(owner, grp); }
                    bool chunk_ok = false;
                    switch (arg) {
                        case AB_SIEGE: rec2(38); chunk_ok = af.action_siege(owner, false); break;
                        case AB_UNSIEGE: rec2(37); chunk_ok = af.action_unsiege(owner, false); break;
                        case AB_STIM: rec1(54); chunk_ok = af.action_stim_pack(owner); break;
                        case AB_BURROW: rec2(44); chunk_ok = af.action_burrow(owner, false); break;
                        case AB_UNBURROW: rec2(45); chunk_ok = af.action_unburrow(owner); break;
                        case AB_CLOAK: rec2(33); chunk_ok = af.action_cloak(owner); break;
                        case AB_DECLOAK: rec2(34); chunk_ok = af.action_decloak(owner); break;
                        case AB_HOLD: rec2(43); chunk_ok = af.action_hold_position(owner, false); break;
                        case AB_STOP: rec2(26); chunk_ok = af.action_stop(owner, false); break;
                        case AB_MORPH_ARCHON: rec1(42); chunk_ok = af.action_morph_archon(owner); break;
                        case AB_MORPH_DARK_ARCHON: rec1(90); chunk_ok = af.action_morph_dark_archon(owner); break;
                        case AB_TRAIN_FIGHTER: rec1(39); chunk_ok = af.action_train_fighter(owner); break;
                        case AB_ARM_NUKE: {
                            const unit_type_t* nut = af.get_unit_type(UnitTypes::Terran_Nuclear_Missile);
                            if (g.replay) {
                                uint8_t b[3] = {31, 0, 0};
                                put_u16(b + 1, uint16_t(nut->id));
                                rec_bytes(g, owner, b, 3);
                            }
                            chunk_ok = af.action_train(owner, nut);
                            break;
                        }
                        case AB_UNLOAD_ALL: {
                            bool had_loaded = !af.loaded_units(u).empty();
                            rec2(40);
                            af.action_unload_all(owner, false);
                            chunk_ok = had_loaded;
                            break;
                        }
                        case AB_LIFTOFF: {
                            xy lp = clamp_pos(u);
                            if (g.replay) {
                                uint8_t b[5];
                                b[0] = 47;
                                put_u16(b + 1, uint16_t(int16_t(lp.x)));
                                put_u16(b + 3, uint16_t(int16_t(lp.y)));
                                rec_bytes(g, owner, b, 5);
                            }
                            chunk_ok = af.action_liftoff(owner, lp);
                            break;
                        }
                        case AB_CANCEL_BLDG: rec1(24); chunk_ok = af.action_cancel_building_unit(owner); break;
                        case AB_CANCEL_MORPH: rec1(25); chunk_ok = af.action_cancel_morph(owner); break;
                        case AB_CANCEL_QUEUE: {
                            if (g.replay) {
                                uint8_t b[3] = {32, 0, 0};
                                put_u16(b + 1, uint16_t(254));
                                rec_bytes(g, owner, b, 3);
                            }
                            chunk_ok = af.action_cancel_build_queue(owner, 254);
                            break;
                        }
                        case AB_CANCEL_RES_UPG: {
                            if (af.unit_is_researching(u)) {
                                rec1(49);
                                chunk_ok = af.action_cancel_research(owner);
                            } else if (af.unit_is_upgrading(u)) {
                                rec1(51);
                                chunk_ok = af.action_cancel_upgrade(owner);
                            }
                            break;
                        }
                        default: return false;
                    }
                    if (chunk_ok && is_unit_toggle_ability(arg)) {
                        for (unit_t* gu : grp) {
                            int cd = ((arg == AB_BURROW || arg == AB_UNBURROW) && (int)gu->unit_type->id != 103)
                                     ? ABILITY_UNIT_BURROW_CD : ABILITY_UNIT_TOGGLE_CD;
                            g.unit_toggle_cd[seat][af.get_unit_id(gu).raw_value] = g.st->current_frame + cd;
                        }
                    }
                    ok |= chunk_ok;
                }
                if (ok && is_toggle_ability(arg)) {
                    g.ability_toggle_cd_until[seat] = g.st->current_frame + ABILITY_TOGGLE_CD;
                }
                if (ok && (arg == AB_HOLD || arg == AB_STOP)) {
                    g.ability_stance_cd_until[seat] = g.st->current_frame + ABILITY_STANCE_CD;
                }
                if (ok && is_cancel_ability(arg)) {
                    g.ability_cancel_cd_until[seat] = g.st->current_frame + ABILITY_CANCEL_CD;
                }
                if (ok && arg == AB_UNLOAD_ALL && (int)u->unit_type->id == 125) {
                    g.ability_transport_cd_until[seat] = g.st->current_frame + ABILITY_TRANSPORT_CD;
                }
                return ok;
            }

            default:
                return false;
        }
    }

    void pack_seat(int seat) {
        auto& g = inst_;
        const int e = 0;
        auto& buf = bufs_;
        int owner = g.slots[seat];
        int opp_owner = g.slots[1 - seat];
        int race_id = g.races[seat];
        int opp_race = g.races[1 - seat];
        int seat_idx = 2 * e + seat;
        NovaActionFunctions af(*g.st, *g.ast, g.slots[0], g.slots[1]);

        float* glob = buf.globals + seat_idx * GLOB_DIM;
        float* ents = buf.entities + seat_idx * MAX_ENT * ENT_DIM;
        uint8_t* emask = buf.ent_mask + seat_idx * MAX_ENT;
        uint8_t* wmask = buf.worker_mask + seat_idx * MAX_ENT;
        uint8_t* mmask = buf.mobile_mask + seat_idx * MAX_ENT;
        uint8_t* cmask = buf.combat_mask + seat_idx * MAX_ENT;
        uint8_t* rmask = buf.res_mask + seat_idx * MAX_ENT;
        uint8_t* nmask = buf.enemy_mask + seat_idx * MAX_ENT;
        float* spat = buf.spatial + seat_idx * SPATIAL_CH * GRID_CELLS;
        uint8_t* amask = buf.act_mask + seat_idx * NUM_ACTS;
        uint8_t* argm = buf.arg_mask + seat_idx * ARG_MASK_ROWS * ARG_DIM;
        uint8_t* posm = buf.pos_mask + seat_idx * POS_MASK_CH * GRID_CELLS;

        std::memset(glob, 0, GLOB_DIM * sizeof(float));
        std::memset(ents, 0, MAX_ENT * ENT_DIM * sizeof(float));
        std::memset(emask, 0, MAX_ENT);
        std::memset(wmask, 0, MAX_ENT);
        std::memset(mmask, 0, MAX_ENT);
        std::memset(cmask, 0, MAX_ENT);
        std::memset(rmask, 0, MAX_ENT);
        std::memset(nmask, 0, MAX_ENT);
        std::memset(amask, 0, NUM_ACTS);
        std::memset(argm, 0, ARG_MASK_ROWS * ARG_DIM);
        std::memset(posm, 0, POS_MASK_CH * GRID_CELLS);

        // Copy static spatial channels 0..3 and zero dynamic 4..14
        std::memcpy(spat, g.static_grid.data(), 4 * GRID_CELLS * sizeof(float));
        std::memset(spat + 4 * GRID_CELLS, 0, (SPATIAL_CH - 4) * GRID_CELLS * sizeof(float));

        // Fill CoordConv channels 12 (x), 13 (y), and 14 (other map start locations — 100% legal map info)
        for (int cy = 0; cy < GRID_SIDE; ++cy) {
            float fy = (float(cy) + 0.5f) / float(GRID_SIDE);
            for (int cx = 0; cx < GRID_SIDE; ++cx) {
                int cell = cy * GRID_SIDE + cx;
                spat[12 * GRID_CELLS + cell] = (float(cx) + 0.5f) / float(GRID_SIDE);
                spat[13 * GRID_CELLS + cell] = fy;
            }
        }
        for (int sl : g.playable_slots) {
            if (sl == owner) continue;
            int sc = px_to_cell(g, g.all_start_pos[sl]);
            int scx = sc % GRID_SIDE, scy = sc / GRID_SIDE;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = scy + dy;
                if (ny < 0 || ny >= GRID_SIDE) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = scx + dx;
                    if (nx < 0 || nx >= GRID_SIDE) continue;
                    float w = (dx == 0 && dy == 0) ? 1.0f : 0.5f;
                    int cell = ny * GRID_SIDE + nx;
                    spat[14 * GRID_CELLS + cell] = std::max(spat[14 * GRID_CELLS + cell], w);
                }
            }
        }

        // Fill dynamic tile fog/creep channels + buildability masks (incl. v4 exact depot legality ch 5!)
        uint8_t own_bit = uint8_t(1u << owner);
        bool has_build_std = false, has_build_pylon = false, has_build_creep = false, has_build_depot = false;
        const unit_type_t* depot_ut = af.get_unit_type(
            race_id == 1 ? UnitTypes::Terran_Command_Center
                         : (race_id == 2 ? UnitTypes::Protoss_Nexus : UnitTypes::Zerg_Hatchery));
        const unit_type_t* rax_ut = (race_id == 1) ? af.get_unit_type(UnitTypes::Terran_Barracks) : nullptr;
        const int d_pw = depot_ut->placement_size.x / 32;
        const int d_ph = depot_ut->placement_size.y / 32;
        int vis_cells_cnt = 0, exp_cells_cnt = 0, powered_cells_cnt = 0;
        std::array<uint8_t, GRID_CELLS> cell_is_vis{};
        std::array<uint8_t, GRID_CELLS> free_b_grid{};
        std::array<uint8_t, GRID_CELLS> std_small{};
        for (int cy = 0; cy < GRID_SIDE; ++cy) {
            int ty0 = (cy * g.map_h) / GRID_SIDE;
            int ty1 = std::max(ty0 + 1, ((cy + 1) * g.map_h) / GRID_SIDE);
            for (int cx = 0; cx < GRID_SIDE; ++cx) {
                int tx0 = (cx * g.map_w) / GRID_SIDE;
                int tx1 = std::max(tx0 + 1, ((cx + 1) * g.map_w) / GRID_SIDE);
                int cnt = 0, exp_c = 0, vis_c = 0, crp_c = 0, free_b = 0, free_crp = 0;
                for (int ty = ty0; ty < ty1 && ty < g.map_h; ++ty) {
                    for (int tx = tx0; tx < tx1 && tx < g.map_w; ++tx) {
                        const auto& tile = g.st->tiles[ty * g.map_w + tx];
                        ++cnt;
                        bool is_exp = (~tile.explored & own_bit) != 0;
                        bool is_vis = (~tile.visible & own_bit) != 0;
                        bool is_crp = (tile.flags & tile_t::flag_has_creep) != 0;
                        if (is_exp) ++exp_c;
                        if (is_vis) ++vis_c;
                        if (is_crp && is_exp) ++crp_c;
                        bool b_ok = is_exp && !(tile.flags & (tile_t::flag_unbuildable | tile_t::flag_partially_walkable | tile_t::flag_occupied));
                        if (b_ok && !is_crp) ++free_b;
                        if (b_ok && is_crp) ++free_crp;
                    }
                }
                int cell = cy * GRID_SIDE + cx;
                float inv = cnt > 0 ? (1.0f / float(cnt)) : 0.0f;
                float f_exp = float(exp_c) * inv;
                float f_vis = float(vis_c) * inv;
                spat[4 * GRID_CELLS + cell] = f_exp;
                spat[5 * GRID_CELLS + cell] = f_vis;
                spat[6 * GRID_CELLS + cell] = float(crp_c) * inv;
                if (f_exp > 0.5f) ++exp_cells_cnt;
                if (f_vis > 0.5f) {
                    ++vis_cells_cnt;
                    cell_is_vis[cell] = 1;
                    g.fog_staleness[seat][cell] = 0.0f;
                    // Clear stale last-seen enemy building when cell is actively visible (re-set below if still present)
                    g.last_seen_enemy_bldg[seat][cell] = 0;
                } else {
                    g.fog_staleness[seat][cell] = std::min(1.0f, g.fog_staleness[seat][cell] + 0.006f);
                }
                // Walkable mask (ch 0)
                if (g.static_grid[0 * GRID_CELLS + cell] > 0.1f) {
                    posm[0 * GRID_CELLS + cell] = 1;
                }
                free_b_grid[cell] = (uint8_t)std::min(255, free_b);
                if (race_id == 1) {
                    bool fit_4x3 = false;
                    if (free_b >= 9) {
                        static constexpr int T_OFF[4][2] = {{0, 0}, {0, 1}, {-1, 0}, {1, 0}};
                        for (int k = 0; k < 4; ++k) {
                            int tx = tx0 + T_OFF[k][0], ty = ty0 + T_OFF[k][1];
                            if (tx < 0 || ty < 0 || tx + 4 > g.map_w || ty + 3 > g.map_h) continue;
                            xy ppx(tx * 32 + 64, ty * 32 + 48);
                            if (af.can_place_building(nullptr, owner, rax_ut, ppx, false, false)) {
                                fit_4x3 = true;
                                break;
                            }
                        }
                    }
                    if (fit_4x3) {
                        posm[1 * GRID_CELLS + cell] = 1;
                        has_build_std = true;
                    } else if (free_b >= 4) {
                        std_small[cell] = 1;
                    }
                } else if (free_b >= 4) {
                    posm[1 * GRID_CELLS + cell] = 1;
                    has_build_std = true;
                }
                if (free_crp >= 4) {
                    posm[3 * GRID_CELLS + cell] = 1;
                    has_build_creep = true;
                }
            }
        }
        if (race_id == 1 && !has_build_std) {
            for (int i = 0; i < GRID_CELLS; ++i) {
                if (std_small[i]) {
                    posm[1 * GRID_CELLS + i] = 1;
                    has_build_std = true;
                }
            }
        }

        // Exact optimal expansion spots (posm ch 5 & spat ch 18)
        for (const auto& bs : g.base_spots) {
            if (af.can_place_building(nullptr, owner, depot_ut, bs.center_px, false, false)) {
                posm[5 * GRID_CELLS + bs.cell] = 1;
                spat[18 * GRID_CELLS + bs.cell] = 1.0f;
                has_build_depot = true;
            }
        }

        // Protoss pylon matrix channel (ch 7) + exact OpenBW psionic-matrix build mask (posm ch 2)
        // Prefer cells with >=9 free buildable tiles so 4x3 Gateways/Citadels place cleanly; fall back to >=4 if none.
        if (race_id == 2) {
            std::array<uint8_t, GRID_CELLS> powered_small{};
            for (unit_t* pu : ptr(g.st->psionic_matrix_units)) {
                if (!pu || pu->owner != owner || !pu->sprite) continue;
                int pc = px_to_cell(g, pu->sprite->position);
                int pcx = pc % GRID_SIDE, pcy = pc / GRID_SIDE;
                for (int dy = -2; dy <= 2; ++dy) {
                    int ny = pcy + dy;
                    if (ny < 0 || ny >= GRID_SIDE) continue;
                    for (int dx = -2; dx <= 2; ++dx) {
                        int nx = pcx + dx;
                        if (nx < 0 || nx >= GRID_SIDE) continue;
                        int cell = ny * GRID_SIDE + nx;
                        if (posm[2 * GRID_CELLS + cell]) continue;
                        int tx0 = (nx * g.map_w) / GRID_SIDE;
                        int ty0 = (ny * g.map_h) / GRID_SIDE;
                        int tx1 = std::max(tx0 + 1, ((nx + 1) * g.map_w) / GRID_SIDE);
                        int ty1 = std::max(ty0 + 1, ((ny + 1) * g.map_h) / GRID_SIDE);
                        // Check actual OpenBW psionic matrix on 4 interior sample positions in the cell
                        bool powered = false;
                        int sx[2] = {tx0 + (tx1 - tx0) / 4, tx0 + (3 * (tx1 - tx0)) / 4};
                        int sy[2] = {ty0 + (ty1 - ty0) / 4, ty0 + (3 * (ty1 - ty0)) / 4};
                        for (int iy = 0; iy < 2 && !powered; ++iy) {
                            for (int ix = 0; ix < 2; ++ix) {
                                xy ppx(sx[ix] * 32 + 16, sy[iy] * 32 + 16);
                                if (af.is_in_psionic_matrix(owner, ppx)) {
                                    powered = true;
                                    break;
                                }
                            }
                        }
                        if (powered) {
                            spat[7 * GRID_CELLS + cell] = 1.0f;
                            if (free_b_grid[cell] >= 9) {
                                posm[2 * GRID_CELLS + cell] = 1;
                                has_build_pylon = true;
                                ++powered_cells_cnt;
                            } else if (posm[1 * GRID_CELLS + cell]) {
                                powered_small[cell] = 1;
                            }
                        }
                    }
                }
            }
            if (!has_build_pylon) {
                for (int i = 0; i < GRID_CELLS; ++i) {
                    if (powered_small[i]) {
                        posm[2 * GRID_CELLS + i] = 1;
                        has_build_pylon = true;
                        ++powered_cells_cnt;
                    }
                }
            }
        }

        // Collect strictly fog-of-war visible entities into priority buckets
        std::vector<unit_t*> own_workers, own_combat, own_bldgs, own_gas_bldgs, vis_enemies, vis_resources;
        own_workers.reserve(48);
        own_combat.reserve(64);
        own_bldgs.reserve(32);
        own_gas_bldgs.reserve(8);
        vis_enemies.reserve(48);
        vis_resources.reserve(32);

        std::array<float, 56> type_counts{};
        std::array<float, N_BUILD> completed_build_counts{};
        std::array<float, N_BUILD> pending_build_counts{};
        std::array<float, GRID_CELLS> live_res_grid{};
        std::vector<xy> own_depot_positions;
        own_depot_positions.reserve(8);
        int idle_workers = 0, min_gatherers = 0, gas_gatherers = 0;
        int in_flight_builders = 0, under_constr_bldgs = 0;
        int queued_workers = 0, observer_cnt = 0, queued_observers = 0, zerg_morphed_def_cnt = 0;
        int vis_enemy_combat = 0, vis_enemy_bldgs = 0;
        float own_combat_val = 0.0f;
        unit_t* any_free_worker = nullptr;
        bool has_geyser = false;

        g.train_producer[seat].fill(nullptr);
        g.morph_producer[seat].fill(nullptr);
        g.res_producer[seat].fill(nullptr);
        g.ability_unit[seat].fill(nullptr);
        g.ability_target[seat].fill(nullptr);
        g.ability_ht2[seat] = nullptr;
        g.ability_dt2[seat] = nullptr;
        std::array<int, N_TRAIN> train_q_len{};
        train_q_len.fill(99);
        auto unit_toggle_ready = [&](const unit_t* u) -> bool {
            auto it = g.unit_toggle_cd[seat].find(af.get_unit_id(u).raw_value);
            return it == g.unit_toggle_cd[seat].end() || g.st->current_frame >= it->second;
        };
        const bool bunker_cd_active = (g.st->current_frame < g.ability_transport_cd_until[seat]);

        const bool has_siege_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Tank_Siege_Mode];
        const bool has_stim_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Stim_Packs];
        const bool has_wraith_cloak = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Cloaking_Field];
        const bool has_ghost_cloak = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Personnel_Cloaking];
        const bool has_mine_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Spider_Mines];
        const bool has_lockdown_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Lockdown];
        const bool has_yamato_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Yamato_Gun];
        const bool has_irradiate_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Irradiate];
        const bool has_emp_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::EMP_Shockwave];
        const bool has_restoration_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Restoration];
        const bool has_flare_tech = (race_id == 1) && g.st->tech_researched[owner][TechTypes::Optical_Flare];
        const bool has_storm_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Psionic_Storm];
        const bool has_halluc_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Hallucination];
        const bool has_recall_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Recall];
        const bool has_stasis_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Stasis_Field];
        const bool has_dweb_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Disruption_Web];
        const bool has_mc_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Mind_Control];
        const bool has_maelstrom_tech = (race_id == 2) && g.st->tech_researched[owner][TechTypes::Maelstrom];
        const bool has_burrow_tech = (race_id == 0) && g.st->tech_researched[owner][TechTypes::Burrowing];
        const bool has_plague_tech = (race_id == 0) && g.st->tech_researched[owner][TechTypes::Plague];
        const bool has_ensnare_tech = (race_id == 0) && g.st->tech_researched[owner][TechTypes::Ensnare];
        const bool has_consume_tech = (race_id == 0) && g.st->tech_researched[owner][TechTypes::Consume];
        const bool has_broodling_tech = (race_id == 0) && g.st->tech_researched[owner][TechTypes::Spawn_Broodlings];
        const bool has_parasite_tech = (race_id == 0) && g.st->tech_researched[owner][TechTypes::Parasite];
        const int cur_min = g.st->current_minerals[owner];
        const int cur_gas = g.st->current_gas[owner];
        int ht_count = 0, dt_count = 0;
        bool has_ready_nuke = false;
        unit_t* first_linked_nydus = nullptr;
        unit_t* first_damaged_mech = nullptr;
        unit_t* first_damaged_shield = nullptr;
        unit_t* first_own_non_bldg = nullptr;
        unit_t* first_own_debuffed = nullptr;
        unit_t* first_own_ground = nullptr;
        unit_t* first_own_consumable = nullptr;
        unit_t* first_own_halluc = nullptr;
        unit_t* first_en_any = nullptr;
        unit_t* first_en_non_bldg = nullptr;
        unit_t* first_en_org = nullptr;
        unit_t* first_en_mech = nullptr;
        unit_t* first_en_brood = nullptr;
        unit_t* first_en_infest = nullptr;
        unit_t* first_en_energy = nullptr;
        unit_t* first_en_mc = nullptr;
        std::vector<unit_t*> open_transports;
        open_transports.reserve(8);

        for (unit_t* u : ptr(g.st->visible_units)) {
            if (!u || !u->unit_type || !u->sprite) continue;
            int id = (int)u->unit_type->id;
            int cell = px_to_cell(g, u->sprite->position);

            if (u->owner == owner) {
                bool comp = (u->status_flags & unit_t::status_flag_completed) != 0;
                // Count for global summary
                for (int k = 0; k < 56; ++k) {
                    if (SUMMARY_TYPES[k] == id || (id == 30 && SUMMARY_TYPES[k] == 5)) {
                        type_counts[k] += 1.0f;
                        break;
                    }
                }

                if (u->unit_type->flags & unit_type_t::flag_building) {
                    if (comp && is_gas_bldg_id(id)) {
                        own_gas_bldgs.push_back(u);
                    } else {
                        own_bldgs.push_back(u);
                    }
                    spat[10 * GRID_CELLS + cell] += 1.0f;
                    if (is_depot_id(id)) {
                        spat[17 * GRID_CELLS + cell] = 1.0f;
                        own_depot_positions.push_back(u->sprite->position);
                    }
                    int mapped_id = (id == 132 || id == 133) ? 131 : (id == 137 ? 141 : id);
                    int bi = build_vocab_index(mapped_id);
                    if (id == 146 || id == 144) ++zerg_morphed_def_cnt;
                    if (!comp) {
                        ++under_constr_bldgs;
                        if (bi >= 0) pending_build_counts[bi] += 1.0f;
                        if (!g.ability_unit[seat][AB_CANCEL_BLDG]) g.ability_unit[seat][AB_CANCEL_BLDG] = u;
                    } else {
                        if (bi >= 0) completed_build_counts[bi] += 1.0f;
                        if (af.ut_mechanical(u) && u->hp < u->unit_type->hitpoints && !first_damaged_mech) {
                            first_damaged_mech = u;
                        }
                        if (id == 107 && u->energy.integer_part() >= 50 && !g.ability_unit[seat][AB_SCANNER_SWEEP]) {
                            g.ability_unit[seat][AB_SCANNER_SWEEP] = u;
                        } else if (id == 108) {
                            if (u->building.silo.nuke && u->building.silo.ready) {
                                has_ready_nuke = true;
                            } else if (!u->building.silo.nuke && u->build_queue.empty() && cur_min >= 100 && cur_gas >= 100 &&
                                       af.has_available_supply_for(owner, af.get_unit_type(UnitTypes::Terran_Nuclear_Missile), false) &&
                                       !g.ability_unit[seat][AB_ARM_NUKE]) {
                                g.ability_unit[seat][AB_ARM_NUKE] = u;
                            }
                        } else if (id == 125) {
                            if (!bunker_cd_active && af.unit_provides_space(u)) open_transports.push_back(u);
                            if (!bunker_cd_active && !af.loaded_units(u).empty() && !g.ability_unit[seat][AB_UNLOAD_ALL]) {
                                g.ability_unit[seat][AB_UNLOAD_ALL] = u;
                            }
                        } else if (id == 172 && u->energy.integer_part() >= 10 && !g.ability_unit[seat][AB_RECHARGE_SHIELDS]) {
                            g.ability_unit[seat][AB_RECHARGE_SHIELDS] = u;
                        } else if (id == 134) {
                            if (!u->building.nydus.exit && !g.ability_unit[seat][AB_NYDUS_EXIT]) {
                                g.ability_unit[seat][AB_NYDUS_EXIT] = u;
                            } else if (u->building.nydus.exit && af.u_completed(u->building.nydus.exit) && !first_linked_nydus) {
                                first_linked_nydus = u;
                            }
                        }
                        // Terran Lift-Off / Land
                        if (u->unit_type->flags & unit_type_t::flag_flying_building) {
                            if (af.u_flying(u)) {
                                if ((!u->order_type || u->order_type->id != Orders::BuildingLand) && !g.ability_unit[seat][AB_LAND])
                                    g.ability_unit[seat][AB_LAND] = u;
                            } else if (!af.unit_is_constructing(u) && !af.unit_is_researching(u) && !af.unit_is_upgrading(u) &&
                                       af.unit_can_receive_order(u, af.get_order_type(Orders::BuildingLiftoff), owner) &&
                                       !g.ability_unit[seat][AB_LIFTOFF]) {
                                g.ability_unit[seat][AB_LIFTOFF] = u;
                            }
                        }
                        // Rally / Cancel Queue / Cancel Morph / Cancel Research or Upgrade
                        if (af.unit_is_factory(u) && !af.u_flying(u)) {
                            if (!g.ability_unit[seat][AB_RALLY_POS]) g.ability_unit[seat][AB_RALLY_POS] = u;
                            if (!g.ability_unit[seat][AB_RALLY_UNIT]) g.ability_unit[seat][AB_RALLY_UNIT] = u;
                        }
                        if (!u->build_queue.empty()) {
                            if (id == 131 || id == 132 || id == 141 || id == 143) {
                                if (!g.ability_unit[seat][AB_CANCEL_MORPH]) g.ability_unit[seat][AB_CANCEL_MORPH] = u;
                            } else if (!g.ability_unit[seat][AB_CANCEL_QUEUE]) {
                                g.ability_unit[seat][AB_CANCEL_QUEUE] = u;
                            }
                        }
                        if ((af.unit_is_researching(u) || af.unit_is_upgrading(u)) && !g.ability_unit[seat][AB_CANCEL_RES_UPG]) {
                            g.ability_unit[seat][AB_CANCEL_RES_UPG] = u;
                        }
                    }
                    for (const unit_type_t* qut : u->build_queue) {
                        if (!qut) continue;
                        int qid = (int)qut->id;
                        if (is_worker_id(qid)) ++queued_workers;
                        else if (qid == 84) ++queued_observers;
                    }
                    if (comp && !is_passive_bldg_id(id) && id != 108) {
                        // Check TRAIN legality (race-filtered, exact 200-supply cap!)
                        int qlen = (int)u->build_queue.size();
                        if (qlen < 5) {
                            for (int ti = 0; ti < N_TRAIN; ++ti) {
                                if (TRAIN_RACE[ti] != race_id) continue;
                                if (qlen >= train_q_len[ti]) continue;
                                const unit_type_t* ut = af.get_unit_type((UnitTypes)TRAIN_VOCAB[ti]);
                                if (cur_min >= ut->mineral_cost && cur_gas >= ut->gas_cost && af.unit_can_build(u, ut) &&
                                    af.has_available_supply_for(owner, ut, false)) {
                                    g.train_producer[seat][ti] = u;
                                    train_q_len[ti] = qlen;
                                }
                            }
                        }
                        // Check MORPH_ADDON legality (race-filtered, skip busy/blocked addon tiles!)
                        for (int mi = 0; mi < N_ADDON_MORPH; ++mi) {
                            if (ADDON_MORPH_RACE[mi] != race_id) continue;
                            if (g.morph_producer[seat][mi]) continue;
                            const unit_type_t* ut = af.get_unit_type((UnitTypes)ADDON_MORPH_VOCAB[mi]);
                            if (cur_min < ut->mineral_cost || cur_gas < ut->gas_cost) continue;
                            if (ut->flags & unit_type_t::flag_addon) {
                                bool busy_addon = (u->order_type && (u->order_type->id == Orders::PlaceAddon || u->order_type->id == Orders::LiftingOff)) ||
                                                  (u->secondary_order_type && u->secondary_order_type->id == Orders::BuildAddon);
                                if (!u->building.addon && !busy_addon && af.unit_can_build(u, ut)) {
                                    const order_type_t* ao = af.get_order_type(Orders::PlaceAddon);
                                    xy ap = u->sprite->position - xy(u->unit_type->placement_size.x / 2, u->unit_type->placement_size.y / 2)
                                            + ut->addon_position;
                                    int atx = ap.x / 32, aty = ap.y / 32;
                                    int apw = ut->placement_size.x / 32, aph = ut->placement_size.y / 32;
                                    if (ap.x >= 0 && ap.y >= 0 && atx + apw <= g.map_w && aty + aph <= g.map_h) {
                                        xy ap_center(atx * 32 + ut->placement_size.x / 2, aty * 32 + ut->placement_size.y / 2);
                                        if (af.unit_build_order_valid(u, ao, ut, owner) &&
                                            af.can_place_building(u, owner, ut, ap_center, false, false)) {
                                            g.morph_producer[seat][mi] = u;
                                        }
                                    }
                                }
                            } else {
                                if (af.unit_can_build(u, ut)) {
                                    g.morph_producer[seat][mi] = u;
                                }
                            }
                        }
                        // Check RESEARCH & UPGRADE legality (all 25 techs + all 50 upgrades, race-filtered!)
                        for (int ri = 0; ri < N_TECH; ++ri) {
                            if (TECH_RACE[ri] != race_id) continue;
                            if (g.res_producer[seat][ri]) continue;
                            const tech_type_t* tt = af.get_tech_type((TechTypes)TECH_VOCAB[ri]);
                            if (af.unit_can_research(u, tt, owner) && af.has_available_resources_for(owner, tt, true)) {
                                g.res_producer[seat][ri] = u;
                            }
                        }
                        for (int ui = 0; ui < N_UPG; ++ui) {
                            if (UPG_RACE[ui] != race_id) continue;
                            if (g.res_producer[seat][N_TECH + ui]) continue;
                            const upgrade_type_t* upg = af.get_upgrade_type((UpgradeTypes)UPG_VOCAB[ui]);
                            if (af.unit_can_upgrade(u, upg, owner) && af.has_available_resources_for(owner, upg, true)) {
                                g.res_producer[seat][N_TECH + ui] = u;
                            }
                        }
                    }
                } else if (is_worker_id(id)) {
                    own_workers.push_back(u);
                    spat[8 * GRID_CELLS + cell] += 1.0f;
                    if (comp) {
                        if (!first_own_non_bldg) first_own_non_bldg = u;
                        if (!first_own_debuffed && unit_has_removable_debuff(u)) first_own_debuffed = u;
                        if (!first_own_ground) first_own_ground = u;
                        if (race_id == 0 && !first_own_consumable) first_own_consumable = u;
                        if (af.ut_mechanical(u) && u->hp < u->unit_type->hitpoints && !first_damaged_mech) first_damaged_mech = u;
                        if (u->unit_type->has_shield && u->shield_points.integer_part() < u->unit_type->shield_points && !first_damaged_shield) first_damaged_shield = u;
                        if (id == 7 && !is_worker_busy_building(u) && !g.ability_unit[seat][AB_REPAIR]) g.ability_unit[seat][AB_REPAIR] = u;
                        if (id == 41 && has_burrow_tech) {
                            if (u->status_flags & unit_t::status_flag_burrowed) {
                                if (!g.ability_unit[seat][AB_UNBURROW]) g.ability_unit[seat][AB_UNBURROW] = u;
                            } else if (!g.ability_unit[seat][AB_BURROW]) {
                                g.ability_unit[seat][AB_BURROW] = u;
                            }
                        }
                        if (is_unit_idle(u)) ++idle_workers;
                        if (u->order_type) {
                            auto oid = u->order_type->id;
                            if (oid == Orders::MoveToMinerals || oid == Orders::WaitForMinerals || oid == Orders::MiningMinerals || oid == Orders::ReturnMinerals)
                                ++min_gatherers;
                            else if (oid == Orders::MoveToGas || oid == Orders::WaitForGas || oid == Orders::HarvestGas || oid == Orders::ReturnGas)
                                ++gas_gatherers;
                        }
                        if (!any_free_worker && is_worker_free_for_build(u)) any_free_worker = u;
                        int wbi = worker_inflight_build_idx(u);
                        if (wbi >= 0) {
                            ++in_flight_builders;
                            pending_build_counts[wbi] += 1.0f;
                        }
                    }
                } else {
                    own_combat.push_back(u);
                    if (id == 84) ++observer_cnt;
                    if (id == 36) {
                        for (const unit_type_t* qut : u->build_queue) {
                            if (qut && is_worker_id((int)qut->id)) ++queued_workers;
                        }
                    }
                    spat[9 * GRID_CELLS + cell] += 1.0f;
                    if (u->unit_type->flags & unit_type_t::flag_flyer) {
                        spat[20 * GRID_CELLS + cell] = std::min(1.0f, spat[20 * GRID_CELLS + cell] + 0.25f);
                    }
                    if ((id == 36 || id == 59 || id == 97) && !g.ability_unit[seat][AB_CANCEL_MORPH]) {
                        g.ability_unit[seat][AB_CANCEL_MORPH] = u;
                    }
                    own_combat_val += unit_material_value(u->unit_type);
                    // Track exact legal special abilities for ACT_ABILITY mask (row 4)
                    if (comp) {
                        bool is_burrowed = (u->status_flags & unit_t::status_flag_burrowed) != 0;
                        bool is_real_unit = (id != 35 && id != 36 && id != 59 && id != 97 && id != 73 && id != 85);
                        if (is_real_unit) {
                            if (!first_own_non_bldg) first_own_non_bldg = u;
                            if (!first_own_debuffed && unit_has_removable_debuff(u)) first_own_debuffed = u;
                            if (!af.u_flying(u) && !first_own_ground) first_own_ground = u;
                            if (race_id == 0 && id != 46 && !first_own_consumable) first_own_consumable = u;
                            if (!first_own_halluc) first_own_halluc = u;
                            if (af.ut_mechanical(u) && u->hp < u->unit_type->hitpoints && !first_damaged_mech) first_damaged_mech = u;
                            if (u->unit_type->has_shield && u->shield_points.integer_part() < u->unit_type->shield_points && !first_damaged_shield) first_damaged_shield = u;
                            if (!is_burrowed && !is_worker_id(id) && (u->unit_type->flags & unit_type_t::flag_can_move)) {
                                if (!g.ability_unit[seat][AB_PATROL]) g.ability_unit[seat][AB_PATROL] = u;
                                if (!g.ability_unit[seat][AB_FOLLOW]) g.ability_unit[seat][AB_FOLLOW] = u;
                                if (id != 42) {
                                    if ((!u->order_type || u->order_type->id != Orders::HoldPosition) && !g.ability_unit[seat][AB_HOLD])
                                        g.ability_unit[seat][AB_HOLD] = u;
                                    if (!is_unit_idle(u) && !g.ability_unit[seat][AB_STOP]) g.ability_unit[seat][AB_STOP] = u;
                                }
                            }
                        }
                        // Transports (Shuttle, Dropship, Overlord with Ventral Sacs) — unthrottled!
                        if ((id == 69 || id == 11 || id == 42) && af.unit_provides_space(u)) {
                            open_transports.push_back(u);
                            if (!af.loaded_units(u).empty()) {
                                // Prefer flying transports over bunkers for AB_UNLOAD_ALL
                                if (!g.ability_unit[seat][AB_UNLOAD_ALL] || (int)g.ability_unit[seat][AB_UNLOAD_ALL]->unit_type->id == 125)
                                    g.ability_unit[seat][AB_UNLOAD_ALL] = u;
                                if (!g.ability_unit[seat][AB_UNLOAD_AT_POS]) g.ability_unit[seat][AB_UNLOAD_AT_POS] = u;
                            }
                        }
                        if (id == 5 && has_siege_tech && unit_toggle_ready(u) && !g.ability_unit[seat][AB_SIEGE]) g.ability_unit[seat][AB_SIEGE] = u;
                        else if (id == 30 && unit_toggle_ready(u) && !g.ability_unit[seat][AB_UNSIEGE]) g.ability_unit[seat][AB_UNSIEGE] = u;
                        else if ((id == 0 || id == 32) && has_stim_tech && u->hp.integer_part() > 10 && u->stim_timer == 0 && !g.ability_unit[seat][AB_STIM])
                            g.ability_unit[seat][AB_STIM] = u;
                        else if (id == 34) {
                            if (has_restoration_tech && u->energy.integer_part() >= 50 && !g.ability_unit[seat][AB_RESTORATION])
                                g.ability_unit[seat][AB_RESTORATION] = u;
                            if (has_flare_tech && u->energy.integer_part() >= 75 && !g.ability_unit[seat][AB_OPTICAL_FLARE])
                                g.ability_unit[seat][AB_OPTICAL_FLARE] = u;
                        } else if (id == 8 && has_wraith_cloak && unit_toggle_ready(u)) {
                            if (u->status_flags & unit_t::status_flag_cloaked) {
                                if (!g.ability_unit[seat][AB_DECLOAK]) g.ability_unit[seat][AB_DECLOAK] = u;
                            } else if (u->energy.integer_part() >= 25 && !g.ability_unit[seat][AB_CLOAK]) {
                                g.ability_unit[seat][AB_CLOAK] = u;
                            }
                        } else if (id == 1) {
                            if (has_ghost_cloak && unit_toggle_ready(u)) {
                                if (u->status_flags & unit_t::status_flag_cloaked) {
                                    if (!g.ability_unit[seat][AB_DECLOAK]) g.ability_unit[seat][AB_DECLOAK] = u;
                                } else if (u->energy.integer_part() >= 25 && !g.ability_unit[seat][AB_CLOAK]) {
                                    g.ability_unit[seat][AB_CLOAK] = u;
                                }
                            }
                            if (has_lockdown_tech && u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_LOCKDOWN])
                                g.ability_unit[seat][AB_LOCKDOWN] = u;
                            if (!g.ability_unit[seat][AB_NUKE_STRIKE]) g.ability_unit[seat][AB_NUKE_STRIKE] = u;
                            if (u->order_type && u->order_type->id == Orders::NukeTrack) {
                                int ncell = px_to_cell(g, u->order_target.pos);
                                spat[21 * GRID_CELLS + ncell] = 1.0f;
                            }
                        } else if (id == 9) {
                            if (u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_DEFENSIVE_MATRIX])
                                g.ability_unit[seat][AB_DEFENSIVE_MATRIX] = u;
                            if (has_emp_tech && u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_EMP])
                                g.ability_unit[seat][AB_EMP] = u;
                            if (has_irradiate_tech && u->energy.integer_part() >= 75 && !g.ability_unit[seat][AB_IRRADIATE])
                                g.ability_unit[seat][AB_IRRADIATE] = u;
                        } else if (id == 12) {
                            if (has_yamato_tech && u->energy.integer_part() >= 150 && !g.ability_unit[seat][AB_YAMATO])
                                g.ability_unit[seat][AB_YAMATO] = u;
                        } else if (id == 67) {
                            if (!u->order_type || u->order_type->id != Orders::ArchonWarp) {
                                ++ht_count;
                                if (ht_count == 1) g.ability_unit[seat][AB_MORPH_ARCHON] = u;
                                else if (ht_count == 2) g.ability_ht2[seat] = u;
                            }
                            if (has_storm_tech && u->energy.integer_part() >= 75 && !g.ability_unit[seat][AB_PSIONIC_STORM])
                                g.ability_unit[seat][AB_PSIONIC_STORM] = u;
                            if (has_halluc_tech && u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_HALLUCINATION])
                                g.ability_unit[seat][AB_HALLUCINATION] = u;
                        } else if (id == 61) {
                            if (!u->order_type || u->order_type->id != Orders::DarkArchonMeld) {
                                ++dt_count;
                                if (dt_count == 1) g.ability_unit[seat][AB_MORPH_DARK_ARCHON] = u;
                                else if (dt_count == 2) g.ability_dt2[seat] = u;
                            }
                        } else if (id == 63) {
                            if (u->energy.integer_part() >= 50 && !g.ability_unit[seat][AB_FEEDBACK])
                                g.ability_unit[seat][AB_FEEDBACK] = u;
                            if (has_mc_tech && u->energy.integer_part() >= 150 && !g.ability_unit[seat][AB_MIND_CONTROL])
                                g.ability_unit[seat][AB_MIND_CONTROL] = u;
                            if (has_maelstrom_tech && u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_MAELSTROM])
                                g.ability_unit[seat][AB_MAELSTROM] = u;
                        } else if (id == 71) {
                            if (has_recall_tech && u->energy.integer_part() >= 150 && !g.ability_unit[seat][AB_RECALL])
                                g.ability_unit[seat][AB_RECALL] = u;
                            if (has_stasis_tech && u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_STASIS])
                                g.ability_unit[seat][AB_STASIS] = u;
                        } else if (id == 60) {
                            if (has_dweb_tech && u->energy.integer_part() >= 125 && !g.ability_unit[seat][AB_DISRUPTION_WEB])
                                g.ability_unit[seat][AB_DISRUPTION_WEB] = u;
                        } else if (id == 2 && has_mine_tech && af.unit_spider_mine_count(u) > 0 && !g.ability_unit[seat][AB_SPIDER_MINE]) {
                            g.ability_unit[seat][AB_SPIDER_MINE] = u;
                        } else if (id == 45) {
                            if (has_ensnare_tech && u->energy.integer_part() >= 75 && !g.ability_unit[seat][AB_ENSNARE])
                                g.ability_unit[seat][AB_ENSNARE] = u;
                            if (has_broodling_tech && u->energy.integer_part() >= 150 && !g.ability_unit[seat][AB_BROODLING])
                                g.ability_unit[seat][AB_BROODLING] = u;
                            if (has_parasite_tech && u->energy.integer_part() >= 75 && !g.ability_unit[seat][AB_PARASITE])
                                g.ability_unit[seat][AB_PARASITE] = u;
                            if (!g.ability_unit[seat][AB_INFEST_CC])
                                g.ability_unit[seat][AB_INFEST_CC] = u;
                        } else if (id == 46) {
                            if (u->energy.integer_part() >= 100 && !g.ability_unit[seat][AB_DARK_SWARM])
                                g.ability_unit[seat][AB_DARK_SWARM] = u;
                            if (has_plague_tech && u->energy.integer_part() >= 150 && !g.ability_unit[seat][AB_PLAGUE])
                                g.ability_unit[seat][AB_PLAGUE] = u;
                            if (has_consume_tech && !g.ability_unit[seat][AB_CONSUME])
                                g.ability_unit[seat][AB_CONSUME] = u;
                        } else if ((id == 72 && cur_min >= 25) || (id == 83 && cur_min >= 15)) {
                            if (!g.ability_unit[seat][AB_TRAIN_FIGHTER] && u->build_queue.size() < 5 &&
                                af.unit_can_build(u, af.get_unit_type(id == 72 ? UnitTypes::Protoss_Interceptor : UnitTypes::Protoss_Scarab))) {
                                g.ability_unit[seat][AB_TRAIN_FIGHTER] = u;
                            }
                        }
                        if (u->status_flags & unit_t::status_flag_burrowed) {
                            if (unit_toggle_ready(u)) {
                                if (!g.ability_unit[seat][AB_UNBURROW] || id == 103) g.ability_unit[seat][AB_UNBURROW] = u;
                            }
                        } else if (id == 103 || (has_burrow_tech && is_burrowable_zerg_id(id))) {
                            if (unit_toggle_ready(u)) {
                                // Prioritize Lurkers (103) over Zerglings/Hydras/Drones for AB_BURROW
                                if (!g.ability_unit[seat][AB_BURROW] || id == 103) g.ability_unit[seat][AB_BURROW] = u;
                            }
                        }
                    }
                    // Zerg Larva / Hydralisk / Mutalisk morph eligibility (race-filtered!)
                    if (id == 35 || id == 38 || id == 43) {
                        for (int ti = 0; ti < N_TRAIN; ++ti) {
                            if (TRAIN_RACE[ti] != race_id) continue;
                            if (g.train_producer[seat][ti]) continue;
                            int target_id = TRAIN_VOCAB[ti];
                            const unit_type_t* ut = af.get_unit_type((UnitTypes)target_id);
                            if (cur_min < ut->mineral_cost || cur_gas < ut->gas_cost) continue;
                            bool ok_morph = false;
                            if (id == 35 && af.unit_can_build(u, ut)) ok_morph = true;
                            else if (id == 38 && target_id == 103 && af.unit_can_use_tech(u, af.get_tech_type(TechTypes::Lurker_Aspect))) ok_morph = true;
                            else if (id == 43 && (target_id == 44 || target_id == 62) && af.unit_can_build(u, ut)) ok_morph = true;
                            if (ok_morph && af.has_available_supply_for(owner, ut, false)) {
                                g.train_producer[seat][ti] = u;
                                train_q_len[ti] = 0;
                            }
                        }
                    }
                }
            } else if (id == (int)UnitTypes::Spell_Dark_Swarm) {
                if (u->sprite->visibility_flags & own_bit) spat[22 * GRID_CELLS + cell] = 1.0f;
            } else if (id == (int)UnitTypes::Spell_Disruption_Web) {
                if (u->sprite->visibility_flags & own_bit) spat[21 * GRID_CELLS + cell] = 1.0f;
            } else if (u->owner == opp_owner) {
                // Strictly fog-of-war filtered enemy visibility!
                if (!(u->sprite->visibility_flags & own_bit)) continue;
                if ((u->status_flags & (unit_t::status_flag_cloaked | unit_t::status_flag_burrowed)) &&
                    !(u->detected_flags & own_bit)) {
                    continue;
                }
                vis_enemies.push_back(u);
                spat[11 * GRID_CELLS + cell] += 1.0f;
                if (u->unit_type->flags & unit_type_t::flag_flyer) {
                    spat[19 * GRID_CELLS + cell] = std::min(1.0f, spat[19 * GRID_CELLS + cell] + 0.25f);
                }
                if (!first_en_any) first_en_any = u;
                if (u->unit_type->flags & unit_type_t::flag_building) {
                    ++vis_enemy_bldgs;
                    g.last_seen_enemy_bldg[seat][cell] = 1;
                    if (!first_en_infest && af.unit_can_be_infested(u)) first_en_infest = u;
                } else {
                    ++vis_enemy_combat;
                    if (!first_en_non_bldg) first_en_non_bldg = u;
                    if (!first_en_org && af.ut_organic(u)) first_en_org = u;
                    if (!first_en_mech && af.ut_mechanical(u)) first_en_mech = u;
                    if (!first_en_brood && !af.u_flying(u) && !af.ut_robotic(u) && id != 35 && id != 36) first_en_brood = u;
                    if (!first_en_mc && id != 73 && id != 85 && id != 35 && id != 36) first_en_mc = u;
                    if (!first_en_energy && u->energy.integer_part() > 0) first_en_energy = u;
                }
                if (id == 1 && u->order_type && u->order_type->id == Orders::NukeTrack) {
                    int ncell = px_to_cell(g, u->order_target.pos);
                    spat[21 * GRID_CELLS + ncell] = 1.0f;
                }
            } else if (u->unit_type->flags & unit_type_t::flag_resource) {
                // Visible neutral mineral field or vespene geyser
                if (!(u->sprite->visibility_flags & own_bit)) continue;
                vis_resources.push_back(u);
                float rval = float(u->building.resource.resource_count) / 1500.0f;
                live_res_grid[cell] = std::min(1.0f, live_res_grid[cell] + std::max(0.05f, rval));
                if (id == (int)UnitTypes::Resource_Vespene_Geyser) {
                    posm[4 * GRID_CELLS + cell] = 1;
                    has_geyser = true;
                }
            }
        }
        // Scan active Psionic Storm bullets for spatial hazard channel (spat[21])
        for (bullet_t* b : ptr(g.st->active_bullets)) {
            if (!b || !b->sprite || !b->weapon_type) continue;
            if (b->weapon_type->id == WeaponTypes::Psionic_Storm && (b->sprite->visibility_flags & own_bit)) {
                int bcell = px_to_cell(g, b->sprite->position);
                spat[21 * GRID_CELLS + bcell] = 1.0f;
            }
        }

        // Fallback general depot cells only when no optimal expansion spot is open (Zerg macro-hatch or emergency 0-base rebuild)
        if (!has_build_depot && (race_id == 0 || own_depot_positions.empty() || g.base_spots.empty())) {
            for (int cy = 0; cy < GRID_SIDE; ++cy) {
                int ty0 = (cy * g.map_h) / GRID_SIDE;
                for (int cx = 0; cx < GRID_SIDE; ++cx) {
                    int tx0 = (cx * g.map_w) / GRID_SIDE;
                    int cell = cy * GRID_SIDE + cx;
                    if (spat[4 * GRID_CELLS + cell] <= 0.25f) continue;
                    static constexpr int OFF[6][2] = {{0, 0}, {0, 1}, {-1, 0}, {1, 0}, {0, -1}, {0, 2}};
                    bool dep_ok = false;
                    for (int k = 0; k < 6; ++k) {
                        int tx = tx0 + OFF[k][0];
                        int ty = ty0 + OFF[k][1];
                        if (tx < 0 || ty < 0 || tx + d_pw > g.map_w || ty + d_ph > g.map_h) continue;
                        xy place_px(tx * 32 + depot_ut->placement_size.x / 2, ty * 32 + depot_ut->placement_size.y / 2);
                        if (af.can_place_building(nullptr, owner, depot_ut, place_px, false, false)) {
                            dep_ok = true;
                            break;
                        }
                    }
                    if (dep_ok) {
                        posm[5 * GRID_CELLS + cell] = 1;
                        spat[18 * GRID_CELLS + cell] = 1.0f;
                        has_build_depot = true;
                    }
                }
            }
        }

        // Update fog-of-war remembered live resources (spat ch 3): visible cells show exact remaining resources!
        float unclaimed_res_cells = 0.0f;
        for (int i = 0; i < GRID_CELLS; ++i) {
            if (cell_is_vis[i]) {
                g.remembered_resources[seat][i] = live_res_grid[i];
            }
            float rmem = g.remembered_resources[seat][i];
            spat[3 * GRID_CELLS + i] = rmem;
            if (rmem > 0.05f && spat[4 * GRID_CELLS + i] > 0.25f) {
                int rx = i % GRID_SIDE, ry = i / GRID_SIDE;
                bool has_near_dep = false;
                for (int dy = -3; dy <= 3 && !has_near_dep; ++dy) {
                    int ny = ry + dy;
                    if (ny < 0 || ny >= GRID_SIDE) continue;
                    for (int dx = -3; dx <= 3; ++dx) {
                        int nx = rx + dx;
                        if (nx < 0 || nx >= GRID_SIDE) continue;
                        if (spat[17 * GRID_CELLS + ny * GRID_SIDE + nx] > 0.5f) {
                            has_near_dep = true;
                            break;
                        }
                    }
                }
                if (!has_near_dep) unclaimed_res_cells += 1.0f;
            }
        }

        // Sum visible remaining minerals within 12 tiles of own depots (tells policy immediately when bases run dry!)
        float minerals_near_own_bases = 0.0f;
        for (unit_t* u : vis_resources) {
            int uid = (int)u->unit_type->id;
            if (uid != (int)UnitTypes::Resource_Mineral_Field &&
                uid != (int)UnitTypes::Resource_Mineral_Field_Type_2 &&
                uid != (int)UnitTypes::Resource_Mineral_Field_Type_3) continue;
            for (const xy& dp : own_depot_positions) {
                int64_t dx = u->sprite->position.x - dp.x;
                int64_t dy = u->sprite->position.y - dp.y;
                if (dx * dx + dy * dy <= 384LL * 384LL) {
                    minerals_near_own_bases += float(u->building.resource.resource_count);
                    break;
                }
            }
        }

        // Log-compress unit density spatial channels 8..11 and copy fog-of-war memory channels 15..16
        for (int ch = 8; ch < 12; ++ch) {
            float* p = spat + ch * GRID_CELLS;
            for (int i = 0; i < GRID_CELLS; ++i) {
                if (p[i] > 0.0f) p[i] = std::log1p(p[i]) * 0.5f;
            }
        }
        int last_seen_bldg_cells = 0;
        for (int i = 0; i < GRID_CELLS; ++i) {
            uint8_t ls = g.last_seen_enemy_bldg[seat][i];
            spat[15 * GRID_CELLS + i] = ls ? 1.0f : 0.0f;
            spat[16 * GRID_CELLS + i] = g.fog_staleness[seat][i];
            if (ls) ++last_seen_bldg_cells;
        }

        // Sort buckets deterministically by distance to own start (closest first so own base & nearby battles always fit in MAX_ENT)
        auto by_dist = [&](const unit_t* a, const unit_t* b) {
            int64_t da = int64_t(a->sprite->position.x - g.starts[seat].x) * (a->sprite->position.x - g.starts[seat].x)
                       + int64_t(a->sprite->position.y - g.starts[seat].y) * (a->sprite->position.y - g.starts[seat].y);
            int64_t db = int64_t(b->sprite->position.x - g.starts[seat].x) * (b->sprite->position.x - g.starts[seat].x)
                       + int64_t(b->sprite->position.y - g.starts[seat].y) * (b->sprite->position.y - g.starts[seat].y);
            return da < db;
        };
        // Sort workers idle-first (so idle workers at expansions are never truncated past slot 24), then by distance
        std::sort(own_workers.begin(), own_workers.end(), [&](const unit_t* a, const unit_t* b) {
            bool ia = is_unit_idle(a), ib = is_unit_idle(b);
            if (ia != ib) return ia;
            return by_dist(a, b);
        });
        // Priority retention for casters, transports, detectors, siege/capital units so they are NEVER evicted past COMBAT_CAP!
        constexpr int COMBAT_CAP = (MAX_ENT >= 384) ? 128 : 64;
        auto is_prio_own = [&](const unit_t* u) -> bool {
            int uid = (int)u->unit_type->id;
            if (is_priority_combat_id(uid)) return true;
            if (af.unit_provides_space(u) && !af.loaded_units(u).empty()) return true;
            return false;
        };
        std::vector<unit_t*> prio_cb, reg_cb;
        prio_cb.reserve(own_combat.size());
        reg_cb.reserve(own_combat.size());
        for (unit_t* u : own_combat) {
            if (is_prio_own(u)) prio_cb.push_back(u);
            else reg_cb.push_back(u);
        }
        std::sort(prio_cb.begin(), prio_cb.end(), [&](const unit_t* a, const unit_t* b) { return by_dist(b, a); });
        std::sort(reg_cb.begin(), reg_cb.end(), [&](const unit_t* a, const unit_t* b) { return by_dist(b, a); });
        int prio_keep = std::min((int)prio_cb.size(), COMBAT_CAP / 2);
        int reg_cap = COMBAT_CAP - prio_keep;
        if ((int)reg_cb.size() > reg_cap) {
            int home_keep = reg_cap / 4;
            int front_keep = reg_cap - home_keep;
            std::rotate(reg_cb.begin() + front_keep, reg_cb.end() - home_keep, reg_cb.end());
            reg_cb.resize(reg_cap);
        }
        own_combat.clear();
        for (int k = 0; k < prio_keep; ++k) own_combat.push_back(prio_cb[k]);
        for (unit_t* u : reg_cb) own_combat.push_back(u);

        // Priority retention for enemy casters/transports/detectors/cloaked/siege units (up to 16 slots) + closest enemies
        constexpr int ENEMY_CAP = (MAX_ENT >= 384) ? 80 : 36;
        std::vector<unit_t*> prio_en, reg_en;
        prio_en.reserve(vis_enemies.size());
        reg_en.reserve(vis_enemies.size());
        for (unit_t* u : vis_enemies) {
            int uid = (int)u->unit_type->id;
            bool is_p = is_priority_combat_id(uid) ||
                        ((u->status_flags & (unit_t::status_flag_cloaked | unit_t::status_flag_burrowed)) != 0) ||
                        (u->energy.integer_part() > 0 && !(u->unit_type->flags & unit_type_t::flag_building));
            if (is_p) prio_en.push_back(u);
            else reg_en.push_back(u);
        }
        std::sort(prio_en.begin(), prio_en.end(), by_dist);
        std::sort(reg_en.begin(), reg_en.end(), by_dist);
        int en_prio_keep = std::min((int)prio_en.size(), ENEMY_CAP / 2);
        vis_enemies.clear();
        for (int k = 0; k < en_prio_keep; ++k) vis_enemies.push_back(prio_en[k]);
        for (unit_t* u : reg_en) {
            if ((int)vis_enemies.size() >= ENEMY_CAP) break;
            vis_enemies.push_back(u);
        }
        std::sort(own_gas_bldgs.begin(), own_gas_bldgs.end(), by_dist);
        // Distribute visible resources round-robin across all own bases so 3rd/4th expansions stay selectable!
        if (!own_depot_positions.empty() && vis_resources.size() > 1) {
            std::vector<std::vector<unit_t*>> base_res(own_depot_positions.size());
            std::vector<unit_t*> other_res;
            for (unit_t* u : vis_resources) {
                int best_bi = -1;
                int64_t best_d2 = 448LL * 448LL;
                for (size_t bi = 0; bi < own_depot_positions.size(); ++bi) {
                    int64_t dx = u->sprite->position.x - own_depot_positions[bi].x;
                    int64_t dy = u->sprite->position.y - own_depot_positions[bi].y;
                    int64_t d2 = dx * dx + dy * dy;
                    if (d2 <= best_d2) { best_d2 = d2; best_bi = (int)bi; }
                }
                if (best_bi >= 0) base_res[best_bi].push_back(u);
                else other_res.push_back(u);
            }
            for (auto& br : base_res) std::sort(br.begin(), br.end(), by_dist);
            std::sort(other_res.begin(), other_res.end(), by_dist);
            vis_resources.clear();
            bool any_added = true;
            for (size_t round = 0; any_added; ++round) {
                any_added = false;
                for (const auto& br : base_res) {
                    if (round < br.size()) {
                        vis_resources.push_back(br[round]);
                        any_added = true;
                    }
                }
            }
            for (unit_t* u : other_res) vis_resources.push_back(u);
        } else {
            std::sort(vis_resources.begin(), vis_resources.end(), by_dist);
        }
        std::sort(own_bldgs.begin(), own_bldgs.end(), by_dist);

        // Pack up to MAX_ENT entities with balanced quotas (workers, combat, enemies, resources, buildings)
        int n_ent = 0;
        auto push_ent = [&](unit_t* u, int rel_owner) {
            if (n_ent >= MAX_ENT) return;
            g.ent_ptrs[seat][n_ent] = u;
            emask[n_ent] = 1;
            int id = (int)u->unit_type->id;
            bool comp = (u->status_flags & unit_t::status_flag_completed) != 0;
            bool is_wk = is_worker_id(id);
            bool is_bl = (u->unit_type->flags & unit_type_t::flag_building) != 0;
            bool is_mineral = (id == (int)UnitTypes::Resource_Mineral_Field ||
                               id == (int)UnitTypes::Resource_Mineral_Field_Type_2 ||
                               id == (int)UnitTypes::Resource_Mineral_Field_Type_3);
            bool is_res = is_mineral || (rel_owner == 0 && comp && is_gas_bldg_id(id));
            bool is_burrowed = (u->status_flags & unit_t::status_flag_burrowed) != 0;
            bool is_egg = (id == 35 || id == 36 || id == 59 || id == 97);
            bool can_move = (u->unit_type->flags & unit_type_t::flag_can_move) != 0 && !is_bl && !is_egg && !is_burrowed;

            bool busy_builder = (rel_owner == 0 && is_wk && is_worker_busy_building(u));
            bool can_attack = (af.unit_or_subunit_ground_weapon(u) != nullptr ||
                               af.unit_or_subunit_air_weapon(u) != nullptr ||
                               id == 72 || id == 83) &&
                              !(id == 103 && !is_burrowed);
            if (rel_owner == 0) {
                if (is_wk && comp && !is_burrowed && !busy_builder && (idle_workers == 0 || is_unit_idle(u))) wmask[n_ent] = 1;
                if (can_move && comp && !busy_builder) mmask[n_ent] = 1;
                if (can_move && comp && !is_wk && can_attack) cmask[n_ent] = 1;
            } else if (rel_owner == 1) {
                nmask[n_ent] = 1;
            }
            if (is_res) rmask[n_ent] = 1;

            float* f = ents + n_ent * ENT_DIM;
            f[0] = (rel_owner == 0) ? 1.0f : 0.0f;
            f[1] = (rel_owner == 1) ? 1.0f : 0.0f;
            f[2] = (rel_owner == 2) ? 1.0f : 0.0f;
            f[3] = float(id) / 228.0f;
            f[4] = float(u->sprite->position.x) / float(std::max(1, g.map_w * 32));
            f[5] = float(u->sprite->position.y) / float(std::max(1, g.map_h * 32));
            float dx = float(u->sprite->position.x - g.starts[seat].x) / float(std::max(1, g.map_w * 32));
            float dy = float(u->sprite->position.y - g.starts[seat].y) / float(std::max(1, g.map_h * 32));
            f[6] = dx;
            f[7] = dy;
            if (is_mineral || id == (int)UnitTypes::Resource_Vespene_Geyser || is_gas_bldg_id(id)) {
                float rscale = is_mineral ? 1500.0f : 5000.0f;
                f[8] = std::clamp(float(u->building.resource.resource_count) / rscale, 0.0f, 1.0f);
            } else {
                float max_hp = std::max(1.0f, float(u->unit_type->hitpoints.integer_part()));
                f[8] = std::clamp(float(u->hp.integer_part()) / max_hp, 0.0f, 1.0f);
            }
            float max_sh = u->unit_type->has_shield ? std::max(1.0f, float(u->unit_type->shield_points)) : 1.0f;
            f[9] = u->unit_type->has_shield ? std::clamp(float(u->shield_points.integer_part()) / max_sh, 0.0f, 1.0f) : 0.0f;
            f[10] = std::clamp(float(u->energy.integer_part()) / 200.0f, 0.0f, 1.0f);
            f[11] = comp ? 1.0f : 0.0f;
            f[12] = is_unit_idle(u) ? 1.0f : 0.0f;
            f[13] = is_wk ? 1.0f : 0.0f;
            f[14] = (can_move && !is_wk && id != 42) ? 1.0f : 0.0f;
            f[15] = is_bl ? 1.0f : 0.0f;
            f[16] = (u->carrying_flags != 0) ? 1.0f : 0.0f;
            f[17] = (u->ground_weapon_cooldown > 0 || u->air_weapon_cooldown > 0) ? 1.0f : 0.0f;
            f[18] = (u->unit_type->flags & unit_type_t::flag_flyer) ? 1.0f : 0.0f;
            f[19] = std::log1p(unit_material_value(u->unit_type)) * 0.15f;
            // v3 entity categorical & builder metadata (indices 20..23; v1/v2 slice [:20])
            f[20] = float(classify_order_cat(u));
            int wbi = (rel_owner == 0 && is_wk) ? worker_inflight_build_idx(u) : -1;
            f[21] = (wbi >= 0) ? 1.0f : 0.0f;
            f[22] = float(wbi >= 0 ? (wbi + 1) : 0);
            f[23] = float(std::clamp(id, 0, 231));
            // v9 full Brood War unit state features (indices 24..35 — strictly appended!)
            f[24] = (u->status_flags & unit_t::status_flag_cloaked) ? 1.0f : 0.0f;
            f[25] = is_burrowed ? 1.0f : 0.0f;
            uint8_t det_bit = (rel_owner == 0) ? uint8_t(1u << opp_owner) : own_bit;
            f[26] = (u->detected_flags & det_bit) ? 1.0f : 0.0f;
            f[27] = (u->status_flags & unit_t::status_flag_hallucination) ? 1.0f : 0.0f;
            float cargo_f = 0.0f;
            if (u->unit_type->space_provided > 0) {
                int used_sp = 0;
                for (const unit_t* lu : af.loaded_units(u)) {
                    used_sp += lu->unit_type ? (int)lu->unit_type->space_required : 1;
                }
                cargo_f = std::clamp(float(used_sp) / float(u->unit_type->space_provided), 0.0f, 1.0f);
            }
            f[28] = cargo_f;
            float ammo_f = 0.0f;
            if (id == 2) ammo_f = std::clamp(float(af.unit_spider_mine_count(u)) / 3.0f, 0.0f, 1.0f);
            else if (id == 83) ammo_f = std::clamp(float(u->reaver.inside_count) / 10.0f, 0.0f, 1.0f);
            else if (id == 72) ammo_f = std::clamp(float(u->carrier.inside_count + u->carrier.outside_count) / 8.0f, 0.0f, 1.0f);
            else if (id == 108) ammo_f = u->building.silo.ready ? 1.0f : (u->building.silo.nuke ? 0.5f : 0.0f);
            f[29] = ammo_f;
            f[30] = (u->stim_timer > 0 ? 0.5f : 0.0f) + (u->defensive_matrix_hp > 0_fp8 ? 0.5f : 0.0f);
            f[31] = (u->lockdown_timer > 0 || u->stasis_timer > 0 || u->maelstrom_timer > 0) ? 1.0f : 0.0f;
            f[32] = (u->plague_timer > 0 || u->irradiate_timer > 0 || u->ensnare_timer > 0 ||
                     u->blinded_by != 0 || u->parasite_flags != 0 || u->acid_spore_count > 0) ? 1.0f : 0.0f;
            f[33] = (is_bl && af.u_flying(u)) ? 1.0f : 0.0f;
            float bbusy = 0.0f;
            if (is_bl) {
                bbusy = std::clamp(float(u->build_queue.size()) / 5.0f + ((af.unit_is_researching(u) || af.unit_is_upgrading(u)) ? 0.5f : 0.0f), 0.0f, 1.0f);
            }
            f[34] = bbusy;
            f[35] = (is_bl && (u->building.addon != nullptr || (id == 134 && u->building.nydus.exit != nullptr))) ? 1.0f : 0.0f;
            ++n_ent;
        };

        auto push_up_to = [&](const std::vector<unit_t*>& v, int rel, int cap) {
            int k = 0;
            for (unit_t* u : v) {
                if (k >= cap || n_ent >= MAX_ENT) break;
                push_ent(u, rel);
                ++k;
            }
        };
        if constexpr (MAX_ENT >= 384) {
            push_up_to(own_workers, 0, 80);
            push_up_to(own_combat, 0, 128);
            push_up_to(vis_enemies, 1, 80);
            push_up_to(own_gas_bldgs, 0, 12);
            push_up_to(vis_resources, 2, 32);
        } else {
            push_up_to(own_workers, 0, 44);
            push_up_to(own_combat, 0, 64);
            push_up_to(vis_enemies, 1, 36);
            push_up_to(own_gas_bldgs, 0, 8);
            push_up_to(vis_resources, 2, 18);
        }
        push_up_to(own_bldgs, 0, MAX_ENT - n_ent);
        g.ent_count[seat] = n_ent;

        // Populate exact legality masks for ACT & ARG
        amask[ACT_NOOP] = 1;

        bool any_wk = false, any_mob = false, any_cb = false, any_res = false, any_en = false;
        for (int i = 0; i < n_ent; ++i) {
            if (wmask[i]) any_wk = true;
            if (mmask[i]) any_mob = true;
            if (cmask[i]) any_cb = true;
            if (rmask[i]) any_res = true;
            if (nmask[i]) any_en = true;
        }
        if (!any_wk && idle_workers > 0) {
            for (int i = 0; i < n_ent; ++i) {
                unit_t* u = g.ent_ptrs[seat][i];
                if (u && u->owner == owner && is_worker_id((int)u->unit_type->id) &&
                    (u->status_flags & unit_t::status_flag_completed) && !is_worker_busy_building(u)) {
                    wmask[i] = 1;
                    any_wk = true;
                }
            }
        }
        // ACT_GATHER 0-idle gate: only legal when idle workers exist, an own gas building needs workers (<3),
        // or an expansion depot with nearby minerals has <6 local mineral workers.
        bool need_gather = (idle_workers > 0);
        if (!need_gather && !own_gas_bldgs.empty()) {
            for (unit_t* gb : own_gas_bldgs) {
                int gas_on = 0;
                for (unit_t* wu : own_workers) {
                    if (!wu->order_type) continue;
                    auto oid = wu->order_type->id;
                    if (oid == Orders::MoveToGas || oid == Orders::WaitForGas || oid == Orders::HarvestGas || oid == Orders::ReturnGas) {
                        int64_t dx = wu->sprite->position.x - gb->sprite->position.x;
                        int64_t dy = wu->sprite->position.y - gb->sprite->position.y;
                        if (wu->order_target.unit == gb || dx * dx + dy * dy <= 224LL * 224LL) ++gas_on;
                    }
                }
                if (gas_on < 3) { need_gather = true; break; }
            }
        }
        if (!need_gather && own_depot_positions.size() >= 2 && own_workers.size() >= 8) {
            for (const xy& dp : own_depot_positions) {
                bool has_local_min = false;
                for (unit_t* ru : vis_resources) {
                    int ruid = (int)ru->unit_type->id;
                    if (ruid != (int)UnitTypes::Resource_Mineral_Field &&
                        ruid != (int)UnitTypes::Resource_Mineral_Field_Type_2 &&
                        ruid != (int)UnitTypes::Resource_Mineral_Field_Type_3) continue;
                    int64_t dx = ru->sprite->position.x - dp.x;
                    int64_t dy = ru->sprite->position.y - dp.y;
                    if (dx * dx + dy * dy <= 384LL * 384LL) { has_local_min = true; break; }
                }
                if (!has_local_min) continue;
                int local_min_wk = 0;
                for (unit_t* wu : own_workers) {
                    if (!wu->order_type) continue;
                    auto oid = wu->order_type->id;
                    if (oid == Orders::MoveToMinerals || oid == Orders::WaitForMinerals || oid == Orders::MiningMinerals || oid == Orders::ReturnMinerals) {
                        int64_t dx = wu->sprite->position.x - dp.x;
                        int64_t dy = wu->sprite->position.y - dp.y;
                        if (dx * dx + dy * dy <= 384LL * 384LL) ++local_min_wk;
                    }
                }
                if (local_min_wk < 6) { need_gather = true; break; }
            }
        }
        if (any_wk && any_res && need_gather) amask[ACT_GATHER] = 1;

        float sup_u = float(g.st->supply_used[owner][race_id].raw_value) * 0.5f;
        float sup_a = std::min(200.0f, float(g.st->supply_available[owner][race_id].raw_value) * 0.5f);
        int num_bases = std::max(1, (int)own_depot_positions.size());
        int max_workers = std::min(70, 24 * num_bases);
        int tot_workers = (int)own_workers.size() + queued_workers;

        // Row 0: TRAIN (with worker & Observer saturation caps)
        for (int ti = 0; ti < N_TRAIN; ++ti) {
            if (!g.train_producer[seat][ti]) continue;
            if ((ti == 0 || ti == 12 || ti == 24) && tot_workers >= max_workers) continue;
            if (ti == 19 && (observer_cnt + queued_observers) >= 4) continue;
            argm[0 * ARG_DIM + ti] = 1;
            amask[ACT_TRAIN] = 1;
        }
        // Row 1: BUILD (race-filtered + hygiene caps; indices 37..38 are Protoss T3 Fleet Beacon & Arbiter Tribunal)
        if (any_free_worker) {
            const order_type_t* bo = build_order_for_race(af, race_id);
            auto check_build_idx = [&](int bi) {
                const unit_type_t* ut = af.get_unit_type((UnitTypes)BUILD_VOCAB[bi]);
                if (cur_min < ut->mineral_cost || cur_gas < ut->gas_cost) return;
                int tot_b = (int)std::lround(completed_build_counts[bi] + pending_build_counts[bi]);
                // Unique tech buildings: max 1 active+pending
                if (bi == 4 || bi == 11 || bi == 18 || bi == 21 || bi == 22 || bi == 23 || bi == 24 ||
                    bi == 28 || bi == 30 || bi == 32 || bi == 33 || bi == 34 || bi == 35 || bi == 37 || bi == 38) {
                    if (tot_b >= 1) return;
                }
                // Upgrade / support buildings (incl. Nydus Canal): max 2 active+pending
                if (bi == 5 || bi == 6 || bi == 9 || bi == 16 || bi == 19 || bi == 29 || bi == 36) {
                    if (tot_b >= 2) return;
                }
                // Early gas guard: require >= 8 workers before building gas
                if (bi == 2 || bi == 14 || bi == 27) {
                    if ((int)own_workers.size() < 8) return;
                }
                // Supply cap: Depot/Pylon only when headroom (incl. pending) <= 12 & supply < 200 (or Pylon needs powered space)
                if (bi == 1) {
                    float pend_sup = 8.0f * pending_build_counts[1];
                    if (sup_a >= 199.5f || (sup_a + pend_sup - sup_u) > 12.0f) return;
                } else if (bi == 13) {
                    float pend_sup = 8.0f * pending_build_counts[13];
                    bool need_sup = (sup_a < 199.5f && (sup_a + pend_sup - sup_u) <= 12.0f);
                    if (!need_sup && powered_cells_cnt >= 4) return;
                }
                // Static defense cap: <= 2 * max(1, num_bases) (and Creep Colony requires Pool or >= 8 workers)
                if (bi == 7 || bi == 17) {
                    if (tot_b >= 2 * num_bases) return;
                } else if (bi == 31) {
                    if (tot_b + zerg_morphed_def_cnt >= 2 * num_bases) return;
                    if ((completed_build_counts[28] + pending_build_counts[28]) < 1.0f && (int)own_workers.size() < 8) return;
                }
                if (!af.unit_build_order_valid(any_free_worker, bo, ut, owner)) return;
                bool pos_ok = false;
                if (is_gas_bldg_id((int)ut->id)) pos_ok = has_geyser;
                else if (is_depot_id((int)ut->id)) pos_ok = has_build_depot;
                else if (ut->flags & unit_type_t::flag_requires_psionic_matrix) pos_ok = has_build_pylon;
                else if (ut->flags & unit_type_t::flag_requires_creep) pos_ok = has_build_creep;
                else pos_ok = has_build_std;
                if (pos_ok) {
                    argm[1 * ARG_DIM + bi] = 1;
                    amask[ACT_BUILD] = 1;
                }
            };
            if (race_id == 1) {
                for (int bi = 0; bi < 12; ++bi) check_build_idx(bi);
            } else if (race_id == 2) {
                for (int bi = 12; bi < 26; ++bi) check_build_idx(bi);
                check_build_idx(37);
                check_build_idx(38);
            } else {
                for (int bi = 26; bi <= 36; ++bi) check_build_idx(bi);  // full Zerg incl. Nydus Canal (idx 36)!
            }
        }
        // Row 2: MORPH_ADDON (slots 0..10, incl. Nuclear Silo)
        for (int mi = 0; mi < N_ADDON_MORPH; ++mi) {
            if (ADDON_MORPH_RACE[mi] != race_id) continue;
            if (g.morph_producer[seat][mi]) {
                argm[2 * ARG_DIM + mi] = 1;
                amask[ACT_MORPH_ADDON] = 1;
            }
        }
        // Row 3: RESEARCH_UPG (all 25 techs [0..24] + all 50 upgrades [25..74])
        for (int ri = 0; ri < N_TECH; ++ri) {
            if (TECH_RACE[ri] != race_id) continue;
            if (g.res_producer[seat][ri]) {
                argm[3 * ARG_DIM + ri] = 1;
                amask[ACT_RESEARCH_UPG] = 1;
            }
        }
        for (int ui = 0; ui < N_UPG; ++ui) {
            if (UPG_RACE[ui] != race_id) continue;
            int slot = N_TECH + ui;
            if (g.res_producer[seat][slot]) {
                argm[3 * ARG_DIM + slot] = 1;
                amask[ACT_RESEARCH_UPG] = 1;
            }
        }

        if (any_mob) {
            amask[ACT_MOVE] = 1;
            amask[ACT_ATTACK_MOVE] = 1;
            if (any_en) amask[ACT_ATTACK_UNIT] = 1;
        }
        // Row 4: Complete ACT_ABILITY legality (all 51 abilities — unit-targeted require BOTH valid caster & target!)
        {
            if (ht_count < 2) g.ability_unit[seat][AB_MORPH_ARCHON] = nullptr;
            if (dt_count < 2) g.ability_unit[seat][AB_MORPH_DARK_ARCHON] = nullptr;
            if (!has_ready_nuke) g.ability_unit[seat][AB_NUKE_STRIKE] = nullptr;
            if (!has_build_std) g.ability_unit[seat][AB_LAND] = nullptr;
            if (!has_build_creep) g.ability_unit[seat][AB_NYDUS_EXIT] = nullptr;

            // Match open transports / bunkers against NEAREST own loadable units (prefer flying transports over bunkers!)
            if (!open_transports.empty()) {
                std::stable_sort(open_transports.begin(), open_transports.end(), [](const unit_t* a, const unit_t* b) {
                    return ((int)a->unit_type->id != 125) && ((int)b->unit_type->id == 125);
                });
                for (unit_t* tr : open_transports) {
                    unit_t* loadable = nullptr;
                    int64_t best_d2 = 1LL << 60;
                    xy tpos = tr->sprite->position;
                    for (unit_t* cu : own_combat) {
                        if (cu != tr && af.unit_can_load_target(tr, cu)) {
                            int64_t dx = cu->sprite->position.x - tpos.x;
                            int64_t dy = cu->sprite->position.y - tpos.y;
                            int64_t d2 = dx * dx + dy * dy;
                            if (d2 < best_d2) { best_d2 = d2; loadable = cu; }
                        }
                    }
                    if (!loadable) {
                        for (unit_t* wu : own_workers) {
                            if (wu != tr && !is_worker_busy_building(wu) && af.unit_can_load_target(tr, wu)) {
                                int64_t dx = wu->sprite->position.x - tpos.x;
                                int64_t dy = wu->sprite->position.y - tpos.y;
                                int64_t d2 = dx * dx + dy * dy;
                                if (d2 < best_d2) { best_d2 = d2; loadable = wu; }
                            }
                        }
                    }
                    if (loadable) {
                        g.ability_unit[seat][AB_LOAD] = tr;
                        g.ability_target[seat][AB_LOAD] = loadable;
                        break;
                    }
                }
            }
            if (first_linked_nydus && first_own_ground) {
                g.ability_unit[seat][AB_ENTER_NYDUS] = first_own_ground;
                g.ability_target[seat][AB_ENTER_NYDUS] = first_linked_nydus;
            }
            // AB_FOLLOW needs a distinct second own non-building unit to follow
            unit_t* follow_tgt = nullptr;
            if (g.ability_unit[seat][AB_FOLLOW]) {
                for (unit_t* cu : own_combat) {
                    if (cu != g.ability_unit[seat][AB_FOLLOW] && (cu->status_flags & unit_t::status_flag_completed)) {
                        follow_tgt = cu; break;
                    }
                }
                if (!follow_tgt) {
                    for (unit_t* wu : own_workers) {
                        if (wu != g.ability_unit[seat][AB_FOLLOW] && (wu->status_flags & unit_t::status_flag_completed)) {
                            follow_tgt = wu; break;
                        }
                    }
                }
            }
            unit_t* rally_tgt = !vis_resources.empty() ? vis_resources[0] : first_own_non_bldg;
            g.ability_target[seat][AB_REPAIR] = first_damaged_mech;
            g.ability_target[seat][AB_RECHARGE_SHIELDS] = first_damaged_shield;
            g.ability_target[seat][AB_CONSUME] = first_own_consumable;
            g.ability_target[seat][AB_DEFENSIVE_MATRIX] = first_own_non_bldg;
            g.ability_target[seat][AB_RESTORATION] = first_own_debuffed;
            g.ability_target[seat][AB_HALLUCINATION] = first_own_halluc;
            g.ability_target[seat][AB_FOLLOW] = follow_tgt;
            g.ability_target[seat][AB_RALLY_UNIT] = rally_tgt;
            g.ability_target[seat][AB_IRRADIATE] = first_en_org;
            g.ability_target[seat][AB_LOCKDOWN] = first_en_mech;
            g.ability_target[seat][AB_YAMATO] = first_en_any;
            g.ability_target[seat][AB_BROODLING] = first_en_brood;
            g.ability_target[seat][AB_PARASITE] = first_en_non_bldg;
            g.ability_target[seat][AB_INFEST_CC] = first_en_infest;
            g.ability_target[seat][AB_FEEDBACK] = first_en_energy;
            g.ability_target[seat][AB_MIND_CONTROL] = first_en_mc;
            g.ability_target[seat][AB_OPTICAL_FLARE] = first_en_non_bldg;

            bool any_ab = false;
            for (int ab = 0; ab < N_ABILITY; ++ab) {
                if (!g.ability_unit[seat][ab]) continue;
                if (is_toggle_ability(ab) && g.st->current_frame < g.ability_toggle_cd_until[seat]) continue;
                if ((ab == AB_RALLY_POS || ab == AB_RALLY_UNIT) && g.st->current_frame < g.ability_rally_cd_until[seat]) continue;
                if ((ab == AB_HOLD || ab == AB_STOP) && g.st->current_frame < g.ability_stance_cd_until[seat]) continue;
                if (ab == AB_LAND && g.st->current_frame < g.ability_land_cd_until[seat]) continue;
                if (is_cancel_ability(ab) && g.st->current_frame < g.ability_cancel_cd_until[seat]) continue;
                if (ab == AB_REPAIR && g.st->current_frame < g.ability_repair_cd_until[seat]) continue;
                if ((is_own_tgt_ability(ab) || is_enemy_tgt_ability(ab)) && !g.ability_target[seat][ab]) continue;
                argm[4 * ARG_DIM + ab] = 1;
                any_ab = true;
            }
            if (any_ab) amask[ACT_ABILITY] = 1;
        }

        // Pack globals[0..95]
        glob[0] = std::log1p(std::max(0.0f, float(g.st->current_minerals[owner]))) * 0.15f;
        glob[1] = std::log1p(std::max(0.0f, float(g.st->current_gas[owner]))) * 0.15f;
        glob[2] = std::log1p(std::max(0.0f, float(g.st->total_minerals_gathered[owner]))) * 0.12f;
        glob[3] = std::log1p(std::max(0.0f, float(g.st->total_gas_gathered[owner]))) * 0.12f;
        glob[4] = sup_u / 200.0f;
        glob[5] = sup_a / 200.0f;
        glob[6] = std::clamp((sup_a - sup_u) / 16.0f, -1.0f, 2.0f);
        glob[7] = (sup_a < 199.5f && sup_u >= sup_a) ? 1.0f : 0.0f;
        glob[8] = float(g.st->current_frame) / float(std::max(1, 43200));
        glob[9 + race_id] = 1.0f;
        glob[12 + opp_race] = 1.0f;
        glob[15] = float(g.starts[seat].x) / float(std::max(1, g.map_w * 32));
        glob[16] = float(g.starts[seat].y) / float(std::max(1, g.map_h * 32));
        glob[17] = float(own_workers.size()) / 50.0f;
        glob[18] = float(idle_workers) / 10.0f;
        glob[19] = float(min_gatherers) / 40.0f;
        glob[20] = float(gas_gatherers) / 12.0f;
        glob[21] = std::log1p(float(own_combat.size())) * 0.25f;
        glob[22] = std::log1p(own_combat_val) * 0.12f;
        glob[23] = std::log1p(float(own_bldgs.size())) * 0.25f;
        glob[24] = std::log1p(float(vis_enemy_combat)) * 0.25f;
        glob[25] = std::log1p(float(vis_enemy_bldgs)) * 0.25f;
        for (int a = 0; a < NUM_ACTS; ++a) glob[26 + a] = amask[a] ? 1.0f : 0.0f;
        for (int k = 0; k < 56; ++k) {
            glob[40 + k] = std::log1p(type_counts[k]) * 0.35f;
        }
        // v3 globals[96..191] (v1/v2 slice [:96] for exact backward compatibility)
        // [96..134]: in-flight + under-construction counts per BUILD_VOCAB[0..38]
        for (int bi = 0; bi < N_BUILD; ++bi) {
            glob[96 + bi] = std::log1p(pending_build_counts[bi]) * 0.5f;
        }
        // [135..146]: core 12 tech status (1.0=done, 0.5=researching, 0.0=none; keeps GLOB_DIM=276 exact!)
        for (int ri = 0; ri < 12; ++ri) {
            auto tt = (TechTypes)TECH_VOCAB[ri];
            glob[135 + ri] = g.st->tech_researched[owner][tt] ? 1.0f : (g.st->tech_researching[owner][tt] ? 0.5f : 0.0f);
        }
        // [147..170]: core 24 upgrade level/3 + 0.15 if currently upgrading
        for (int ui = 0; ui < 24; ++ui) {
            auto ut = (UpgradeTypes)UPG_VOCAB[ui];
            float lv = float(g.st->upgrade_levels[owner][ut]) / 3.0f;
            if (g.st->upgrade_upgrading[owner][ut]) lv += 0.15f;
            glob[147 + ui] = std::min(1.0f, lv);
        }
        // [171..174]: recent 4 action IDs (0..10); [175..178]: recent 4 arg IDs (0..48)
        for (int k = 0; k < HIST_LEN; ++k) {
            glob[171 + k] = float(g.hist_act[seat][k]);
            glob[175 + k] = float(g.hist_arg[seat][k]);
        }
        // [179..183]: macro/fog summary counters
        glob[179] = std::log1p(float(in_flight_builders)) * 0.5f;
        glob[180] = std::log1p(float(under_constr_bldgs)) * 0.5f;
        glob[181] = float(vis_cells_cnt) / float(GRID_CELLS);
        glob[182] = float(exp_cells_cnt) / float(GRID_CELLS);
        glob[183] = std::log1p(float(last_seen_bldg_cells)) * 0.35f;
        // v4 globals[192..271] (v1/v2 slice [:96], v3 slices [:192] for exact backward compat)
        // [192..230]: completed building counts per BUILD_VOCAB[0..38] (zero omitted buildings!)
        // [231..269]: binary has_any (completed + pending > 0) per BUILD_VOCAB[0..38]
        for (int bi = 0; bi < N_BUILD; ++bi) {
            glob[192 + bi] = std::log1p(completed_build_counts[bi]) * 0.5f;
            glob[231 + bi] = (completed_build_counts[bi] + pending_build_counts[bi] > 0.0f) ? 1.0f : 0.0f;
        }
        // [270..271]: live mineral economy health (local minerals near own bases & explored unclaimed mineral cells)
        glob[270] = std::log1p(minerals_near_own_bases) * 0.1f;
        glob[271] = std::min(2.0f, unclaimed_res_cells / 16.0f);
        // v5 globals[272..275]: deterministic step counter (for Slow Memory slot cadence) + phase + cadence scale
        int step_cnt = g.st->current_frame / std::max(1, 24);
        glob[272] = float(step_cnt % 1024);
        float phase = 6.2831853f * float(g.st->current_frame) / 43200.0f;
        glob[273] = std::sin(phase);
        glob[274] = std::cos(phase);
        glob[275] = float(24) / 24.0f;
        // v9 globals[276..314]: remaining 13 techs (TECH_VOCAB[12..24]) + remaining 26 upgrades (UPG_VOCAB[24..49])!
        for (int ri = 12; ri < N_TECH; ++ri) {
            auto tt = (TechTypes)TECH_VOCAB[ri];
            glob[276 + (ri - 12)] = g.st->tech_researched[owner][tt] ? 1.0f : (g.st->tech_researching[owner][tt] ? 0.5f : 0.0f);
        }
        for (int ui = 24; ui < N_UPG; ++ui) {
            auto ut = (UpgradeTypes)UPG_VOCAB[ui];
            float lv = float(g.st->upgrade_levels[owner][ut]) / 3.0f;
            if (g.st->upgrade_upgrading[owner][ut]) lv += 0.15f;
            glob[289 + (ui - 24)] = std::min(1.0f, lv);
        }

    }

    bool step_action(int seat, int act, int arg, int u_idx, int t_idx, int p_idx, int grp) {
        if (!ready_ || seat < 0 || seat > 1) return false;
        NovaActionFunctions af(*inst_.st, *inst_.ast, inst_.slots[0], inst_.slots[1]);
        int32_t row[6] = {act, arg, u_idx, t_idx, p_idx, grp};
        return apply_action(inst_, af, seat, row);
    }

    const char* hud_info() {
        if (!ready_ || !inst_.st) return "";
        hud_buf_.clear();
        for (int s = 0; s < 2; ++s) {
            int owner = inst_.slots[s];
            int r = inst_.races[s];
            int mins = inst_.st->current_minerals[owner];
            int gas = inst_.st->current_gas[owner];
            int sup_u = (int)(inst_.st->supply_used[owner][r].raw_value / 2);
            int sup_a = std::min(200, (int)(inst_.st->supply_available[owner][r].raw_value / 2));
            int workers = 0, army = 0, bldgs = 0;
            for (unit_t* u : ptr(inst_.st->player_units[owner])) {
                if (!u || !u->unit_type || !u->sprite) continue;
                int id = (int)u->unit_type->id;
                if (u->unit_type->flags & unit_type_t::flag_building) ++bldgs;
                else if (is_worker_id(id)) ++workers;
                else if (id != 35 && id != 36 && id != 42 && id != 59 && id != 62 && id != 97) ++army;
            }
            if (s > 0) hud_buf_ += "\n";
            hud_buf_ += std::to_string(owner) + "\t" + std::to_string(r) + "\t" +
                        std::to_string(mins) + "\t" + std::to_string(gas) + "\t" +
                        std::to_string(sup_u) + "\t" + std::to_string(sup_a) + "\t" +
                        std::to_string(workers) + "\t" + std::to_string(army) + "\t" +
                        std::to_string(bldgs);
        }
        return hud_buf_.c_str();
    }
};

}  // namespace nova_web
