// Pure-BWAPI 4.4.0 Nova v9 AIModule (zero OpenBW dependency, Windows win32 & Linux).
#pragma once

#include "nova_ort.h"
#include "nova_v9_tables.h"

#include <BWAPI.h>

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nova_bot {

class NovaAIModule final : public BWAPI::AIModule {
public:
    explicit NovaAIModule(
        std::string module_dir = "",
        std::string model_override = "",
        std::string ort_override = "",
        uint32_t seed = 0,
        float temperature = 1.0f
    );
    ~NovaAIModule() override = default;

    void onStart() override;
    void onEnd(bool isWinner) override;
    void onFrame() override;
    void onUnitDiscover(BWAPI::Unit unit) override;

    int steps_taken() const { return steps_taken_; }
    int acts_ok() const { return acts_ok_; }
    int acts_non_noop() const { return acts_non_noop_; }
    float last_v_win() const { return last_v_win_; }
    bool ort_ready() const { return ort_.ready(); }
    const std::string& init_error() const { return init_error_; }
    const NovaObs& last_obs() const { return obs_; }
    int step_frames() const { return step_frames_; }
    void set_step_frames(int sf) { step_frames_ = (sf >= 1) ? sf : STEP_FRAMES; }

    // Offline BC / replay conversion helpers (zero ORT dependency)
    void bc_init_no_ort(int step_frames);
    void bc_pack_obs();
    void bc_push_history(int act, int arg);
    int bc_ent_count() const { return ent_count_; }
    BWAPI::Unit bc_ent_ptr(int idx) const { return (idx >= 0 && idx < ent_count_) ? ent_ptrs_[idx] : nullptr; }
    int bc_find_ent_by_id(int bwapi_unit_id) const;
    int bc_px_to_cell(BWAPI::Position pos) const { return px_to_cell(pos); }
    int bc_race_id() const { return race_id_; }

private:
    struct BaseSpot {
        int tx = 0;
        int ty = 0;
        int cell = 0;
        BWAPI::Position center_px{0, 0};
    };

    BWAPI::Position cell_to_center_px(int cell) const;
    int px_to_cell(BWAPI::Position pos) const;
    void build_static_grid();
    bool find_legal_build_tile_in_cell(BWAPI::Unit builder, BWAPI::UnitType ut, int cell, BWAPI::TilePosition& out_tp) const;
    void collect_unit_groups(
        BWAPI::Unit anchor,
        int group_mode,
        bool worker_only,
        std::vector<std::vector<BWAPI::Unit>>& out_chunks,
        bool combat_only = false,
        bool same_type_only = false
    ) const;
    void pack_obs();
    bool execute_action(const int32_t act_row[6]);

    std::string module_dir_;
    std::string model_override_;
    std::string ort_override_;
    uint32_t seed_ = 0;
    float temperature_ = 1.0f;

    NovaOrtRunner ort_;
    NovaObs obs_;
    std::string init_error_;

    int map_w_ = 128;
    int map_h_ = 128;
    int race_id_ = 1;
    int opp_race_ = -1;
    BWAPI::Position own_start_{0, 0};
    std::vector<BWAPI::Position> other_starts_;
    std::array<float, 4 * GRID_CELLS> static_grid_{};
    std::vector<BaseSpot> base_spots_;

    std::array<uint8_t, GRID_CELLS> last_seen_enemy_bldg_{};
    std::array<float, GRID_CELLS> fog_staleness_{};
    std::array<float, GRID_CELLS> remembered_resources_{};
    std::array<int, HIST_LEN> hist_act_{};
    std::array<int, HIST_LEN> hist_arg_{};

    std::array<BWAPI::Unit, MAX_ENT> ent_ptrs_{};
    int ent_count_ = 0;
    std::array<BWAPI::Unit, N_TRAIN> train_producer_{};
    std::array<BWAPI::Unit, N_ADDON_MORPH> morph_producer_{};
    std::array<BWAPI::Unit, N_TECH + N_UPG> res_producer_{};
    std::array<BWAPI::Unit, N_ABILITY> ability_unit_{};
    std::array<BWAPI::Unit, N_ABILITY> ability_target_{};
    BWAPI::Unit ability_ht2_ = nullptr;
    BWAPI::Unit ability_dt2_ = nullptr;

    int ability_toggle_cd_until_ = 0;
    int ability_rally_cd_until_ = 0;
    int ability_stance_cd_until_ = 0;
    int ability_land_cd_until_ = 0;
    int ability_cancel_cd_until_ = 0;
    int ability_transport_cd_until_ = 0;
    int ability_repair_cd_until_ = 0;
    std::unordered_map<int, int> unit_toggle_cd_;

    int step_frames_ = STEP_FRAMES;
    int next_step_frame_ = 2;
    int steps_taken_ = 0;
    int acts_ok_ = 0;
    int acts_non_noop_ = 0;
    float last_v_win_ = 0.0f;
};

}  // namespace nova_bot
