// Pure-BWAPI 4.4.0 Nova v9 AIModule implementation.
// Matches Nova v9 training observations, legality masks, and action semantics
// using strictly legal BWAPI 4.4.0 calls (zero OpenBW internals, zero cheats).

#include "NovaBot.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <utility>

namespace nova_bot {

namespace {

bool file_exists(const std::string& p) {
    if (p.empty()) return false;
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    char last = dir.back();
    if (last == '/' || last == '\\') return dir + name;
#ifdef _WIN32
    return dir + "\\" + name;
#else
    return dir + "/" + name;
#endif
}

std::string find_first_existing(const std::vector<std::string>& candidates) {
    for (const auto& c : candidates) {
        if (file_exists(c)) return c;
    }
    return {};
}

bool unit_can_load_target_bw(BWAPI::Unit tr, BWAPI::Unit tgt) {
    if (!tr || !tgt || !tr->exists() || !tgt->exists() || tr == tgt) return false;
    if (!tr->isCompleted() || !tgt->isCompleted() || tgt->isBurrowed() || tgt->isLoaded()) return false;
    BWAPI::UnitType tt = tr->getType();
    BWAPI::UnitType ut = tgt->getType();
    if (ut.isBuilding() || ut.isFlyer()) return false;
    int sp_req = ut.spaceRequired();
    if (sp_req <= 0 || sp_req > tr->getSpaceRemaining()) return false;
    if (tt.getID() == 125) {
        int id = ut.getID();
        return id == 0 || id == 1 || id == 32 || id == 34;  // Terran infantry only in Bunker
    }
    if (tt.getID() == 42) {
        return BWAPI::Broodwar->self()->getUpgradeLevel(BWAPI::UpgradeTypes::Ventral_Sacs) > 0;
    }
    return tt.spaceProvided() > 0;
}

}  // namespace

NovaAIModule::NovaAIModule(
    std::string module_dir,
    std::string model_override,
    std::string ort_override,
    uint32_t seed,
    float temperature
)
    : module_dir_(std::move(module_dir)),
      model_override_(std::move(model_override)),
      ort_override_(std::move(ort_override)),
      seed_(seed),
      temperature_(temperature) {}

BWAPI::Position NovaAIModule::cell_to_center_px(int cell) const {
    int cx = cell % GRID_SIDE;
    int cy = cell / GRID_SIDE;
    int tx = std::clamp(((cx * 2 + 1) * map_w_) / (2 * GRID_SIDE), 0, map_w_ - 1);
    int ty = std::clamp(((cy * 2 + 1) * map_h_) / (2 * GRID_SIDE), 0, map_h_ - 1);
    return BWAPI::Position(tx * 32 + 16, ty * 32 + 16);
}

int NovaAIModule::px_to_cell(BWAPI::Position pos) const {
    int tx = std::clamp(pos.x / 32, 0, map_w_ - 1);
    int ty = std::clamp(pos.y / 32, 0, map_h_ - 1);
    int cx = std::clamp((tx * GRID_SIDE) / std::max(1, map_w_), 0, GRID_SIDE - 1);
    int cy = std::clamp((ty * GRID_SIDE) / std::max(1, map_h_), 0, GRID_SIDE - 1);
    return cy * GRID_SIDE + cx;
}

void NovaAIModule::bc_init_no_ort(int step_frames) {
    step_frames_ = (step_frames >= 1) ? step_frames : STEP_FRAMES;
    fog_staleness_.fill(1.0f);
    last_seen_enemy_bldg_.fill(0);
    remembered_resources_.fill(0.0f);
    hist_act_.fill(NUM_ACTS);
    hist_arg_.fill(ARG_DIM);
    unit_toggle_cd_.clear();
    ability_toggle_cd_until_ = 0;
    ability_rally_cd_until_ = 0;
    ability_stance_cd_until_ = 0;
    ability_land_cd_until_ = 0;
    ability_cancel_cd_until_ = 0;
    ability_transport_cd_until_ = 0;
    ability_repair_cd_until_ = 0;
    next_step_frame_ = 2;
    steps_taken_ = 0;
    acts_ok_ = 0;
    acts_non_noop_ = 0;
    last_v_win_ = 0.0f;

    map_w_ = std::max(1, BWAPI::Broodwar->mapWidth());
    map_h_ = std::max(1, BWAPI::Broodwar->mapHeight());

    BWAPI::Player self = BWAPI::Broodwar->self();
    BWAPI::Player enemy = BWAPI::Broodwar->enemy();
    race_id_ = self ? race_to_nova_id(self->getRace()) : 1;
    if (race_id_ < 0) race_id_ = 1;
    opp_race_ = enemy ? race_to_nova_id(enemy->getRace()) : -1;

    BWAPI::TilePosition start_tp = self ? self->getStartLocation() : BWAPI::TilePosition(0, 0);
    own_start_ = BWAPI::Position(start_tp.x * 32 + 64, start_tp.y * 32 + 48);
    other_starts_.clear();
    for (BWAPI::TilePosition tp : BWAPI::Broodwar->getStartLocations()) {
        if (tp == start_tp) continue;
        other_starts_.emplace_back(tp.x * 32 + 64, tp.y * 32 + 48);
    }

    build_static_grid();
}

void NovaAIModule::bc_pack_obs() {
    pack_obs();
}

void NovaAIModule::bc_push_history(int act, int arg) {
    for (int k = HIST_LEN - 1; k > 0; --k) {
        hist_act_[k] = hist_act_[k - 1];
        hist_arg_[k] = hist_arg_[k - 1];
    }
    hist_act_[0] = std::clamp(act, 0, NUM_ACTS);
    bool uses_arg = (act == ACT_TRAIN || act == ACT_BUILD || act == ACT_MORPH_ADDON || act == ACT_RESEARCH_UPG || act == ACT_ABILITY);
    hist_arg_[0] = uses_arg ? std::clamp(arg, 0, ARG_DIM - 1) : ARG_DIM;
}

int NovaAIModule::bc_find_ent_by_id(int bwapi_unit_id) const {
    for (int i = 0; i < ent_count_; ++i) {
        if (ent_ptrs_[i] && ent_ptrs_[i]->exists() && ent_ptrs_[i]->getID() == bwapi_unit_id) {
            return i;
        }
    }
    return -1;
}

void NovaAIModule::onStart() {
    try {
        int sf = step_frames_;
        if (const char* env_sf = std::getenv("NOVA_STEP_FRAMES")) {
            int parsed = std::atoi(env_sf);
            if (parsed >= 1 && parsed <= 96) sf = parsed;
        }
        BWAPI::Broodwar->setLocalSpeed(0);
        // Use optimization level 0 so BWAPI::Unitset::issueCommand sends native 12-unit group packets
        // directly without CommandOptimizer swallowing them and returning false.
        BWAPI::Broodwar->setCommandOptimizationLevel(0);
        bc_init_no_ort(sf);

        // Locate ONNX Runtime shared library & model file.
        // Keep onnxruntime.dll inside AI/lib/ so AI/ contains only one top-level .dll (Nova.dll),
        // as required by BASIL (Scbw.kt) and sc-docker (scbw/player.py).
        std::vector<std::string> ort_candidates;
        if (!ort_override_.empty()) ort_candidates.push_back(ort_override_);
        if (const char* env_ort = std::getenv("NOVA_ORT_LIB")) {
            if (env_ort[0]) ort_candidates.emplace_back(env_ort);
        }
#ifdef _WIN32
        const char* ort_name = "onnxruntime.dll";
        const char* ort_sub = "lib\\onnxruntime.dll";
#else
        const char* ort_name = "libonnxruntime.so";
        const char* ort_sub = "lib/libonnxruntime.so";
#endif
        if (!module_dir_.empty()) {
            ort_candidates.push_back(join_path(module_dir_, ort_sub));
            ort_candidates.push_back(join_path(module_dir_, ort_name));
        }
#ifdef _WIN32
        ort_candidates.push_back(std::string("bwapi-data\\AI\\") + ort_sub);
        ort_candidates.push_back(std::string("bwapi-data\\AI\\") + ort_name);
        ort_candidates.push_back(std::string("bwapi-data\\read\\") + ort_name);
#else
        ort_candidates.push_back(std::string("bwapi-data/AI/") + ort_sub);
        ort_candidates.push_back(std::string("bwapi-data/AI/") + ort_name);
        ort_candidates.push_back(std::string("bwapi-data/read/") + ort_name);
#endif
        ort_candidates.push_back(ort_name);

        std::vector<std::string> model_candidates;
        if (!model_override_.empty()) model_candidates.push_back(model_override_);
        if (const char* env_m = std::getenv("NOVA_MODEL_PATH")) {
            if (env_m[0]) model_candidates.emplace_back(env_m);
        }
        const char* model_name = "nova_v9_s49c.onnx";
        if (!module_dir_.empty()) {
            model_candidates.push_back(join_path(module_dir_, model_name));
            model_candidates.push_back(join_path(join_path(module_dir_, "lib"), model_name));
        }
        model_candidates.push_back(std::string("bwapi-data/AI/") + model_name);
        model_candidates.push_back(std::string("bwapi-data/read/") + model_name);
        model_candidates.push_back(model_name);

        std::string ort_path = find_first_existing(ort_candidates);
        if (ort_path.empty()) ort_path = ort_name;
        std::string model_path = find_first_existing(model_candidates);

        if (model_path.empty()) {
            init_error_ = "Model file nova_v9_s49c.onnx not found";
        } else if (!ort_.init(ort_path, model_path, seed_, temperature_)) {
            init_error_ = ort_.last_error();
        }
        if (!init_error_.empty()) {
            std::ofstream errf("bwapi-data/write/nova_init_error.txt", std::ios::out | std::ios::trunc);
            if (errf.good()) {
                errf << "init_error=" << init_error_
                     << "\nmodule_dir=" << module_dir_
                     << "\nort_path=" << ort_path
                     << "\nmodel_path=" << model_path << "\n";
            }
        }
    } catch (...) {
        init_error_ = "Exception during NovaAIModule::onStart";
    }
}

void NovaAIModule::onEnd(bool /*isWinner*/) {
    try {
        ort_.reset_state();
    } catch (...) {}
}

void NovaAIModule::onUnitDiscover(BWAPI::Unit unit) {
    if (opp_race_ >= 0 || !unit || !unit->exists()) return;
    BWAPI::Player p = unit->getPlayer();
    BWAPI::Player self = BWAPI::Broodwar->self();
    if (p && self && self->isEnemy(p)) {
        int r = race_to_nova_id(unit->getType().getRace());
        if (r >= 0) opp_race_ = r;
    }
}

void NovaAIModule::build_static_grid() {
    static_grid_.fill(0.0f);
    for (int cy = 0; cy < GRID_SIDE; ++cy) {
        int ty0 = (cy * map_h_) / GRID_SIDE;
        int ty1 = std::max(ty0 + 1, ((cy + 1) * map_h_) / GRID_SIDE);
        for (int cx = 0; cx < GRID_SIDE; ++cx) {
            int tx0 = (cx * map_w_) / GRID_SIDE;
            int tx1 = std::max(tx0 + 1, ((cx + 1) * map_w_) / GRID_SIDE);
            int cnt = 0, walk = 0, build = 0;
            float hsum = 0.0f;
            for (int ty = ty0; ty < ty1 && ty < map_h_; ++ty) {
                for (int tx = tx0; tx < tx1 && tx < map_w_; ++tx) {
                    ++cnt;
                    // Match Brood War tile_t::flag_walkable: >12 of 16 8x8 walktiles walkable
                    int wc = 0;
                    for (int wy = 0; wy < 4; ++wy) {
                        for (int wx = 0; wx < 4; ++wx) {
                            if (BWAPI::Broodwar->isWalkable(tx * 4 + wx, ty * 4 + wy)) ++wc;
                        }
                    }
                    if (wc > 12) ++walk;
                    if (BWAPI::Broodwar->isBuildable(tx, ty, false)) ++build;
                    // BWAPI getGroundHeight: 0/1=low, 2/3=middle(flag_middle), 4/5=high(flag_high), 6=very_high
                    int gh = BWAPI::Broodwar->getGroundHeight(tx, ty);
                    int lv = (gh >= 6) ? 2 : ((gh >= 4) ? 1 : 0);
                    hsum += float(lv) * 0.5f;
                }
            }
            int cell = cy * GRID_SIDE + cx;
            float inv = cnt > 0 ? (1.0f / float(cnt)) : 0.0f;
            static_grid_[0 * GRID_CELLS + cell] = float(walk) * inv;
            static_grid_[1 * GRID_CELLS + cell] = float(build) * inv;
            static_grid_[2 * GRID_CELLS + cell] = hsum * inv;
        }
    }

    struct ResBox { BWAPI::Position pos; int x0, y0, x1, y1; bool is_min; int res_cnt; };
    std::vector<ResBox> all_res;
    std::vector<size_t> min_idxs;
    std::vector<size_t> gas_idxs;

    auto add_static_res = [&](BWAPI::Unit u, bool is_min) {
        if (!u) return;
        BWAPI::Position p = u->getInitialPosition();
        if (!p.isValid() || (p.x == 0 && p.y == 0)) return;
        BWAPI::UnitType ut = u->getInitialType();
        int rcnt = u->getInitialResources();
        int cell = px_to_cell(p);
        float rval = float(rcnt) / 1500.0f;
        static_grid_[3 * GRID_CELLS + cell] = std::min(1.0f, static_grid_[3 * GRID_CELLS + cell] + std::max(0.15f, rval));
        int hw = ut.tileWidth() * 16;
        int hh = ut.tileHeight() * 16;
        size_t idx = all_res.size();
        all_res.push_back(ResBox{p, p.x - hw, p.y - hh, p.x + hw, p.y + hh, is_min, rcnt});
        if (is_min && rcnt >= 100) min_idxs.push_back(idx);
        if (!is_min) gas_idxs.push_back(idx);
    };
    for (BWAPI::Unit u : BWAPI::Broodwar->getStaticMinerals()) add_static_res(u, true);
    for (BWAPI::Unit u : BWAPI::Broodwar->getStaticGeysers()) add_static_res(u, false);

    std::memcpy(remembered_resources_.data(), static_grid_.data() + 3 * GRID_CELLS, GRID_CELLS * sizeof(float));

    // Precompute exact single-best 4x3 depot tile for every mineral cluster (>=4 patches) using 8x8 mini-tile ground BFS
    base_spots_.clear();
    const int mmw = map_w_ * 4, mmh = map_h_ * 4;
    auto mini_walk = [&](int mx, int my) -> bool {
        if (mx < 0 || my < 0 || mx >= mmw || my >= mmh) return false;
        return BWAPI::Broodwar->isWalkable(mx, my);
    };
    auto mini_elev = [&](int mx, int my) -> int {
        int tx = std::clamp(mx / 4, 0, map_w_ - 1);
        int ty = std::clamp(my / 4, 0, map_h_ - 1);
        int gh = BWAPI::Broodwar->getGroundHeight(tx, ty);
        return std::clamp(gh / 2, 0, 3);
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
            BWAPI::Position cp = all_res[min_idxs[cur]].pos;
            for (size_t j = 0; j < min_idxs.size(); ++j) {
                if (vis[j]) continue;
                BWAPI::Position np = all_res[min_idxs[j]].pos;
                int64_t dx = np.x - cp.x, dy = np.y - cp.y;
                if (dx * dx + dy * dy <= 320LL * 320LL) {
                    vis[j] = 1;
                    q.push_back(j);
                }
            }
        }
        if (cl.size() < 4) continue;
        int min_tx = map_w_, max_tx = 0, min_ty = map_h_, max_ty = 0;
        for (size_t ri : cl) {
            int tx = all_res[ri].pos.x / 32;
            int ty = all_res[ri].pos.y / 32;
            min_tx = std::min(min_tx, tx); max_tx = std::max(max_tx, tx);
            min_ty = std::min(min_ty, ty); max_ty = std::max(max_ty, ty);
        }
        int xlo = std::max(0, min_tx - 10);
        int xhi = std::min(map_w_ - 4, max_tx + 7);
        int ylo = std::max(0, min_ty - 9);
        int yhi = std::min(map_h_ - 3, max_ty + 7);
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
            BWAPI::Position gp = all_res[gi].pos;
            int gmx = std::clamp(gp.x / 8, 0, mmw - 1), gmy = std::clamp(gp.y / 8, 0, mmh - 1);
            if (mini_elev(gmx, gmy) != cl_elev) continue;
            for (size_t ri : cl) {
                BWAPI::Position mp = all_res[ri].pos;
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
                int cx_m = bq[bi].first, cy_m = bq[bi].second;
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
                        if (!BWAPI::Broodwar->isBuildable(tx + dx, ty + dy, false)) { ok = false; break; }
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
            BWAPI::Position cpx(best_tx * 32 + 64, best_ty * 32 + 48);
            bool dup = false;
            for (const auto& prev : base_spots_) {
                int64_t dx = prev.center_px.x - cpx.x, dy = prev.center_px.y - cpx.y;
                if (dx * dx + dy * dy <= 160LL * 160LL) { dup = true; break; }
            }
            if (!dup) base_spots_.push_back(BaseSpot{best_tx, best_ty, px_to_cell(cpx), cpx});
        }
    }
}

bool NovaAIModule::find_legal_build_tile_in_cell(
    BWAPI::Unit builder,
    BWAPI::UnitType ut,
    int cell,
    BWAPI::TilePosition& out_tp
) const {
    if (is_gas_bldg_id(ut.getID())) {
        BWAPI::Position cpx = cell_to_center_px(cell);
        BWAPI::Unit best_g = nullptr;
        int64_t best_d2 = 1LL << 60;
        for (BWAPI::Unit u : BWAPI::Broodwar->getGeysers()) {
            if (!u || !u->exists()) continue;
            BWAPI::TilePosition tp = u->getTilePosition();
            if (!BWAPI::Broodwar->canBuildHere(tp, ut, builder, true)) continue;
            int64_t dx = u->getPosition().x - cpx.x;
            int64_t dy = u->getPosition().y - cpx.y;
            int64_t d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; best_g = u; }
        }
        if (best_g) {
            out_tp = best_g->getTilePosition();
            return true;
        }
        return false;
    }

    int cx = cell % GRID_SIDE;
    int cy = cell / GRID_SIDE;
    int tx0 = (cx * map_w_) / GRID_SIDE;
    int ty0 = (cy * map_h_) / GRID_SIDE;
    int tx1 = std::max(tx0 + 1, ((cx + 1) * map_w_) / GRID_SIDE);
    int ty1 = std::max(ty0 + 1, ((cy + 1) * map_h_) / GRID_SIDE);
    int pw = ut.tileWidth();
    int ph = ut.tileHeight();
    bool snap_min = is_depot_id(ut.getID());

    if (snap_min && !base_spots_.empty()) {
        int best_bs = -1;
        int best_cd = 999;
        for (size_t i = 0; i < base_spots_.size(); ++i) {
            int bcx = base_spots_[i].cell % GRID_SIDE;
            int bcy = base_spots_[i].cell / GRID_SIDE;
            int cd = std::max(std::abs(bcx - cx), std::abs(bcy - cy));
            if (cd <= 2 && cd < best_cd &&
                BWAPI::Broodwar->canBuildHere(BWAPI::TilePosition(base_spots_[i].tx, base_spots_[i].ty), ut, builder, true)) {
                best_cd = cd;
                best_bs = (int)i;
                if (cd == 0) break;
            }
        }
        if (best_bs >= 0) {
            out_tp = BWAPI::TilePosition(base_spots_[best_bs].tx, base_spots_[best_bs].ty);
            return true;
        }
    }

    BWAPI::Position min_ref(0, 0);
    bool has_min_ref = false;
    if (snap_min) {
        BWAPI::Position cpx = cell_to_center_px(cell);
        int64_t best_m_d2 = 384LL * 384LL;  // 12 tiles
        for (BWAPI::Unit u : BWAPI::Broodwar->getStaticMinerals()) {
            if (!u) continue;
            BWAPI::Position mp = u->getInitialPosition();
            if (!mp.isValid()) continue;
            int mtx = std::clamp(mp.x / 32, 0, map_w_ - 1);
            int mty = std::clamp(mp.y / 32, 0, map_h_ - 1);
            if (!BWAPI::Broodwar->isExplored(mtx, mty)) continue;
            if (BWAPI::Broodwar->isVisible(mtx, mty) && (!u->exists() || !u->isVisible())) continue;
            int64_t dx = mp.x - cpx.x;
            int64_t dy = mp.y - cpx.y;
            int64_t d2 = dx * dx + dy * dy;
            if (d2 < best_m_d2) {
                best_m_d2 = d2;
                min_ref = mp;
                has_min_ref = true;
            }
        }
    }

    static constexpr int PADS[4] = {0, 2, 4, 6};
    for (int pi = 0; pi < 4; ++pi) {
        int pad = PADS[pi];
        int xlo = std::max(0, tx0 - pad);
        int ylo = std::max(0, ty0 - pad);
        int xhi = std::min(map_w_ - pw, tx1 + pad);
        int yhi = std::min(map_h_ - ph, ty1 + pad);
        bool found = false;
        int64_t best_d2 = 1LL << 60;
        for (int ty = ylo; ty <= yhi; ++ty) {
            for (int tx = xlo; tx <= xhi; ++tx) {
                BWAPI::TilePosition tp(tx, ty);
                if (BWAPI::Broodwar->canBuildHere(tp, ut, builder, true)) {
                    if (!has_min_ref) {
                        out_tp = tp;
                        return true;
                    }
                    int64_t px = tx * 32 + pw * 16;
                    int64_t py = ty * 32 + ph * 16;
                    int64_t dx = px - min_ref.x;
                    int64_t dy = py - min_ref.y;
                    int64_t d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        out_tp = tp;
                        found = true;
                    }
                }
            }
        }
        if (found) return true;
    }
    return false;
}

void NovaAIModule::collect_unit_groups(
    BWAPI::Unit anchor,
    int group_mode,
    bool worker_only,
    std::vector<std::vector<BWAPI::Unit>>& out_chunks,
    bool combat_only,
    bool same_type_only
) const {
    out_chunks.clear();
    if (!anchor || !anchor->exists()) return;
    if (group_mode <= 0 || (worker_only && group_mode == 1)) {
        out_chunks.push_back({anchor});
        return;
    }

    int anchor_id = anchor->getType().getID();
    BWAPI::Position ap = anchor->getPosition();
    bool anchor_is_wk = is_worker_id(anchor_id);

    int max_total = 12;
    int64_t r2 = 384LL * 384LL;  // 12 tiles
    if (worker_only) {
        max_total = 12;
        r2 = (group_mode == 2) ? (1LL << 60) : (384LL * 384LL);  // mode 2: all idle workers; mode 3: nearby free workers
    } else if (group_mode == 1) {
        max_total = 12;
        r2 = 384LL * 384LL;  // 12-tile same-type squad
    } else if (group_mode == 2) {
        max_total = 12;
        r2 = anchor_is_wk ? (384LL * 384LL) : (448LL * 448LL);  // 14-tile mixed combat army
    } else {
        max_total = 36;
        r2 = 1024LL * 1024LL;  // 32-tile front wave (up to 3 legal 12-unit BW packets)
    }

    std::vector<std::pair<int64_t, BWAPI::Unit>> cands;
    cands.reserve(64);
    for (BWAPI::Unit u : BWAPI::Broodwar->self()->getUnits()) {
        if (!u || !u->exists() || u == anchor) continue;
        if (!u->isCompleted() || u->isBurrowed() || u->isLoaded()) continue;
        if (u->getOrder().getID() == BWAPI::Orders::HarvestGas) continue;
        BWAPI::UnitType ut = u->getType();
        int uid = ut.getID();
        if (ut.isBuilding() || !ut.canMove()) continue;
        if (uid == 35 || uid == 36 || uid == 59 || uid == 97 || uid == 73 || uid == 85) continue;
        bool u_is_wk = is_worker_id(uid);
        if (u_is_wk && is_worker_busy_building(u)) continue;

        if (worker_only) {
            if (!u_is_wk) continue;
            if (group_mode == 2 && !is_unit_idle(u)) continue;
        } else if (group_mode == 1 || same_type_only) {
            if (uid != anchor_id) continue;
        } else {
            if (anchor_is_wk) {
                if (!u_is_wk) continue;
            } else {
                if (u_is_wk || uid == 42 || uid == 35 || uid == 36) continue;
                if (combat_only && is_noncombat_support_id(uid)) continue;
            }
        }
        int64_t dx = u->getPosition().x - ap.x;
        int64_t dy = u->getPosition().y - ap.y;
        int64_t d2 = dx * dx + dy * dy;
        if (d2 <= r2) cands.emplace_back(d2, u);
    }

    bool drop_busy_anchor = (worker_only && group_mode == 2 && !is_unit_idle(anchor) && !cands.empty());
    int cand_cap = drop_busy_anchor ? max_total : (max_total - 1);
    if ((int)cands.size() > cand_cap) {
        std::partial_sort(cands.begin(), cands.begin() + cand_cap, cands.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        cands.resize(cand_cap);
    } else {
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    std::vector<BWAPI::Unit> all;
    all.reserve(std::min((int)cands.size() + 1, max_total));
    if (!drop_busy_anchor) all.push_back(anchor);
    for (const auto& kv : cands) {
        if ((int)all.size() >= max_total) break;
        all.push_back(kv.second);
    }
    for (size_t off = 0; off < all.size(); off += 12) {
        size_t end = std::min(all.size(), off + 12);
        out_chunks.emplace_back(all.begin() + off, all.begin() + end);
    }
}

void NovaAIModule::pack_obs() {
    BWAPI::Player self = BWAPI::Broodwar->self();
    BWAPI::Player enemy = BWAPI::Broodwar->enemy();
    int cur_frame = BWAPI::Broodwar->getFrameCount();

    obs_.clear();
    float* glob = obs_.globals.data();
    float* ents = obs_.entities.data();
    uint8_t* emask = obs_.ent_mask.data();
    uint8_t* wmask = obs_.worker_mask.data();
    uint8_t* mmask = obs_.mobile_mask.data();
    uint8_t* cmask = obs_.combat_mask.data();
    uint8_t* rmask = obs_.res_mask.data();
    uint8_t* nmask = obs_.enemy_mask.data();
    float* spat = obs_.spatial.data();
    uint8_t* amask = obs_.act_mask.data();
    uint8_t* argm = obs_.arg_mask.data();
    uint8_t* posm = obs_.pos_mask.data();

    std::memcpy(spat, static_grid_.data(), 4 * GRID_CELLS * sizeof(float));

    for (int cy = 0; cy < GRID_SIDE; ++cy) {
        float fy = (float(cy) + 0.5f) / float(GRID_SIDE);
        for (int cx = 0; cx < GRID_SIDE; ++cx) {
            int cell = cy * GRID_SIDE + cx;
            spat[12 * GRID_CELLS + cell] = (float(cx) + 0.5f) / float(GRID_SIDE);
            spat[13 * GRID_CELLS + cell] = fy;
        }
    }
    for (const BWAPI::Position& sp : other_starts_) {
        int sc = px_to_cell(sp);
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

    bool has_build_std = false, has_build_pylon = false, has_build_creep = false, has_build_depot = false;
    BWAPI::UnitType depot_ut(race_id_ == 1 ? 106 : (race_id_ == 2 ? 154 : 131));
    BWAPI::UnitType rax_ut(111);
    const int d_pw = depot_ut.tileWidth();
    const int d_ph = depot_ut.tileHeight();
    int vis_cells_cnt = 0, exp_cells_cnt = 0, powered_cells_cnt = 0;
    std::array<uint8_t, GRID_CELLS> cell_is_vis{};
    std::array<uint8_t, GRID_CELLS> free_b_grid{};
    std::array<uint8_t, GRID_CELLS> std_small{};

    for (int cy = 0; cy < GRID_SIDE; ++cy) {
        int ty0 = (cy * map_h_) / GRID_SIDE;
        int ty1 = std::max(ty0 + 1, ((cy + 1) * map_h_) / GRID_SIDE);
        for (int cx = 0; cx < GRID_SIDE; ++cx) {
            int tx0 = (cx * map_w_) / GRID_SIDE;
            int tx1 = std::max(tx0 + 1, ((cx + 1) * map_w_) / GRID_SIDE);
            int cnt = 0, exp_c = 0, vis_c = 0, crp_c = 0, free_b = 0, free_crp = 0;
            for (int ty = ty0; ty < ty1 && ty < map_h_; ++ty) {
                for (int tx = tx0; tx < tx1 && tx < map_w_; ++tx) {
                    ++cnt;
                    bool is_exp = BWAPI::Broodwar->isExplored(tx, ty);
                    bool is_vis = BWAPI::Broodwar->isVisible(tx, ty);
                    bool is_crp = BWAPI::Broodwar->hasCreep(tx, ty);
                    if (is_exp) ++exp_c;
                    if (is_vis) ++vis_c;
                    if (is_crp && is_exp) ++crp_c;
                    bool b_ok = is_exp && BWAPI::Broodwar->isBuildable(tx, ty, true);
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
                fog_staleness_[cell] = 0.0f;
                last_seen_enemy_bldg_[cell] = 0;
            } else {
                fog_staleness_[cell] = std::min(1.0f, fog_staleness_[cell] + 0.006f);
            }
            if (static_grid_[0 * GRID_CELLS + cell] > 0.1f) posm[0 * GRID_CELLS + cell] = 1;
            free_b_grid[cell] = (uint8_t)std::min(255, free_b);
            if (race_id_ == 1) {
                bool fit_4x3 = false;
                if (free_b >= 9) {
                    static constexpr int T_OFF[4][2] = {{0, 0}, {0, 1}, {-1, 0}, {1, 0}};
                    for (int k = 0; k < 4; ++k) {
                        int tx = tx0 + T_OFF[k][0], ty = ty0 + T_OFF[k][1];
                        if (tx < 0 || ty < 0 || tx + 4 > map_w_ || ty + 3 > map_h_) continue;
                        if (BWAPI::Broodwar->canBuildHere(BWAPI::TilePosition(tx, ty), rax_ut, nullptr, true)) {
                            fit_4x3 = true;
                            break;
                        }
                    }
                }
                if (fit_4x3) { posm[1 * GRID_CELLS + cell] = 1; has_build_std = true; }
                else if (free_b >= 4) { std_small[cell] = 1; }
            } else if (free_b >= 4) {
                posm[1 * GRID_CELLS + cell] = 1; has_build_std = true;
            }
            if (free_crp >= 4) { posm[3 * GRID_CELLS + cell] = 1; has_build_creep = true; }
        }
    }
    if (race_id_ == 1 && !has_build_std) {
        for (int i = 0; i < GRID_CELLS; ++i) {
            if (std_small[i]) { posm[1 * GRID_CELLS + i] = 1; has_build_std = true; }
        }
    }

    for (const auto& bs : base_spots_) {
        if (BWAPI::Broodwar->canBuildHere(BWAPI::TilePosition(bs.tx, bs.ty), depot_ut, nullptr, true)) {
            posm[5 * GRID_CELLS + bs.cell] = 1;
            spat[18 * GRID_CELLS + bs.cell] = 1.0f;
            has_build_depot = true;
        }
    }

    if (race_id_ == 2) {
        std::array<uint8_t, GRID_CELLS> powered_small{};
        for (BWAPI::Unit pu : self->getUnits()) {
            if (!pu || !pu->exists() || pu->getType().getID() != 156 || !pu->isCompleted()) continue;
            int pc = px_to_cell(pu->getPosition());
            int pcx = pc % GRID_SIDE, pcy = pc / GRID_SIDE;
            for (int dy = -2; dy <= 2; ++dy) {
                int ny = pcy + dy;
                if (ny < 0 || ny >= GRID_SIDE) continue;
                for (int dx = -2; dx <= 2; ++dx) {
                    int nx = pcx + dx;
                    if (nx < 0 || nx >= GRID_SIDE) continue;
                    int cell = ny * GRID_SIDE + nx;
                    if (posm[2 * GRID_CELLS + cell]) continue;
                    int tx0 = (nx * map_w_) / GRID_SIDE;
                    int ty0 = (ny * map_h_) / GRID_SIDE;
                    int tx1 = std::max(tx0 + 1, ((nx + 1) * map_w_) / GRID_SIDE);
                    int ty1 = std::max(ty0 + 1, ((ny + 1) * map_h_) / GRID_SIDE);
                    bool powered = false;
                    int sx[2] = {tx0 + (tx1 - tx0) / 4, tx0 + (3 * (tx1 - tx0)) / 4};
                    int sy[2] = {ty0 + (ty1 - ty0) / 4, ty0 + (3 * (ty1 - ty0)) / 4};
                    for (int iy = 0; iy < 2 && !powered; ++iy) {
                        for (int ix = 0; ix < 2; ++ix) {
                            if (BWAPI::Broodwar->hasPowerPrecise(sx[ix] * 32 + 16, sy[iy] * 32 + 16)) { powered = true; break; }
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

    std::vector<BWAPI::Unit> own_workers, own_combat, own_bldgs, own_gas_bldgs, vis_enemies, vis_resources;
    own_workers.reserve(48); own_combat.reserve(64); own_bldgs.reserve(32); own_gas_bldgs.reserve(8);
    vis_enemies.reserve(48); vis_resources.reserve(32);

    std::array<float, 56> type_counts{};
    std::array<float, N_BUILD> completed_build_counts{};
    std::array<float, N_BUILD> pending_build_counts{};
    std::array<float, GRID_CELLS> live_res_grid{};
    std::vector<BWAPI::Position> own_depot_positions;
    int idle_workers = 0, min_gatherers = 0, gas_gatherers = 0;
    int in_flight_builders = 0, under_constr_bldgs = 0;
    int queued_workers = 0, observer_cnt = 0, queued_observers = 0, zerg_morphed_def_cnt = 0;
    int vis_enemy_combat = 0, vis_enemy_bldgs = 0;
    float own_combat_val = 0.0f;
    BWAPI::Unit any_free_worker = nullptr;
    bool has_geyser = false;

    train_producer_.fill(nullptr);
    morph_producer_.fill(nullptr);
    res_producer_.fill(nullptr);
    ability_unit_.fill(nullptr);
    ability_target_.fill(nullptr);
    ability_ht2_ = nullptr;
    ability_dt2_ = nullptr;
    std::array<int, N_TRAIN> train_q_len{};
    train_q_len.fill(99);
    auto unit_toggle_ready = [&](BWAPI::Unit u) -> bool {
        auto it = unit_toggle_cd_.find(u->getID());
        return it == unit_toggle_cd_.end() || cur_frame >= it->second;
    };
    const bool bunker_cd_active = (cur_frame < ability_transport_cd_until_);

    auto has_tech = [&](BWAPI::TechType tt) { return self->hasResearched(tt); };
    const bool has_siege_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Tank_Siege_Mode);
    const bool has_stim_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Stim_Packs);
    const bool has_wraith_cloak = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Cloaking_Field);
    const bool has_ghost_cloak = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Personnel_Cloaking);
    const bool has_mine_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Spider_Mines);
    const bool has_lockdown_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Lockdown);
    const bool has_yamato_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Yamato_Gun);
    const bool has_irradiate_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Irradiate);
    const bool has_emp_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::EMP_Shockwave);
    const bool has_restoration_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Restoration);
    const bool has_flare_tech = (race_id_ == 1) && has_tech(BWAPI::TechTypes::Optical_Flare);
    const bool has_storm_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Psionic_Storm);
    const bool has_halluc_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Hallucination);
    const bool has_recall_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Recall);
    const bool has_stasis_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Stasis_Field);
    const bool has_dweb_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Disruption_Web);
    const bool has_mc_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Mind_Control);
    const bool has_maelstrom_tech = (race_id_ == 2) && has_tech(BWAPI::TechTypes::Maelstrom);
    const bool has_burrow_tech = (race_id_ == 0) && has_tech(BWAPI::TechTypes::Burrowing);
    const bool has_plague_tech = (race_id_ == 0) && has_tech(BWAPI::TechTypes::Plague);
    const bool has_ensnare_tech = (race_id_ == 0) && has_tech(BWAPI::TechTypes::Ensnare);
    const bool has_consume_tech = (race_id_ == 0) && has_tech(BWAPI::TechTypes::Consume);
    const bool has_broodling_tech = (race_id_ == 0) && has_tech(BWAPI::TechTypes::Spawn_Broodlings);
    const bool has_parasite_tech = (race_id_ == 0) && has_tech(BWAPI::TechTypes::Parasite);

    const int cur_min = self->minerals();
    const int cur_gas = self->gas();
    int ht_count = 0, dt_count = 0;
    bool has_ready_nuke = false;
    BWAPI::Unit first_linked_nydus = nullptr;
    BWAPI::Unit first_damaged_mech = nullptr;
    BWAPI::Unit first_damaged_shield = nullptr;
    BWAPI::Unit first_own_non_bldg = nullptr;
    BWAPI::Unit first_own_debuffed = nullptr;
    BWAPI::Unit first_own_ground = nullptr;
    BWAPI::Unit first_own_consumable = nullptr;
    BWAPI::Unit first_own_halluc = nullptr;
    BWAPI::Unit first_en_any = nullptr;
    BWAPI::Unit first_en_non_bldg = nullptr;
    BWAPI::Unit first_en_org = nullptr;
    BWAPI::Unit first_en_mech = nullptr;
    BWAPI::Unit first_en_brood = nullptr;
    BWAPI::Unit first_en_infest = nullptr;
    BWAPI::Unit first_en_energy = nullptr;
    BWAPI::Unit first_en_mc = nullptr;
    std::vector<BWAPI::Unit> open_transports;
    open_transports.reserve(8);

    // 1. Own units
    for (BWAPI::Unit u : self->getUnits()) {
        if (!u || !u->exists() || u->isLoaded()) continue;
        BWAPI::UnitType ut = u->getType();
        int id = ut.getID();
        int cell = px_to_cell(u->getPosition());
        bool comp = u->isCompleted();

        for (int k = 0; k < 56; ++k) {
            if (SUMMARY_TYPES[k] == id || (id == 30 && SUMMARY_TYPES[k] == 5)) {
                type_counts[k] += 1.0f;
                break;
            }
        }
        if (ut.isBuilding()) {
            if (comp && is_gas_bldg_id(id)) own_gas_bldgs.push_back(u);
            else own_bldgs.push_back(u);
            spat[10 * GRID_CELLS + cell] += 1.0f;
            if (is_depot_id(id)) {
                spat[17 * GRID_CELLS + cell] = 1.0f;
                own_depot_positions.push_back(u->getPosition());
            }
            int mapped_id = (id == 132 || id == 133) ? 131 : (id == 137 ? 141 : id);
            int bi = build_vocab_index(mapped_id);
            if (id == 146 || id == 144) ++zerg_morphed_def_cnt;
            if (!comp) {
                ++under_constr_bldgs;
                if (bi >= 0) pending_build_counts[bi] += 1.0f;
                if (!ability_unit_[AB_CANCEL_BLDG]) ability_unit_[AB_CANCEL_BLDG] = u;
            } else {
                if (bi >= 0) completed_build_counts[bi] += 1.0f;
                if (ut.isMechanical() && u->getHitPoints() < ut.maxHitPoints() && !first_damaged_mech) {
                    first_damaged_mech = u;
                }
                if (id == 107 && u->getEnergy() >= 50 && !ability_unit_[AB_SCANNER_SWEEP]) {
                    ability_unit_[AB_SCANNER_SWEEP] = u;
                } else if (id == 108) {
                    if (u->hasNuke()) {
                        has_ready_nuke = true;
                    } else if (!u->isTraining() && cur_min >= 100 && cur_gas >= 100 &&
                               BWAPI::Broodwar->canMake(BWAPI::UnitTypes::Terran_Nuclear_Missile, u) &&
                               !ability_unit_[AB_ARM_NUKE]) {
                        ability_unit_[AB_ARM_NUKE] = u;
                    }
                } else if (id == 125) {
                    if (!bunker_cd_active && u->getSpaceRemaining() > 0) open_transports.push_back(u);
                    if (!bunker_cd_active && !u->getLoadedUnits().empty() && !ability_unit_[AB_UNLOAD_ALL]) {
                        ability_unit_[AB_UNLOAD_ALL] = u;
                    }
                } else if (id == 172 && u->getEnergy() >= 10 && !ability_unit_[AB_RECHARGE_SHIELDS]) {
                    ability_unit_[AB_RECHARGE_SHIELDS] = u;
                } else if (id == 134) {
                    BWAPI::Unit nex = u->getNydusExit();
                    if (!nex && !ability_unit_[AB_NYDUS_EXIT]) {
                        ability_unit_[AB_NYDUS_EXIT] = u;
                    } else if (nex && nex->exists() && nex->isCompleted() && !first_linked_nydus) {
                        first_linked_nydus = u;
                    }
                }
                if (ut.isFlyingBuilding()) {
                    if (u->isLifted()) {
                        if (u->getOrder().getID() != BWAPI::Orders::BuildingLand && !ability_unit_[AB_LAND])
                            ability_unit_[AB_LAND] = u;
                    } else if (!u->isTraining() && !u->isResearching() && !u->isUpgrading() && u->canLift() &&
                               !ability_unit_[AB_LIFTOFF]) {
                        ability_unit_[AB_LIFTOFF] = u;
                    }
                }
                if (is_factory_bldg_id(id) && !u->isLifted()) {
                    if (!ability_unit_[AB_RALLY_POS]) ability_unit_[AB_RALLY_POS] = u;
                    if (!ability_unit_[AB_RALLY_UNIT]) ability_unit_[AB_RALLY_UNIT] = u;
                }
                const auto& tq = u->getTrainingQueue();
                if (!tq.empty() || u->isMorphing()) {
                    if (id == 131 || id == 132 || id == 141 || id == 143) {
                        if (u->isMorphing() && !ability_unit_[AB_CANCEL_MORPH]) ability_unit_[AB_CANCEL_MORPH] = u;
                    } else if (!tq.empty() && !ability_unit_[AB_CANCEL_QUEUE]) {
                        ability_unit_[AB_CANCEL_QUEUE] = u;
                    }
                }
                if ((u->isResearching() || u->isUpgrading()) && !ability_unit_[AB_CANCEL_RES_UPG]) {
                    ability_unit_[AB_CANCEL_RES_UPG] = u;
                }
            }
            for (BWAPI::UnitType qut : u->getTrainingQueue()) {
                int qid = qut.getID();
                if (is_worker_id(qid)) ++queued_workers;
                else if (qid == 84) ++queued_observers;
            }
            if (comp && !is_passive_bldg_id(id) && id != 108 && !u->isLifted()) {
                int qlen = (int)u->getTrainingQueue().size();
                // Skip Hatchery/Lair/Hive here so Zerg always morphs Larvae directly (matching nova_env.cpp).
                if (qlen < 5 && id != 131 && id != 132 && id != 133) {
                    for (int ti = 0; ti < N_TRAIN; ++ti) {
                        if (TRAIN_RACE[ti] != race_id_) continue;
                        if (qlen >= train_q_len[ti]) continue;
                        BWAPI::UnitType tut(TRAIN_VOCAB[ti]);
                        if (cur_min >= tut.mineralPrice() && cur_gas >= tut.gasPrice() && u->canTrain(tut)) {
                            train_producer_[ti] = u;
                            train_q_len[ti] = qlen;
                        }
                    }
                }
                for (int mi = 0; mi < N_ADDON_MORPH; ++mi) {
                    if (ADDON_MORPH_RACE[mi] != race_id_) continue;
                    if (morph_producer_[mi]) continue;
                    BWAPI::UnitType mut(ADDON_MORPH_VOCAB[mi]);
                    if (cur_min < mut.mineralPrice() || cur_gas < mut.gasPrice()) continue;
                    if (mut.isAddon()) {
                        if (!u->getAddon() && u->canBuildAddon(mut)) {
                            morph_producer_[mi] = u;
                        }
                    } else if (u->canMorph(mut)) {
                        morph_producer_[mi] = u;
                    }
                }
                for (int ri = 0; ri < N_TECH; ++ri) {
                    if (TECH_RACE[ri] != race_id_) continue;
                    if (res_producer_[ri]) continue;
                    BWAPI::TechType tt(TECH_VOCAB[ri]);
                    if (u->canResearch(tt)) res_producer_[ri] = u;
                }
                for (int ui = 0; ui < N_UPG; ++ui) {
                    if (UPG_RACE[ui] != race_id_) continue;
                    if (res_producer_[N_TECH + ui]) continue;
                    BWAPI::UpgradeType upg(UPG_VOCAB[ui]);
                    if (u->canUpgrade(upg)) res_producer_[N_TECH + ui] = u;
                }
            }
        } else if (is_worker_id(id)) {
            own_workers.push_back(u);
            spat[8 * GRID_CELLS + cell] += 1.0f;
            if (comp) {
                if (!first_own_non_bldg) first_own_non_bldg = u;
                if (!first_own_debuffed && unit_has_removable_debuff(u)) first_own_debuffed = u;
                if (!first_own_ground) first_own_ground = u;
                if (race_id_ == 0 && !first_own_consumable) first_own_consumable = u;
                if (ut.isMechanical() && u->getHitPoints() < ut.maxHitPoints() && !first_damaged_mech) first_damaged_mech = u;
                if (ut.maxShields() > 0 && u->getShields() < ut.maxShields() && !first_damaged_shield) first_damaged_shield = u;
                if (id == 7 && !is_worker_busy_building(u) && !ability_unit_[AB_REPAIR]) ability_unit_[AB_REPAIR] = u;
                if (id == 41 && has_burrow_tech) {
                    if (u->isBurrowed()) {
                        if (!ability_unit_[AB_UNBURROW]) ability_unit_[AB_UNBURROW] = u;
                    } else if (!ability_unit_[AB_BURROW]) {
                        ability_unit_[AB_BURROW] = u;
                    }
                }
                if (is_unit_idle(u)) ++idle_workers;
                auto oid = u->getOrder().getID();
                if (oid == BWAPI::Orders::MoveToMinerals || oid == BWAPI::Orders::WaitForMinerals ||
                    oid == BWAPI::Orders::MiningMinerals || oid == BWAPI::Orders::ReturnMinerals)
                    ++min_gatherers;
                else if (oid == BWAPI::Orders::MoveToGas || oid == BWAPI::Orders::WaitForGas ||
                         oid == BWAPI::Orders::HarvestGas || oid == BWAPI::Orders::ReturnGas)
                    ++gas_gatherers;
                if (is_worker_free_for_build(u)) {
                    if (!any_free_worker || (!any_free_worker->isInterruptible() && u->isInterruptible())) {
                        any_free_worker = u;
                    }
                }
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
                BWAPI::UnitType ebt = u->getBuildType();
                if ((ebt == BWAPI::UnitTypes::None || ebt == BWAPI::UnitTypes::Unknown) && !u->getTrainingQueue().empty()) {
                    ebt = u->getTrainingQueue().front();
                }
                if (is_worker_id(ebt.getID())) ++queued_workers;
            }
            spat[9 * GRID_CELLS + cell] += 1.0f;
            if (ut.isFlyer()) spat[20 * GRID_CELLS + cell] = std::min(1.0f, spat[20 * GRID_CELLS + cell] + 0.25f);
            if ((id == 36 || id == 59 || id == 97) && !ability_unit_[AB_CANCEL_MORPH]) ability_unit_[AB_CANCEL_MORPH] = u;
            own_combat_val += unit_material_value(ut);
            if (comp) {
                bool is_burrowed = u->isBurrowed();
                bool is_real_unit = (id != 35 && id != 36 && id != 59 && id != 97 && id != 73 && id != 85);
                if (is_real_unit) {
                    if (!first_own_non_bldg) first_own_non_bldg = u;
                    if (!first_own_debuffed && unit_has_removable_debuff(u)) first_own_debuffed = u;
                    if (!ut.isFlyer() && !first_own_ground) first_own_ground = u;
                    if (race_id_ == 0 && id != 46 && !first_own_consumable) first_own_consumable = u;
                    if (!u->isHallucination() && !first_own_halluc) first_own_halluc = u;
                    if (ut.isMechanical() && u->getHitPoints() < ut.maxHitPoints() && !first_damaged_mech) first_damaged_mech = u;
                    if (ut.maxShields() > 0 && u->getShields() < ut.maxShields() && !first_damaged_shield) first_damaged_shield = u;
                    if (!is_burrowed && !is_worker_id(id) && ut.canMove()) {
                        if (!ability_unit_[AB_PATROL]) ability_unit_[AB_PATROL] = u;
                        if (!ability_unit_[AB_FOLLOW]) ability_unit_[AB_FOLLOW] = u;
                        if (id != 42) {
                            if (u->getOrder().getID() != BWAPI::Orders::HoldPosition && !ability_unit_[AB_HOLD])
                                ability_unit_[AB_HOLD] = u;
                            if (!is_unit_idle(u) && !ability_unit_[AB_STOP]) ability_unit_[AB_STOP] = u;
                        }
                    }
                }
                if ((id == 69 || id == 11 || (id == 42 && self->getUpgradeLevel(BWAPI::UpgradeTypes::Ventral_Sacs) > 0)) &&
                    ut.spaceProvided() > 0) {
                    if (u->getSpaceRemaining() > 0) open_transports.push_back(u);
                    if (!u->getLoadedUnits().empty()) {
                        if (!ability_unit_[AB_UNLOAD_ALL] || ability_unit_[AB_UNLOAD_ALL]->getType().getID() == 125)
                            ability_unit_[AB_UNLOAD_ALL] = u;
                        if (!ability_unit_[AB_UNLOAD_AT_POS]) ability_unit_[AB_UNLOAD_AT_POS] = u;
                    }
                }
                if (id == 5 && has_siege_tech && unit_toggle_ready(u) && !ability_unit_[AB_SIEGE]) ability_unit_[AB_SIEGE] = u;
                else if (id == 30 && unit_toggle_ready(u) && !ability_unit_[AB_UNSIEGE]) ability_unit_[AB_UNSIEGE] = u;
                else if ((id == 0 || id == 32) && has_stim_tech && u->getHitPoints() > 10 && u->getStimTimer() == 0 && !ability_unit_[AB_STIM])
                    ability_unit_[AB_STIM] = u;
                else if (id == 34) {
                    if (has_restoration_tech && u->getEnergy() >= 50 && !ability_unit_[AB_RESTORATION]) ability_unit_[AB_RESTORATION] = u;
                    if (has_flare_tech && u->getEnergy() >= 75 && !ability_unit_[AB_OPTICAL_FLARE]) ability_unit_[AB_OPTICAL_FLARE] = u;
                } else if (id == 8 && has_wraith_cloak && unit_toggle_ready(u)) {
                    if (u->isCloaked()) { if (!ability_unit_[AB_DECLOAK]) ability_unit_[AB_DECLOAK] = u; }
                    else if (u->getEnergy() >= 25 && !ability_unit_[AB_CLOAK]) ability_unit_[AB_CLOAK] = u;
                } else if (id == 1) {
                    if (has_ghost_cloak && unit_toggle_ready(u)) {
                        if (u->isCloaked()) { if (!ability_unit_[AB_DECLOAK]) ability_unit_[AB_DECLOAK] = u; }
                        else if (u->getEnergy() >= 25 && !ability_unit_[AB_CLOAK]) ability_unit_[AB_CLOAK] = u;
                    }
                    if (has_lockdown_tech && u->getEnergy() >= 100 && !ability_unit_[AB_LOCKDOWN]) ability_unit_[AB_LOCKDOWN] = u;
                    if (!ability_unit_[AB_NUKE_STRIKE]) ability_unit_[AB_NUKE_STRIKE] = u;
                    if (u->getOrder().getID() == BWAPI::Orders::NukeTrack) {
                        spat[21 * GRID_CELLS + px_to_cell(u->getOrderTargetPosition())] = 1.0f;
                    }
                } else if (id == 9) {
                    if (u->getEnergy() >= 100 && !ability_unit_[AB_DEFENSIVE_MATRIX]) ability_unit_[AB_DEFENSIVE_MATRIX] = u;
                    if (has_emp_tech && u->getEnergy() >= 100 && !ability_unit_[AB_EMP]) ability_unit_[AB_EMP] = u;
                    if (has_irradiate_tech && u->getEnergy() >= 75 && !ability_unit_[AB_IRRADIATE]) ability_unit_[AB_IRRADIATE] = u;
                } else if (id == 12) {
                    if (has_yamato_tech && u->getEnergy() >= 150 && !ability_unit_[AB_YAMATO]) ability_unit_[AB_YAMATO] = u;
                } else if (id == 67) {
                    if (u->getOrder().getID() != BWAPI::Orders::ArchonWarp) {
                        ++ht_count;
                        if (ht_count == 1) ability_unit_[AB_MORPH_ARCHON] = u;
                        else if (ht_count == 2) ability_ht2_ = u;
                    }
                    if (has_storm_tech && u->getEnergy() >= 75 && !ability_unit_[AB_PSIONIC_STORM]) ability_unit_[AB_PSIONIC_STORM] = u;
                    if (has_halluc_tech && u->getEnergy() >= 100 && !ability_unit_[AB_HALLUCINATION]) ability_unit_[AB_HALLUCINATION] = u;
                } else if (id == 61) {
                    if (u->getOrder().getID() != BWAPI::Orders::DarkArchonMeld) {
                        ++dt_count;
                        if (dt_count == 1) ability_unit_[AB_MORPH_DARK_ARCHON] = u;
                        else if (dt_count == 2) ability_dt2_ = u;
                    }
                } else if (id == 63) {
                    if (u->getEnergy() >= 50 && !ability_unit_[AB_FEEDBACK]) ability_unit_[AB_FEEDBACK] = u;
                    if (has_mc_tech && u->getEnergy() >= 150 && !ability_unit_[AB_MIND_CONTROL]) ability_unit_[AB_MIND_CONTROL] = u;
                    if (has_maelstrom_tech && u->getEnergy() >= 100 && !ability_unit_[AB_MAELSTROM]) ability_unit_[AB_MAELSTROM] = u;
                } else if (id == 71) {
                    if (has_recall_tech && u->getEnergy() >= 150 && !ability_unit_[AB_RECALL]) ability_unit_[AB_RECALL] = u;
                    if (has_stasis_tech && u->getEnergy() >= 100 && !ability_unit_[AB_STASIS]) ability_unit_[AB_STASIS] = u;
                } else if (id == 60) {
                    if (has_dweb_tech && u->getEnergy() >= 125 && !ability_unit_[AB_DISRUPTION_WEB]) ability_unit_[AB_DISRUPTION_WEB] = u;
                } else if (id == 2 && has_mine_tech && u->getSpiderMineCount() > 0 && !ability_unit_[AB_SPIDER_MINE]) {
                    ability_unit_[AB_SPIDER_MINE] = u;
                } else if (id == 45) {
                    if (has_ensnare_tech && u->getEnergy() >= 75 && !ability_unit_[AB_ENSNARE]) ability_unit_[AB_ENSNARE] = u;
                    if (has_broodling_tech && u->getEnergy() >= 150 && !ability_unit_[AB_BROODLING]) ability_unit_[AB_BROODLING] = u;
                    if (has_parasite_tech && u->getEnergy() >= 75 && !ability_unit_[AB_PARASITE]) ability_unit_[AB_PARASITE] = u;
                    if (!ability_unit_[AB_INFEST_CC]) ability_unit_[AB_INFEST_CC] = u;
                } else if (id == 46) {
                    if (u->getEnergy() >= 100 && !ability_unit_[AB_DARK_SWARM]) ability_unit_[AB_DARK_SWARM] = u;
                    if (has_plague_tech && u->getEnergy() >= 150 && !ability_unit_[AB_PLAGUE]) ability_unit_[AB_PLAGUE] = u;
                    if (has_consume_tech && !ability_unit_[AB_CONSUME]) ability_unit_[AB_CONSUME] = u;
                } else if ((id == 72 && cur_min >= 25) || (id == 83 && cur_min >= 15)) {
                    BWAPI::UnitType ft(id == 72 ? 73 : 85);
                    if (!ability_unit_[AB_TRAIN_FIGHTER] && u->getTrainingQueue().size() < 5 && u->canTrain(ft)) {
                        ability_unit_[AB_TRAIN_FIGHTER] = u;
                    }
                }
                if (is_burrowed) {
                    if (unit_toggle_ready(u)) {
                        if (!ability_unit_[AB_UNBURROW] || id == 103) ability_unit_[AB_UNBURROW] = u;
                    }
                } else if (id == 103 || (has_burrow_tech && is_burrowable_zerg_id(id))) {
                    if (unit_toggle_ready(u)) {
                        if (!ability_unit_[AB_BURROW] || id == 103) ability_unit_[AB_BURROW] = u;
                    }
                }
            }
            if (id == 35 || id == 38 || id == 43) {
                for (int ti = 0; ti < N_TRAIN; ++ti) {
                    if (TRAIN_RACE[ti] != race_id_) continue;
                    if (train_producer_[ti]) continue;
                    BWAPI::UnitType mut(TRAIN_VOCAB[ti]);
                    if (cur_min < mut.mineralPrice() || cur_gas < mut.gasPrice()) continue;
                    if (u->canMorph(mut)) {
                        train_producer_[ti] = u;
                        train_q_len[ti] = 0;
                    }
                }
            }
        }
    }

    // 2. Visible enemies, spell units, and resources
    for (BWAPI::Unit u : BWAPI::Broodwar->getAllUnits()) {
        if (!u || !u->exists() || !u->isVisible()) continue;
        BWAPI::Player p = u->getPlayer();
        if (p == self) continue;
        BWAPI::UnitType ut = u->getType();
        int id = ut.getID();
        int cell = px_to_cell(u->getPosition());

        if (id == BWAPI::UnitTypes::Spell_Dark_Swarm.getID()) {
            spat[22 * GRID_CELLS + cell] = 1.0f;
            continue;
        }
        if (id == BWAPI::UnitTypes::Spell_Disruption_Web.getID()) {
            spat[21 * GRID_CELLS + cell] = 1.0f;
            continue;
        }
        if (ut.isResourceContainer()) {
            vis_resources.push_back(u);
            float rval = float(u->getResources()) / 1500.0f;
            live_res_grid[cell] = std::min(1.0f, live_res_grid[cell] + std::max(0.05f, rval));
            if (is_geyser_id(id)) {
                posm[4 * GRID_CELLS + cell] = 1;
                has_geyser = true;
            }
            continue;
        }
        if (enemy && p == enemy) {
            if (opp_race_ < 0) {
                int r = race_to_nova_id(ut.getRace());
                if (r >= 0) opp_race_ = r;
            }
            if ((u->isCloaked() || u->isBurrowed()) && !u->isDetected()) continue;
            vis_enemies.push_back(u);
            spat[11 * GRID_CELLS + cell] += 1.0f;
            if (ut.isFlyer()) spat[19 * GRID_CELLS + cell] = std::min(1.0f, spat[19 * GRID_CELLS + cell] + 0.25f);
            if (!first_en_any) first_en_any = u;
            if (ut.isBuilding()) {
                ++vis_enemy_bldgs;
                last_seen_enemy_bldg_[cell] = 1;
                if (!first_en_infest && id == 106 && u->isCompleted() && u->getHitPoints() * 2 < ut.maxHitPoints()) {
                    first_en_infest = u;
                }
            } else {
                ++vis_enemy_combat;
                if (!first_en_non_bldg) first_en_non_bldg = u;
                if (!first_en_org && ut.isOrganic()) first_en_org = u;
                if (!first_en_mech && ut.isMechanical()) first_en_mech = u;
                if (!first_en_brood && !ut.isFlyer() && !ut.isRobotic() && id != 35 && id != 36) first_en_brood = u;
                if (!first_en_mc && id != 73 && id != 85 && id != 35 && id != 36) first_en_mc = u;
                if (!first_en_energy && (u->getEnergy() > 0 || ut.isSpellcaster())) first_en_energy = u;
            }
            if (id == 1 && u->getOrder().getID() == BWAPI::Orders::NukeTrack) {
                spat[21 * GRID_CELLS + px_to_cell(u->getOrderTargetPosition())] = 1.0f;
            }
        }
    }
    for (BWAPI::Bullet b : BWAPI::Broodwar->getBullets()) {
        if (!b || !b->exists()) continue;
        if (b->getType() == BWAPI::BulletTypes::Psionic_Storm) {
            spat[21 * GRID_CELLS + px_to_cell(b->getPosition())] = 1.0f;
        }
    }

    if (!has_build_depot && (race_id_ == 0 || own_depot_positions.empty() || base_spots_.empty())) {
        for (int cy = 0; cy < GRID_SIDE; ++cy) {
            int ty0 = (cy * map_h_) / GRID_SIDE;
            for (int cx = 0; cx < GRID_SIDE; ++cx) {
                int tx0 = (cx * map_w_) / GRID_SIDE;
                int cell = cy * GRID_SIDE + cx;
                if (spat[4 * GRID_CELLS + cell] <= 0.25f) continue;
                static constexpr int OFF[6][2] = {{0, 0}, {0, 1}, {-1, 0}, {1, 0}, {0, -1}, {0, 2}};
                bool dep_ok = false;
                for (int k = 0; k < 6; ++k) {
                    int tx = tx0 + OFF[k][0], ty = ty0 + OFF[k][1];
                    if (tx < 0 || ty < 0 || tx + d_pw > map_w_ || ty + d_ph > map_h_) continue;
                    if (BWAPI::Broodwar->canBuildHere(BWAPI::TilePosition(tx, ty), depot_ut, nullptr, true)) {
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

    float unclaimed_res_cells = 0.0f;
    for (int i = 0; i < GRID_CELLS; ++i) {
        if (cell_is_vis[i]) remembered_resources_[i] = live_res_grid[i];
        float rmem = remembered_resources_[i];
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
                    if (spat[17 * GRID_CELLS + ny * GRID_SIDE + nx] > 0.5f) { has_near_dep = true; break; }
                }
            }
            if (!has_near_dep) unclaimed_res_cells += 1.0f;
        }
    }

    float minerals_near_own_bases = 0.0f;
    for (BWAPI::Unit u : vis_resources) {
        if (!is_mineral_id(u->getType().getID())) continue;
        for (const BWAPI::Position& dp : own_depot_positions) {
            int64_t dx = u->getPosition().x - dp.x;
            int64_t dy = u->getPosition().y - dp.y;
            if (dx * dx + dy * dy <= 384LL * 384LL) {
                minerals_near_own_bases += float(u->getResources());
                break;
            }
        }
    }

    for (int ch = 8; ch < 12; ++ch) {
        float* p = spat + ch * GRID_CELLS;
        for (int i = 0; i < GRID_CELLS; ++i) {
            if (p[i] > 0.0f) p[i] = std::log1p(p[i]) * 0.5f;
        }
    }
    int last_seen_bldg_cells = 0;
    for (int i = 0; i < GRID_CELLS; ++i) {
        uint8_t ls = last_seen_enemy_bldg_[i];
        spat[15 * GRID_CELLS + i] = ls ? 1.0f : 0.0f;
        spat[16 * GRID_CELLS + i] = fog_staleness_[i];
        if (ls) ++last_seen_bldg_cells;
    }

    auto by_dist = [&](BWAPI::Unit a, BWAPI::Unit b) {
        int64_t da = int64_t(a->getPosition().x - own_start_.x) * (a->getPosition().x - own_start_.x)
                   + int64_t(a->getPosition().y - own_start_.y) * (a->getPosition().y - own_start_.y);
        int64_t db = int64_t(b->getPosition().x - own_start_.x) * (b->getPosition().x - own_start_.x)
                   + int64_t(b->getPosition().y - own_start_.y) * (b->getPosition().y - own_start_.y);
        return da < db;
    };
    std::sort(own_workers.begin(), own_workers.end(), [&](BWAPI::Unit a, BWAPI::Unit b) {
        bool ia = is_unit_idle(a), ib = is_unit_idle(b);
        if (ia != ib) return ia;
        return by_dist(a, b);
    });
    constexpr int COMBAT_CAP = 64;
    std::vector<BWAPI::Unit> prio_cb, reg_cb;
    prio_cb.reserve(own_combat.size()); reg_cb.reserve(own_combat.size());
    for (BWAPI::Unit u : own_combat) {
        int uid = u->getType().getID();
        bool is_p = is_priority_combat_id(uid) || (!u->getLoadedUnits().empty());
        if (is_p) prio_cb.push_back(u);
        else reg_cb.push_back(u);
    }
    std::sort(prio_cb.begin(), prio_cb.end(), [&](BWAPI::Unit a, BWAPI::Unit b) { return by_dist(b, a); });
    std::sort(reg_cb.begin(), reg_cb.end(), [&](BWAPI::Unit a, BWAPI::Unit b) { return by_dist(b, a); });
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
    for (BWAPI::Unit u : reg_cb) own_combat.push_back(u);

    constexpr int ENEMY_CAP = 36;
    std::vector<BWAPI::Unit> prio_en, reg_en;
    prio_en.reserve(vis_enemies.size()); reg_en.reserve(vis_enemies.size());
    for (BWAPI::Unit u : vis_enemies) {
        int uid = u->getType().getID();
        bool is_p = is_priority_combat_id(uid) || u->isCloaked() || u->isBurrowed() ||
                    (u->getEnergy() > 0 && !u->getType().isBuilding());
        if (is_p) prio_en.push_back(u);
        else reg_en.push_back(u);
    }
    std::sort(prio_en.begin(), prio_en.end(), by_dist);
    std::sort(reg_en.begin(), reg_en.end(), by_dist);
    int en_prio_keep = std::min((int)prio_en.size(), ENEMY_CAP / 2);
    vis_enemies.clear();
    for (int k = 0; k < en_prio_keep; ++k) vis_enemies.push_back(prio_en[k]);
    for (BWAPI::Unit u : reg_en) {
        if ((int)vis_enemies.size() >= ENEMY_CAP) break;
        vis_enemies.push_back(u);
    }
    std::sort(own_gas_bldgs.begin(), own_gas_bldgs.end(), by_dist);
    if (!own_depot_positions.empty() && vis_resources.size() > 1) {
        std::vector<std::vector<BWAPI::Unit>> base_res(own_depot_positions.size());
        std::vector<BWAPI::Unit> other_res;
        for (BWAPI::Unit u : vis_resources) {
            int best_bi = -1;
            int64_t best_d2 = 448LL * 448LL;
            for (size_t bi = 0; bi < own_depot_positions.size(); ++bi) {
                int64_t dx = u->getPosition().x - own_depot_positions[bi].x;
                int64_t dy = u->getPosition().y - own_depot_positions[bi].y;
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
                if (round < br.size()) { vis_resources.push_back(br[round]); any_added = true; }
            }
        }
        for (BWAPI::Unit u : other_res) vis_resources.push_back(u);
    } else {
        std::sort(vis_resources.begin(), vis_resources.end(), by_dist);
    }
    std::sort(own_bldgs.begin(), own_bldgs.end(), by_dist);

    int n_ent = 0;
    auto push_ent = [&](BWAPI::Unit u, int rel_owner) {
        if (n_ent >= MAX_ENT) return;
        ent_ptrs_[n_ent] = u;
        emask[n_ent] = 1;
        BWAPI::UnitType ut = u->getType();
        int id = ut.getID();
        bool comp = u->isCompleted();
        bool is_wk = is_worker_id(id);
        bool is_bl = ut.isBuilding();
        bool is_mineral = is_mineral_id(id);
        bool is_res = is_mineral || (rel_owner == 0 && comp && is_gas_bldg_id(id));
        bool is_burrowed = u->isBurrowed();
        bool is_egg = (id == 35 || id == 36 || id == 59 || id == 97);
        bool can_move = ut.canMove() && !is_bl && !is_egg && !is_burrowed;
        bool busy_builder = (rel_owner == 0 && is_wk && (is_worker_busy_building(u) || u->getOrder().getID() == BWAPI::Orders::HarvestGas));
        bool can_attack = (ut.canAttack() || id == 72 || id == 83) && !(id == 103 && !is_burrowed);
        if (rel_owner == 0) {
            if (is_wk && comp && !is_burrowed && !busy_builder && (idle_workers == 0 || is_unit_idle(u))) wmask[n_ent] = 1;
            if (can_move && comp && !busy_builder) mmask[n_ent] = 1;
            if (can_move && comp && !is_wk && can_attack) cmask[n_ent] = 1;
        } else if (rel_owner == 1) {
            nmask[n_ent] = 1;
        }
        if (is_res) rmask[n_ent] = 1;

        BWAPI::Position pos = u->getPosition();
        float* f = ents + n_ent * ENT_DIM;
        f[0] = (rel_owner == 0) ? 1.0f : 0.0f;
        f[1] = (rel_owner == 1) ? 1.0f : 0.0f;
        f[2] = (rel_owner == 2) ? 1.0f : 0.0f;
        f[3] = float(id) / 228.0f;
        f[4] = float(pos.x) / float(std::max(1, map_w_ * 32));
        f[5] = float(pos.y) / float(std::max(1, map_h_ * 32));
        f[6] = float(pos.x - own_start_.x) / float(std::max(1, map_w_ * 32));
        f[7] = float(pos.y - own_start_.y) / float(std::max(1, map_h_ * 32));
        if (is_mineral || is_geyser_id(id) || is_gas_bldg_id(id)) {
            float rscale = is_mineral ? 1500.0f : 5000.0f;
            f[8] = std::clamp(float(u->getResources()) / rscale, 0.0f, 1.0f);
        } else {
            float max_hp = std::max(1.0f, float(ut.maxHitPoints()));
            f[8] = std::clamp(float(u->getHitPoints()) / max_hp, 0.0f, 1.0f);
        }
        float max_sh = ut.maxShields() > 0 ? float(ut.maxShields()) : 1.0f;
        f[9] = ut.maxShields() > 0 ? std::clamp(float(u->getShields()) / max_sh, 0.0f, 1.0f) : 0.0f;
        // OpenBW initializes u->energy = 50 on all units; BWAPI returns 0 for non-spellcasters.
        float u_energy = ut.isSpellcaster() ? float(u->getEnergy()) : 50.0f;
        f[10] = std::clamp(u_energy / 200.0f, 0.0f, 1.0f);
        f[11] = comp ? 1.0f : 0.0f;
        f[12] = is_unit_idle(u) ? 1.0f : 0.0f;
        f[13] = is_wk ? 1.0f : 0.0f;
        f[14] = (can_move && !is_wk && id != 42) ? 1.0f : 0.0f;
        f[15] = is_bl ? 1.0f : 0.0f;
        f[16] = (u->isCarryingMinerals() || u->isCarryingGas()) ? 1.0f : 0.0f;
        f[17] = (u->getGroundWeaponCooldown() > 0 || u->getAirWeaponCooldown() > 0) ? 1.0f : 0.0f;
        f[18] = ut.isFlyer() ? 1.0f : 0.0f;
        f[19] = std::log1p(unit_material_value(ut)) * 0.15f;
        f[20] = float(classify_order_cat(u));
        int wbi = (rel_owner == 0 && is_wk) ? worker_inflight_build_idx(u) : -1;
        f[21] = (wbi >= 0) ? 1.0f : 0.0f;
        f[22] = float(wbi >= 0 ? (wbi + 1) : 0);
        f[23] = float(std::clamp(id, 0, 231));
        f[24] = u->isCloaked() ? 1.0f : 0.0f;
        f[25] = is_burrowed ? 1.0f : 0.0f;
        f[26] = u->isDetected() ? 1.0f : 0.0f;
        f[27] = u->isHallucination() ? 1.0f : 0.0f;
        float cargo_f = 0.0f;
        if (ut.spaceProvided() > 0) {
            int used_sp = ut.spaceProvided() - u->getSpaceRemaining();
            cargo_f = std::clamp(float(used_sp) / float(ut.spaceProvided()), 0.0f, 1.0f);
        }
        f[28] = cargo_f;
        float ammo_f = 0.0f;
        if (id == 2) ammo_f = std::clamp(float(u->getSpiderMineCount()) / 3.0f, 0.0f, 1.0f);
        else if (id == 83) ammo_f = std::clamp(float(u->getScarabCount()) / 10.0f, 0.0f, 1.0f);
        else if (id == 72) ammo_f = std::clamp(float(u->getInterceptorCount()) / 8.0f, 0.0f, 1.0f);
        else if (id == 108) ammo_f = u->hasNuke() ? 1.0f : (u->isTraining() ? 0.5f : 0.0f);
        f[29] = ammo_f;
        f[30] = (u->getStimTimer() > 0 ? 0.5f : 0.0f) + (u->getDefenseMatrixPoints() > 0 ? 0.5f : 0.0f);
        f[31] = (u->isLockedDown() || u->isStasised() || u->isMaelstrommed()) ? 1.0f : 0.0f;
        f[32] = (u->isPlagued() || u->isIrradiated() || u->isEnsnared() ||
                 u->isBlind() || u->isParasited() || u->getAcidSporeCount() > 0) ? 1.0f : 0.0f;
        f[33] = (is_bl && u->isLifted()) ? 1.0f : 0.0f;
        float bbusy = 0.0f;
        if (is_bl) {
            int qn = (int)u->getTrainingQueue().size();
            if (qn == 0 && u->isMorphing()) qn = 1;
            bbusy = std::clamp(float(qn) / 5.0f + ((u->isResearching() || u->isUpgrading()) ? 0.5f : 0.0f), 0.0f, 1.0f);
        }
        f[34] = bbusy;
        f[35] = (is_bl && (u->getAddon() != nullptr || (id == 134 && u->getNydusExit() != nullptr))) ? 1.0f : 0.0f;
        ++n_ent;
    };

    auto push_up_to = [&](const std::vector<BWAPI::Unit>& v, int rel, int cap) {
        int k = 0;
        for (BWAPI::Unit u : v) {
            if (k >= cap || n_ent >= MAX_ENT) break;
            push_ent(u, rel);
            ++k;
        }
    };
    push_up_to(own_workers, 0, 44);
    push_up_to(own_combat, 0, 64);
    push_up_to(vis_enemies, 1, 36);
    push_up_to(own_gas_bldgs, 0, 8);
    push_up_to(vis_resources, 2, 18);
    push_up_to(own_bldgs, 0, MAX_ENT - n_ent);
    ent_count_ = n_ent;

    amask[ACT_NOOP] = 1;
    bool any_wk = false, any_mob = false, any_res = false, any_en = false;
    for (int i = 0; i < n_ent; ++i) {
        if (wmask[i]) any_wk = true;
        if (mmask[i]) any_mob = true;
        if (rmask[i]) any_res = true;
        if (nmask[i]) any_en = true;
    }
    if (!any_wk && idle_workers > 0) {
        for (int i = 0; i < n_ent; ++i) {
            BWAPI::Unit u = ent_ptrs_[i];
            if (u && u->exists() && u->getPlayer() == self && is_worker_id(u->getType().getID()) &&
                u->isCompleted() && !is_worker_busy_building(u)) {
                wmask[i] = 1;
                any_wk = true;
            }
        }
    }
    bool need_gather = (idle_workers > 0);
    if (!need_gather && !own_gas_bldgs.empty()) {
        for (BWAPI::Unit gb : own_gas_bldgs) {
            int gas_on = 0;
            for (BWAPI::Unit wu : own_workers) {
                auto oid = wu->getOrder().getID();
                bool is_g = (oid == BWAPI::Orders::MoveToGas || oid == BWAPI::Orders::WaitForGas ||
                             oid == BWAPI::Orders::HarvestGas || oid == BWAPI::Orders::ReturnGas ||
                             (oid == BWAPI::Orders::Harvest1 && wu->getOrderTarget() == gb));
                if (is_g) {
                    int64_t dx = wu->getPosition().x - gb->getPosition().x;
                    int64_t dy = wu->getPosition().y - gb->getPosition().y;
                    if (wu->getOrderTarget() == gb || dx * dx + dy * dy <= 448LL * 448LL) ++gas_on;
                }
            }
            if (gas_on < 3) { need_gather = true; break; }
        }
    }
    if (!need_gather && own_depot_positions.size() >= 2 && own_workers.size() >= 8) {
        for (const BWAPI::Position& dp : own_depot_positions) {
            bool has_local_min = false;
            for (BWAPI::Unit ru : vis_resources) {
                if (!is_mineral_id(ru->getType().getID())) continue;
                int64_t dx = ru->getPosition().x - dp.x;
                int64_t dy = ru->getPosition().y - dp.y;
                if (dx * dx + dy * dy <= 384LL * 384LL) { has_local_min = true; break; }
            }
            if (!has_local_min) continue;
            int local_min_wk = 0;
            for (BWAPI::Unit wu : own_workers) {
                auto oid = wu->getOrder().getID();
                if (oid == BWAPI::Orders::MoveToMinerals || oid == BWAPI::Orders::WaitForMinerals ||
                    oid == BWAPI::Orders::MiningMinerals || oid == BWAPI::Orders::ReturnMinerals) {
                    int64_t dx = wu->getPosition().x - dp.x;
                    int64_t dy = wu->getPosition().y - dp.y;
                    if (dx * dx + dy * dy <= 384LL * 384LL) ++local_min_wk;
                }
            }
            if (local_min_wk < 6) { need_gather = true; break; }
        }
    }
    if (any_wk && any_res && need_gather) amask[ACT_GATHER] = 1;

    float sup_u = float(self->supplyUsed()) * 0.5f;
    float sup_a = std::min(200.0f, float(self->supplyTotal()) * 0.5f);
    int num_bases = std::max(1, (int)own_depot_positions.size());
    int max_workers = std::min(70, 24 * num_bases);
    int tot_workers = (int)own_workers.size() + queued_workers;

    for (int ti = 0; ti < N_TRAIN; ++ti) {
        if (!train_producer_[ti]) continue;
        if ((ti == 0 || ti == 12 || ti == 24) && tot_workers >= max_workers) continue;
        if (ti == 19 && (observer_cnt + queued_observers) >= 4) continue;
        argm[0 * ARG_DIM + ti] = 1;
        amask[ACT_TRAIN] = 1;
    }
    if (any_free_worker) {
        auto check_build_idx = [&](int bi) {
            BWAPI::UnitType ut(BUILD_VOCAB[bi]);
            if (cur_min < ut.mineralPrice() || cur_gas < ut.gasPrice()) return;
            int tot_b = (int)std::lround(completed_build_counts[bi] + pending_build_counts[bi]);
            if (bi == 4 || bi == 11 || bi == 18 || bi == 21 || bi == 22 || bi == 23 || bi == 24 ||
                bi == 28 || bi == 30 || bi == 32 || bi == 33 || bi == 34 || bi == 35 || bi == 37 || bi == 38) {
                if (tot_b >= 1) return;
            }
            if (bi == 5 || bi == 6 || bi == 9 || bi == 16 || bi == 19 || bi == 29 || bi == 36) {
                if (tot_b >= 2) return;
            }
            if (bi == 2 || bi == 14 || bi == 27) {
                if ((int)own_workers.size() < 8) return;
            }
            if (bi == 1) {
                float pend_sup = 8.0f * pending_build_counts[1];
                if (sup_a >= 199.5f || (sup_a + pend_sup - sup_u) > 12.0f) return;
            } else if (bi == 13) {
                float pend_sup = 8.0f * pending_build_counts[13];
                bool need_sup = (sup_a < 199.5f && (sup_a + pend_sup - sup_u) <= 12.0f);
                if (!need_sup && powered_cells_cnt >= 4) return;
            }
            if (bi == 7 || bi == 17) {
                if (tot_b >= 2 * num_bases) return;
            } else if (bi == 31) {
                if (tot_b + zerg_morphed_def_cnt >= 2 * num_bases) return;
                if ((completed_build_counts[28] + pending_build_counts[28]) < 1.0f && (int)own_workers.size() < 8) return;
            }
            if (!BWAPI::Broodwar->canMake(ut, any_free_worker)) return;
            bool pos_ok = false;
            if (is_gas_bldg_id(ut.getID())) pos_ok = has_geyser;
            else if (is_depot_id(ut.getID())) pos_ok = has_build_depot;
            else if (ut.requiresPsi()) pos_ok = has_build_pylon;
            else if (ut.requiresCreep()) pos_ok = has_build_creep;
            else pos_ok = has_build_std;
            if (pos_ok) { argm[1 * ARG_DIM + bi] = 1; amask[ACT_BUILD] = 1; }
        };
        if (race_id_ == 1) { for (int bi = 0; bi < 12; ++bi) check_build_idx(bi); }
        else if (race_id_ == 2) { for (int bi = 12; bi < 26; ++bi) check_build_idx(bi); check_build_idx(37); check_build_idx(38); }
        else { for (int bi = 26; bi <= 36; ++bi) check_build_idx(bi); }
    }
    for (int mi = 0; mi < N_ADDON_MORPH; ++mi) {
        if (ADDON_MORPH_RACE[mi] != race_id_) continue;
        if (morph_producer_[mi]) { argm[2 * ARG_DIM + mi] = 1; amask[ACT_MORPH_ADDON] = 1; }
    }
    for (int ri = 0; ri < N_TECH; ++ri) {
        if (TECH_RACE[ri] != race_id_) continue;
        if (res_producer_[ri]) { argm[3 * ARG_DIM + ri] = 1; amask[ACT_RESEARCH_UPG] = 1; }
    }
    for (int ui = 0; ui < N_UPG; ++ui) {
        if (UPG_RACE[ui] != race_id_) continue;
        int slot = N_TECH + ui;
        if (res_producer_[slot]) { argm[3 * ARG_DIM + slot] = 1; amask[ACT_RESEARCH_UPG] = 1; }
    }
    if (any_mob) {
        amask[ACT_MOVE] = 1;
        amask[ACT_ATTACK_MOVE] = 1;
        if (any_en) amask[ACT_ATTACK_UNIT] = 1;
    }

    // Abilities
    if (ht_count < 2) ability_unit_[AB_MORPH_ARCHON] = nullptr;
    if (dt_count < 2) ability_unit_[AB_MORPH_DARK_ARCHON] = nullptr;
    if (!has_ready_nuke) ability_unit_[AB_NUKE_STRIKE] = nullptr;
    if (!has_build_std) ability_unit_[AB_LAND] = nullptr;
    if (!has_build_creep) ability_unit_[AB_NYDUS_EXIT] = nullptr;
    if (!open_transports.empty()) {
        std::stable_sort(open_transports.begin(), open_transports.end(), [](BWAPI::Unit a, BWAPI::Unit b) {
            return (a->getType().getID() != 125) && (b->getType().getID() == 125);
        });
        for (BWAPI::Unit tr : open_transports) {
            BWAPI::Unit loadable = nullptr;
            int64_t best_d2 = 1LL << 60;
            BWAPI::Position tpos = tr->getPosition();
            for (BWAPI::Unit cu : own_combat) {
                if (unit_can_load_target_bw(tr, cu)) {
                    int64_t dx = cu->getPosition().x - tpos.x, dy = cu->getPosition().y - tpos.y;
                    int64_t d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) { best_d2 = d2; loadable = cu; }
                }
            }
            if (!loadable) {
                for (BWAPI::Unit wu : own_workers) {
                    if (!is_worker_busy_building(wu) && unit_can_load_target_bw(tr, wu)) {
                        int64_t dx = wu->getPosition().x - tpos.x, dy = wu->getPosition().y - tpos.y;
                        int64_t d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; loadable = wu; }
                    }
                }
            }
            if (loadable) {
                ability_unit_[AB_LOAD] = tr;
                ability_target_[AB_LOAD] = loadable;
                break;
            }
        }
    }
    if (first_linked_nydus && first_own_ground) {
        ability_unit_[AB_ENTER_NYDUS] = first_own_ground;
        ability_target_[AB_ENTER_NYDUS] = first_linked_nydus;
    }
    BWAPI::Unit follow_tgt = nullptr;
    if (ability_unit_[AB_FOLLOW]) {
        for (BWAPI::Unit cu : own_combat) {
            if (cu != ability_unit_[AB_FOLLOW] && cu->isCompleted()) { follow_tgt = cu; break; }
        }
        if (!follow_tgt) {
            for (BWAPI::Unit wu : own_workers) {
                if (wu != ability_unit_[AB_FOLLOW] && wu->isCompleted()) { follow_tgt = wu; break; }
            }
        }
    }
    BWAPI::Unit rally_tgt = !vis_resources.empty() ? vis_resources[0] : first_own_non_bldg;
    ability_target_[AB_REPAIR] = first_damaged_mech;
    ability_target_[AB_RECHARGE_SHIELDS] = first_damaged_shield;
    ability_target_[AB_CONSUME] = first_own_consumable;
    ability_target_[AB_DEFENSIVE_MATRIX] = first_own_non_bldg;
    ability_target_[AB_RESTORATION] = first_own_debuffed;
    ability_target_[AB_HALLUCINATION] = first_own_halluc;
    ability_target_[AB_FOLLOW] = follow_tgt;
    ability_target_[AB_RALLY_UNIT] = rally_tgt;
    ability_target_[AB_IRRADIATE] = first_en_org;
    ability_target_[AB_LOCKDOWN] = first_en_mech;
    ability_target_[AB_YAMATO] = first_en_any;
    ability_target_[AB_BROODLING] = first_en_brood;
    ability_target_[AB_PARASITE] = first_en_non_bldg;
    ability_target_[AB_INFEST_CC] = first_en_infest;
    ability_target_[AB_FEEDBACK] = first_en_energy;
    ability_target_[AB_MIND_CONTROL] = first_en_mc;
    ability_target_[AB_OPTICAL_FLARE] = first_en_non_bldg;

    bool any_ab = false;
    for (int ab = 0; ab < N_ABILITY; ++ab) {
        if (!ability_unit_[ab]) continue;
        if (is_toggle_ability(ab) && cur_frame < ability_toggle_cd_until_) continue;
        if ((ab == AB_RALLY_POS || ab == AB_RALLY_UNIT) && cur_frame < ability_rally_cd_until_) continue;
        if ((ab == AB_HOLD || ab == AB_STOP) && cur_frame < ability_stance_cd_until_) continue;
        if (ab == AB_LAND && cur_frame < ability_land_cd_until_) continue;
        if (is_cancel_ability(ab) && cur_frame < ability_cancel_cd_until_) continue;
        if (ab == AB_REPAIR && cur_frame < ability_repair_cd_until_) continue;
        if ((is_own_tgt_ability(ab) || is_enemy_tgt_ability(ab)) && !ability_target_[ab]) continue;
        argm[4 * ARG_DIM + ab] = 1;
        any_ab = true;
    }
    if (any_ab) amask[ACT_ABILITY] = 1;

    // Pack globals[0..314]
    glob[0] = std::log1p(std::max(0.0f, float(cur_min))) * 0.15f;
    glob[1] = std::log1p(std::max(0.0f, float(cur_gas))) * 0.15f;
    glob[2] = std::log1p(std::max(0.0f, float(self->gatheredMinerals()))) * 0.12f;
    glob[3] = std::log1p(std::max(0.0f, float(self->gatheredGas()))) * 0.12f;
    glob[4] = sup_u / 200.0f;
    glob[5] = sup_a / 200.0f;
    glob[6] = std::clamp((sup_a - sup_u) / 16.0f, -1.0f, 2.0f);
    glob[7] = (sup_a < 199.5f && sup_u >= sup_a) ? 1.0f : 0.0f;
    glob[8] = float(cur_frame) / float(REF_MAX_FRAMES);
    glob[9 + race_id_] = 1.0f;
    if (opp_race_ >= 0 && opp_race_ < 3) glob[12 + opp_race_] = 1.0f;
    glob[15] = float(own_start_.x) / float(std::max(1, map_w_ * 32));
    glob[16] = float(own_start_.y) / float(std::max(1, map_h_ * 32));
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
    for (int k = 0; k < 56; ++k) glob[40 + k] = std::log1p(type_counts[k]) * 0.35f;
    for (int bi = 0; bi < N_BUILD; ++bi) glob[96 + bi] = std::log1p(pending_build_counts[bi]) * 0.5f;
    for (int ri = 0; ri < 12; ++ri) {
        BWAPI::TechType tt(TECH_VOCAB[ri]);
        glob[135 + ri] = self->hasResearched(tt) ? 1.0f : (self->isResearching(tt) ? 0.5f : 0.0f);
    }
    for (int ui = 0; ui < 24; ++ui) {
        BWAPI::UpgradeType upg(UPG_VOCAB[ui]);
        float lv = float(self->getUpgradeLevel(upg)) / 3.0f;
        if (self->isUpgrading(upg)) lv += 0.15f;
        glob[147 + ui] = std::min(1.0f, lv);
    }
    for (int k = 0; k < HIST_LEN; ++k) {
        glob[171 + k] = float(hist_act_[k]);
        glob[175 + k] = float(hist_arg_[k]);
    }
    glob[179] = std::log1p(float(in_flight_builders)) * 0.5f;
    glob[180] = std::log1p(float(under_constr_bldgs)) * 0.5f;
    glob[181] = float(vis_cells_cnt) / float(GRID_CELLS);
    glob[182] = float(exp_cells_cnt) / float(GRID_CELLS);
    glob[183] = std::log1p(float(last_seen_bldg_cells)) * 0.35f;
    for (int bi = 0; bi < N_BUILD; ++bi) {
        glob[192 + bi] = std::log1p(completed_build_counts[bi]) * 0.5f;
        glob[231 + bi] = (completed_build_counts[bi] + pending_build_counts[bi] > 0.0f) ? 1.0f : 0.0f;
    }
    glob[270] = std::log1p(minerals_near_own_bases) * 0.1f;
    glob[271] = std::min(2.0f, unclaimed_res_cells / 16.0f);
    int step_cnt = cur_frame / std::max(1, step_frames_);
    glob[272] = float(step_cnt % 1024);
    float phase = 6.2831853f * float(cur_frame) / 43200.0f;
    glob[273] = std::sin(phase);
    glob[274] = std::cos(phase);
    glob[275] = float(step_frames_) / 24.0f;
    for (int ri = 12; ri < N_TECH; ++ri) {
        if (ri == 24) { glob[276 + (ri - 12)] = 0.0f; continue; }  // Parasite is default-available (tech_researched==0 in OpenBW)
        BWAPI::TechType tt(TECH_VOCAB[ri]);
        glob[276 + (ri - 12)] = self->hasResearched(tt) ? 1.0f : (self->isResearching(tt) ? 0.5f : 0.0f);
    }
    for (int ui = 24; ui < N_UPG; ++ui) {
        BWAPI::UpgradeType upg(UPG_VOCAB[ui]);
        float lv = float(self->getUpgradeLevel(upg)) / 3.0f;
        if (self->isUpgrading(upg)) lv += 0.15f;
        glob[289 + (ui - 24)] = std::min(1.0f, lv);
    }
}

bool NovaAIModule::execute_action(const int32_t act_row[6]) {
    BWAPI::Player self = BWAPI::Broodwar->self();
    int cur_frame = BWAPI::Broodwar->getFrameCount();

    int act = act_row[0];
    int arg = act_row[1];
    int u_idx = act_row[2];
    int t_idx = act_row[3];
    int cell = std::clamp((int)act_row[4], 0, GRID_CELLS - 1);
    int group_mode = std::clamp((int)act_row[5], 0, 3);

    for (int k = HIST_LEN - 1; k > 0; --k) {
        hist_act_[k] = hist_act_[k - 1];
        hist_arg_[k] = hist_arg_[k - 1];
    }
    hist_act_[0] = std::clamp(act, 0, NUM_ACTS);
    bool uses_arg = (act == ACT_TRAIN || act == ACT_BUILD || act == ACT_MORPH_ADDON || act == ACT_RESEARCH_UPG || act == ACT_ABILITY);
    hist_arg_[0] = uses_arg ? std::clamp(arg, 0, ARG_DIM - 1) : ARG_DIM;

    if (act == ACT_NOOP) return true;

    auto get_ent = [&](int idx) -> BWAPI::Unit {
        if (idx < 0 || idx >= ent_count_) return nullptr;
        BWAPI::Unit u = ent_ptrs_[idx];
        if (!u || !u->exists()) return nullptr;
        return u;
    };

    switch (act) {
        case ACT_GATHER: {
            BWAPI::Unit w = get_ent(u_idx);
            BWAPI::Unit res = get_ent(t_idx);
            if (!w || w->getPlayer() != self || !is_worker_id(w->getType().getID()) || !res) return false;
            std::vector<std::vector<BWAPI::Unit>> chunks;
            collect_unit_groups(w, group_mode, true, chunks);
            auto issue_gather_grp = [&](const std::vector<BWAPI::Unit>& grp, BWAPI::Unit tgt_res) -> bool {
                if (grp.empty() || !tgt_res || !tgt_res->exists()) return false;
                bool tgt_is_min = !is_gas_bldg_id(tgt_res->getType().getID());
                BWAPI::Position rpos = tgt_res->getPosition();
                BWAPI::Unitset us;
                bool any_valid = false;
                for (BWAPI::Unit gu : grp) {
                    if (!gu || !gu->exists()) continue;
                    auto oid = gu->getOrder().getID();
                    if (oid == BWAPI::Orders::HarvestGas) continue;
                    any_valid = true;
                    if (tgt_is_min &&
                        (oid == BWAPI::Orders::MoveToMinerals || oid == BWAPI::Orders::WaitForMinerals ||
                         oid == BWAPI::Orders::MiningMinerals || oid == BWAPI::Orders::ReturnMinerals)) {
                        int64_t dx = gu->getPosition().x - rpos.x;
                        int64_t dy = gu->getPosition().y - rpos.y;
                        if (dx * dx + dy * dy <= 288LL * 288LL) continue;
                    }
                    us.insert(gu);
                }
                if (us.empty()) return any_valid;
                return us.gather(tgt_res) || us.rightClick(tgt_res);
            };
            // Match nova_env.cpp exact 3-worker gas cap + overflow redirect to nearest visible mineral patch!
            if (is_gas_bldg_id(res->getType().getID())) {
                std::vector<BWAPI::Unit> existing_gas;
                BWAPI::Position rpos = res->getPosition();
                for (BWAPI::Unit u : self->getUnits()) {
                    if (!u || !u->exists() || !u->isCompleted() || u->isLoaded()) continue;
                    if (!is_worker_id(u->getType().getID())) continue;
                    auto oid = u->getOrder().getID();
                    bool is_g = (oid == BWAPI::Orders::MoveToGas || oid == BWAPI::Orders::WaitForGas ||
                                 oid == BWAPI::Orders::HarvestGas || oid == BWAPI::Orders::ReturnGas ||
                                 (oid == BWAPI::Orders::Harvest1 && u->getOrderTarget() == res));
                    if (!is_g) continue;
                    int64_t dx = u->getPosition().x - rpos.x;
                    int64_t dy = u->getPosition().y - rpos.y;
                    if (u->getOrderTarget() == res || (dx * dx + dy * dy <= 448LL * 448LL)) {
                        existing_gas.push_back(u);
                    }
                }
                int cur_gas_on_res = (int)existing_gas.size();
                int gas_slots = std::max(0, 3 - cur_gas_on_res);
                auto is_existing_gas = [&](BWAPI::Unit gu) {
                    return std::find(existing_gas.begin(), existing_gas.end(), gu) != existing_gas.end();
                };
                int kept_existing = 0;
                std::vector<BWAPI::Unit> gas_grp, ovf_grp;
                gas_grp.reserve(3);
                ovf_grp.reserve(12);
                for (const auto& grp : chunks) {
                    for (BWAPI::Unit gu : grp) {
                        if (!gu || !gu->exists() || gu->getOrder().getID() == BWAPI::Orders::HarvestGas) continue;
                        if (is_existing_gas(gu)) {
                            if (kept_existing < 3) {
                                ++kept_existing;
                                continue;  // Keep up to 3 existing gas workers on gas
                            }
                            if (ovf_grp.size() < 12) ovf_grp.push_back(gu);  // Un-jam excess gas workers!
                        } else if ((int)gas_grp.size() < gas_slots) {
                            gas_grp.push_back(gu);
                        } else if (ovf_grp.size() < 12) {
                            ovf_grp.push_back(gu);
                        }
                    }
                }
                BWAPI::Unit near_min = nullptr;
                if (!ovf_grp.empty()) {
                    int64_t best_d2 = 1LL << 60;
                    for (BWAPI::Unit u : BWAPI::Broodwar->getAllUnits()) {
                        if (!u || !u->exists() || !u->isVisible()) continue;
                        if (!is_mineral_id(u->getType().getID())) continue;
                        int64_t dx = u->getPosition().x - rpos.x;
                        int64_t dy = u->getPosition().y - rpos.y;
                        int64_t d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; near_min = u; }
                    }
                }
                bool any_ok = false;
                if (!gas_grp.empty()) any_ok |= issue_gather_grp(gas_grp, res);
                if (!ovf_grp.empty() && near_min) any_ok |= issue_gather_grp(ovf_grp, near_min);
                else if (gas_grp.empty() && !ovf_grp.empty() && cur_gas_on_res < 3) {
                    any_ok |= issue_gather_grp({ovf_grp[0]}, res);
                } else if (gas_grp.empty() && ovf_grp.empty() && cur_gas_on_res >= 3) {
                    any_ok = true;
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
            BWAPI::Unit prod = train_producer_[arg];
            if (!prod || !prod->exists()) return false;
            BWAPI::UnitType ut(TRAIN_VOCAB[arg]);
            int pid = prod->getType().getID();
            if (pid == 35 || pid == 38 || pid == 43) return prod->morph(ut);
            return prod->train(ut);
        }
        case ACT_BUILD: {
            if (arg < 0 || arg >= N_BUILD) return false;
            BWAPI::UnitType ut(BUILD_VOCAB[arg]);
            if (self->minerals() < ut.mineralPrice() || self->gas() < ut.gasPrice()) return false;
            BWAPI::Position cpx = cell_to_center_px(cell);
            BWAPI::Unit best_w = nullptr;
            int64_t best_d2 = 1LL << 60;
            bool best_intr = false;
            for (BWAPI::Unit u : self->getUnits()) {
                if (!is_worker_free_for_build(u)) continue;
                bool intr = u->isInterruptible();
                if (best_intr && !intr) continue;
                int64_t dx = u->getPosition().x - cpx.x;
                int64_t dy = u->getPosition().y - cpx.y;
                int64_t d2 = dx * dx + dy * dy;
                if (is_unit_idle(u)) d2 /= 4;
                if ((intr && !best_intr) || d2 < best_d2) {
                    best_d2 = d2;
                    best_w = u;
                    best_intr = intr;
                }
            }
            if (!best_w) return false;
            BWAPI::TilePosition tp;
            if (!find_legal_build_tile_in_cell(best_w, ut, cell, tp)) return false;
            return best_w->build(ut, tp);
        }
        case ACT_MORPH_ADDON: {
            if (arg < 0 || arg >= N_ADDON_MORPH) return false;
            BWAPI::Unit bldg = morph_producer_[arg];
            if (!bldg || !bldg->exists()) return false;
            BWAPI::UnitType ut(ADDON_MORPH_VOCAB[arg]);
            if (ut.isAddon()) return bldg->buildAddon(ut);
            return bldg->morph(ut);
        }
        case ACT_RESEARCH_UPG: {
            if (arg < 0 || arg >= N_TECH + N_UPG) return false;
            BWAPI::Unit bldg = res_producer_[arg];
            if (!bldg || !bldg->exists()) return false;
            if (arg < N_TECH) return bldg->research(BWAPI::TechType(TECH_VOCAB[arg]));
            return bldg->upgrade(BWAPI::UpgradeType(UPG_VOCAB[arg - N_TECH]));
        }
        case ACT_MOVE:
        case ACT_ATTACK_MOVE: {
            BWAPI::Unit u = get_ent(u_idx);
            if (!u || u->getPlayer() != self) return false;
            BWAPI::Position dst = cell_to_center_px(cell);
            std::vector<std::vector<BWAPI::Unit>> chunks;
            collect_unit_groups(u, group_mode, false, chunks, act == ACT_ATTACK_MOVE);
            bool any_ok = false;
            bool had_skipped_dup = false;
            for (const auto& grp : chunks) {
                if (act == ACT_MOVE) {
                    BWAPI::Unitset us;
                    for (BWAPI::Unit gu : grp) {
                        if (!gu || !gu->exists()) continue;
                        if (gu->isAttackFrame() || gu->isStartingAttack()) { had_skipped_dup = true; continue; }
                        if (gu->getOrder().getID() == BWAPI::Orders::Move) {
                            BWAPI::Position tp = gu->getOrderTargetPosition();
                            int64_t dx = int64_t(tp.x) - int64_t(dst.x);
                            int64_t dy = int64_t(tp.y) - int64_t(dst.y);
                            if (dx * dx + dy * dy <= 96LL * 96LL) { had_skipped_dup = true; continue; }
                        }
                        us.insert(gu);
                    }
                    if (!us.empty()) any_ok |= us.move(dst);
                } else {
                    BWAPI::Unitset us_atk, us_mov;
                    for (BWAPI::Unit gu : grp) {
                        if (!gu || !gu->exists()) continue;
                        if (gu->isAttackFrame() || gu->isStartingAttack()) { had_skipped_dup = true; continue; }
                        auto cur_o = gu->getOrder().getID();
                        // Never cancel an active combat engagement or reset BW's 15-frame AttackMove target-acquisition timer!
                        if ((cur_o == BWAPI::Orders::AttackUnit || cur_o == BWAPI::Orders::Enum::CarrierAttack ||
                             cur_o == BWAPI::Orders::Enum::ReaverAttack || cur_o == BWAPI::Orders::HealMove) &&
                            gu->getOrderTarget() != nullptr) { had_skipped_dup = true; continue; }
                        if (cur_o == BWAPI::Orders::AttackMove) {
                            if (gu->getOrderTimer() > 0) { had_skipped_dup = true; continue; }
                            BWAPI::Position tp = gu->getOrderTargetPosition();
                            int64_t dx = int64_t(tp.x) - int64_t(dst.x);
                            int64_t dy = int64_t(tp.y) - int64_t(dst.y);
                            if (dx * dx + dy * dy <= 256LL * 256LL) { had_skipped_dup = true; continue; }
                        }
                        int gid = gu->getType().getID();
                        // Medics (34) use AttackMove to auto-heal along path in Brood War!
                        if (gu->getType().canAttack() || gid == 34 || gid == 72 || gid == 83) us_atk.insert(gu);
                        else us_mov.insert(gu);
                    }
                    if (!us_atk.empty()) any_ok |= us_atk.attack(dst);
                    if (!us_mov.empty()) any_ok |= us_mov.move(dst);
                }
            }
            return any_ok || had_skipped_dup;
        }
        case ACT_ATTACK_UNIT: {
            BWAPI::Unit u = get_ent(u_idx);
            BWAPI::Unit tgt = get_ent(t_idx);
            if (!u || u->getPlayer() != self || !tgt || tgt->getPlayer() == self) return false;
            std::vector<std::vector<BWAPI::Unit>> chunks;
            collect_unit_groups(u, group_mode, false, chunks, true);
            bool any_ok = false;
            bool had_skipped_dup = false;
            BWAPI::Position tpos = tgt->getPosition();
            for (const auto& grp : chunks) {
                BWAPI::Unitset us_atk, us_med;
                for (BWAPI::Unit gu : grp) {
                    if (!gu || !gu->exists()) continue;
                    if (gu->isAttackFrame() || gu->isStartingAttack()) { had_skipped_dup = true; continue; }
                    auto cur_o = gu->getOrder().getID();
                    if ((cur_o == BWAPI::Orders::AttackUnit || cur_o == BWAPI::Orders::Enum::CarrierAttack || cur_o == BWAPI::Orders::Enum::ReaverAttack) &&
                        (gu->getOrderTarget() == tgt || (gu->getOrderTarget() != nullptr && gu->getOrderTimer() > 0))) {
                        had_skipped_dup = true;
                        continue;
                    }
                    if (gu->getType().getID() == 34) us_med.insert(gu);
                    else us_atk.insert(gu);
                }
                if (!us_atk.empty()) any_ok |= us_atk.attack(tgt);
                if (!us_med.empty()) any_ok |= us_med.attack(tpos);
            }
            return any_ok || had_skipped_dup;
        }
        case ACT_ABILITY: {
            if (arg < 0 || arg >= N_ABILITY) return false;
            BWAPI::Unit u = get_ent(u_idx);
            auto unit_valid = [&](BWAPI::Unit x) -> bool {
                if (!x || !x->exists() || x->getPlayer() != self) return false;
                BWAPI::UnitType xt = x->getType();
                int xid = xt.getID();
                bool xcomp = x->isCompleted();
                switch (arg) {
                    case AB_SIEGE: return xcomp && xid == 5;
                    case AB_UNSIEGE: return xcomp && xid == 30;
                    case AB_STIM: return xcomp && (xid == 0 || xid == 32) && x->getHitPoints() > 10 && x->getStimTimer() == 0;
                    case AB_BURROW:
                        return xcomp && !x->isBurrowed() &&
                               (xid == 103 || (is_burrowable_zerg_id(xid) && self->hasResearched(BWAPI::TechTypes::Burrowing)));
                    case AB_UNBURROW: return xcomp && x->isBurrowed();
                    case AB_CLOAK: return xcomp && (xid == 8 || xid == 1) && !x->isCloaked() && x->getEnergy() >= 25;
                    case AB_DECLOAK: return xcomp && (xid == 8 || xid == 1) && x->isCloaked();
                    case AB_HOLD:
                        return xcomp && !xt.isBuilding() && !x->isBurrowed() && x->getOrder().getID() != BWAPI::Orders::HoldPosition &&
                               xt.canMove() && !is_worker_id(xid) && xid != 42 && xid != 35 && xid != 36 && xid != 59 && xid != 97;
                    case AB_STOP:
                        return xcomp && !xt.isBuilding() && !x->isBurrowed() && xt.canMove() && !is_worker_id(xid) &&
                               !is_unit_idle(x) && xid != 42 && xid != 35 && xid != 36 && xid != 59 && xid != 97;
                    case AB_MORPH_ARCHON: return xcomp && xid == 67 && x->getOrder().getID() != BWAPI::Orders::ArchonWarp;
                    case AB_MORPH_DARK_ARCHON: return xcomp && xid == 61 && x->getOrder().getID() != BWAPI::Orders::DarkArchonMeld;
                    case AB_TRAIN_FIGHTER:
                        return xcomp && (xid == 72 || xid == 83) && x->getTrainingQueue().size() < 5 &&
                               x->canTrain(BWAPI::UnitType(xid == 72 ? 73 : 85));
                    case AB_ARM_NUKE: return xcomp && xid == 108 && !x->hasNuke() && !x->isTraining();
                    case AB_UNLOAD_ALL: return xcomp && !x->getLoadedUnits().empty();
                    case AB_UNLOAD_AT_POS: return xcomp && (xid == 69 || xid == 11 || xid == 42) && !x->getLoadedUnits().empty();
                    case AB_LIFTOFF: return xcomp && xt.isFlyingBuilding() && !x->isLifted() && x->canLift();
                    case AB_LAND: return xcomp && xt.isBuilding() && x->isLifted() && x->getOrder().getID() != BWAPI::Orders::BuildingLand;
                    case AB_CANCEL_BLDG: return !xcomp && xt.isBuilding();
                    case AB_CANCEL_QUEUE: return xcomp && xt.isBuilding() && !x->getTrainingQueue().empty() && xid != 131 && xid != 132 && xid != 141 && xid != 143;
                    case AB_CANCEL_RES_UPG: return xcomp && xt.isBuilding() && (x->isResearching() || x->isUpgrading());
                    case AB_PSIONIC_STORM: return xcomp && xid == 67 && x->getEnergy() >= 75;
                    case AB_SCANNER_SWEEP: return xcomp && xid == 107 && x->getEnergy() >= 50;
                    case AB_SPIDER_MINE: return xcomp && xid == 2 && x->getSpiderMineCount() > 0;
                    case AB_DARK_SWARM: return xcomp && xid == 46 && x->getEnergy() >= 100;
                    case AB_PLAGUE: return xcomp && xid == 46 && x->getEnergy() >= 150;
                    case AB_EMP: return xcomp && xid == 9 && x->getEnergy() >= 100;
                    case AB_RECALL: return xcomp && xid == 71 && x->getEnergy() >= 150;
                    case AB_STASIS: return xcomp && xid == 71 && x->getEnergy() >= 100;
                    case AB_DISRUPTION_WEB: return xcomp && xid == 60 && x->getEnergy() >= 125;
                    case AB_ENSNARE: return xcomp && xid == 45 && x->getEnergy() >= 75;
                    case AB_MAELSTROM: return xcomp && xid == 63 && x->getEnergy() >= 100;
                    case AB_NUKE_STRIKE: return xcomp && xid == 1;
                    case AB_NYDUS_EXIT: return xcomp && xid == 134 && !x->getNydusExit();
                    case AB_RALLY_POS: return xcomp && xt.isBuilding() && is_factory_bldg_id(xid) && !x->isLifted();
                    case AB_LOAD: return xcomp && xt.spaceProvided() > 0 && x->getSpaceRemaining() > 0;
                    case AB_REPAIR: return xcomp && xid == 7 && !is_worker_busy_building(x);
                    case AB_RECHARGE_SHIELDS: return xcomp && xid == 172 && x->getEnergy() >= 10;
                    case AB_CONSUME: return xcomp && xid == 46;
                    case AB_DEFENSIVE_MATRIX: return xcomp && xid == 9 && x->getEnergy() >= 100;
                    case AB_RESTORATION: return xcomp && xid == 34 && x->getEnergy() >= 50;
                    case AB_ENTER_NYDUS: return xcomp && !xt.isBuilding() && !xt.isFlyer() && xid != 35 && xid != 36;
                    case AB_IRRADIATE: return xcomp && xid == 9 && x->getEnergy() >= 75;
                    case AB_LOCKDOWN: return xcomp && xid == 1 && x->getEnergy() >= 100;
                    case AB_YAMATO: return xcomp && xid == 12 && x->getEnergy() >= 150;
                    case AB_BROODLING: return xcomp && xid == 45 && x->getEnergy() >= 150;
                    case AB_PARASITE: return xcomp && xid == 45 && x->getEnergy() >= 75;
                    case AB_INFEST_CC: return xcomp && xid == 45;
                    case AB_HALLUCINATION: return xcomp && xid == 67 && x->getEnergy() >= 100;
                    case AB_FEEDBACK: return xcomp && xid == 63 && x->getEnergy() >= 50;
                    case AB_MIND_CONTROL: return xcomp && xid == 63 && x->getEnergy() >= 150;
                    case AB_OPTICAL_FLARE: return xcomp && xid == 34 && x->getEnergy() >= 75;
                    case AB_PATROL:
                        return xcomp && !xt.isBuilding() && !x->isBurrowed() && xt.canMove() && !is_worker_id(xid) &&
                               xid != 35 && xid != 36 && xid != 59 && xid != 97;
                    case AB_FOLLOW:
                        return xcomp && !xt.isBuilding() && !x->isBurrowed() && xt.canMove() &&
                               !(is_worker_id(xid) && is_worker_busy_building(x)) &&
                               xid != 35 && xid != 36 && xid != 59 && xid != 97;
                    case AB_RALLY_UNIT: return xcomp && xt.isBuilding() && is_factory_bldg_id(xid) && !x->isLifted();
                    case AB_CANCEL_MORPH:
                        return (xid == 36 || xid == 59 || xid == 97) ||
                               (xcomp && (xid == 131 || xid == 132 || xid == 141 || xid == 143) && x->isMorphing());
                    default: return false;
                }
            };
            if (!unit_valid(u)) {
                u = ability_unit_[arg];
                if (!u || !u->exists() || u->getPlayer() != self) return false;
            }
            if (is_ground_ability(arg)) {
                BWAPI::Position bp = cell_to_center_px(cell);
                if (arg == AB_PATROL) {
                    std::vector<std::vector<BWAPI::Unit>> chunks;
                    collect_unit_groups(u, group_mode, false, chunks, false);
                    bool any_ok = false;
                    for (const auto& grp : chunks) for (BWAPI::Unit gu : grp) any_ok |= gu->patrol(bp);
                    return any_ok;
                }
                if (arg == AB_LAND || arg == AB_NYDUS_EXIT) {
                    BWAPI::UnitType place_ut = (arg == AB_NYDUS_EXIT) ? BWAPI::UnitTypes::Zerg_Nydus_Canal : u->getType();
                    BWAPI::TilePosition tp;
                    if (!find_legal_build_tile_in_cell(u, place_ut, cell, tp)) return false;
                    bool ok_l = (arg == AB_LAND) ? u->land(tp) : u->build(BWAPI::UnitTypes::Zerg_Nydus_Canal, tp);
                    if (ok_l && arg == AB_LAND) ability_land_cd_until_ = cur_frame + ABILITY_LAND_CD;
                    return ok_l;
                }
                switch (arg) {
                    case AB_PSIONIC_STORM: return u->useTech(BWAPI::TechTypes::Psionic_Storm, bp);
                    case AB_SCANNER_SWEEP: return u->useTech(BWAPI::TechTypes::Scanner_Sweep, bp);
                    case AB_SPIDER_MINE: return u->useTech(BWAPI::TechTypes::Spider_Mines, bp);
                    case AB_DARK_SWARM: return u->useTech(BWAPI::TechTypes::Dark_Swarm, bp);
                    case AB_PLAGUE: return u->useTech(BWAPI::TechTypes::Plague, bp);
                    case AB_UNLOAD_AT_POS: return u->unloadAll(bp);
                    case AB_EMP: return u->useTech(BWAPI::TechTypes::EMP_Shockwave, bp);
                    case AB_RECALL: return u->useTech(BWAPI::TechTypes::Recall, bp);
                    case AB_STASIS: return u->useTech(BWAPI::TechTypes::Stasis_Field, bp);
                    case AB_DISRUPTION_WEB: return u->useTech(BWAPI::TechTypes::Disruption_Web, bp);
                    case AB_ENSNARE: return u->useTech(BWAPI::TechTypes::Ensnare, bp);
                    case AB_MAELSTROM: return u->useTech(BWAPI::TechTypes::Maelstrom, bp);
                    case AB_NUKE_STRIKE: return u->useTech(BWAPI::TechTypes::Nuclear_Strike, bp);
                    case AB_RALLY_POS: {
                        bool ok_r = u->setRallyPoint(bp);
                        if (ok_r) ability_rally_cd_until_ = cur_frame + ABILITY_RALLY_CD;
                        return ok_r;
                    }
                    default: return false;
                }
            }
            if (is_own_tgt_ability(arg) || is_enemy_tgt_ability(arg)) {
                BWAPI::Unit tgt = get_ent(t_idx);
                auto tgt_valid_for_ab = [&](BWAPI::Unit x) -> bool {
                    if (!x || !x->exists()) return false;
                    BWAPI::UnitType xt = x->getType();
                    int xid = xt.getID();
                    bool xcomp = x->isCompleted();
                    bool xbl = xt.isBuilding();
                    if (is_own_tgt_ability(arg)) {
                        if (arg == AB_RALLY_UNIT) {
                            bool is_res = xt.isResourceContainer() || (x->getPlayer() == self && xcomp && is_gas_bldg_id(xid));
                            return is_res || (x->getPlayer() == self && xcomp && !xbl);
                        }
                        if (x->getPlayer() != self) return false;
                        switch (arg) {
                            case AB_LOAD: return x != u && unit_can_load_target_bw(u, x);
                            case AB_REPAIR: return xcomp && xt.isMechanical() && x->getHitPoints() < xt.maxHitPoints() && x != u;
                            case AB_RECHARGE_SHIELDS: return xcomp && !xbl && xt.maxShields() > 0 && x->getShields() < xt.maxShields();
                            case AB_CONSUME: return xcomp && !xbl && x != u && xid != 35 && xid != 36;
                            case AB_DEFENSIVE_MATRIX: return xcomp && !xbl;
                            case AB_RESTORATION: return xcomp && !xbl && unit_has_removable_debuff(x);
                            case AB_ENTER_NYDUS: {
                                BWAPI::Unit nex = x->getNydusExit();
                                return xcomp && xid == 134 && nex && nex->exists() && nex->isCompleted();
                            }
                            case AB_HALLUCINATION: return xcomp && !xbl && !x->isHallucination() && xid != 73 && xid != 85;
                            case AB_FOLLOW: return x != u && xcomp && !xbl;
                            default: return false;
                        }
                    } else {
                        if (x->getPlayer() == self || xt.isResourceContainer()) return false;
                        switch (arg) {
                            case AB_IRRADIATE: return !xbl && xt.isOrganic();
                            case AB_LOCKDOWN: return !xbl && xt.isMechanical();
                            case AB_YAMATO: return true;
                            case AB_BROODLING: return !xbl && !xt.isFlyer() && !xt.isRobotic() && xid != 35 && xid != 36;
                            case AB_PARASITE: return !xbl;
                            case AB_INFEST_CC: return xid == 106 && xcomp && x->getHitPoints() * 2 < xt.maxHitPoints();
                            case AB_FEEDBACK: return !xbl && (x->getEnergy() > 0 || xt.isSpellcaster());
                            case AB_MIND_CONTROL: return !xbl && xid != 73 && xid != 85 && xid != 35 && xid != 36;
                            case AB_OPTICAL_FLARE: return !xbl;
                            default: return false;
                        }
                    }
                };
                if (!tgt_valid_for_ab(tgt)) {
                    tgt = ability_target_[arg];
                    if (!tgt_valid_for_ab(tgt)) return false;
                }
                if (arg == AB_FOLLOW) {
                    std::vector<std::vector<BWAPI::Unit>> chunks;
                    collect_unit_groups(u, group_mode, false, chunks, false);
                    bool any_ok = false;
                    for (const auto& grp : chunks) for (BWAPI::Unit gu : grp) any_ok |= gu->follow(tgt);
                    return any_ok;
                }
                switch (arg) {
                    case AB_LOAD: {
                        bool ok_ld = u->load(tgt);
                        if (ok_ld && u->getType().getID() == 125) ability_transport_cd_until_ = cur_frame + ABILITY_TRANSPORT_CD;
                        return ok_ld;
                    }
                    case AB_REPAIR: {
                        bool ok_rp = u->repair(tgt);
                        if (ok_rp) ability_repair_cd_until_ = cur_frame + ABILITY_REPAIR_CD;
                        return ok_rp;
                    }
                    case AB_RECHARGE_SHIELDS: return u->rightClick(tgt);
                    case AB_CONSUME: return u->useTech(BWAPI::TechTypes::Consume, tgt);
                    case AB_DEFENSIVE_MATRIX: return u->useTech(BWAPI::TechTypes::Defensive_Matrix, tgt);
                    case AB_RESTORATION:
                        if (!unit_has_removable_debuff(tgt)) tgt = ability_target_[arg];
                        return (tgt && tgt->exists()) ? u->useTech(BWAPI::TechTypes::Restoration, tgt) : false;
                    case AB_ENTER_NYDUS: return u->rightClick(tgt);
                    case AB_HALLUCINATION: return u->useTech(BWAPI::TechTypes::Hallucination, tgt);
                    case AB_RALLY_UNIT: {
                        bool ok_ru = u->setRallyPoint(tgt);
                        if (ok_ru) ability_rally_cd_until_ = cur_frame + ABILITY_RALLY_CD;
                        return ok_ru;
                    }
                    case AB_IRRADIATE: return u->useTech(BWAPI::TechTypes::Irradiate, tgt);
                    case AB_LOCKDOWN: return u->useTech(BWAPI::TechTypes::Lockdown, tgt);
                    case AB_YAMATO: return u->useTech(BWAPI::TechTypes::Yamato_Gun, tgt);
                    case AB_BROODLING: return u->useTech(BWAPI::TechTypes::Spawn_Broodlings, tgt);
                    case AB_PARASITE: return u->useTech(BWAPI::TechTypes::Parasite, tgt);
                    case AB_INFEST_CC: return u->useTech(BWAPI::TechTypes::Infestation, tgt);
                    case AB_FEEDBACK: return u->useTech(BWAPI::TechTypes::Feedback, tgt);
                    case AB_MIND_CONTROL: return u->useTech(BWAPI::TechTypes::Mind_Control, tgt);
                    case AB_OPTICAL_FLARE: return u->useTech(BWAPI::TechTypes::Optical_Flare, tgt);
                    default: return false;
                }
            }
            if (arg == AB_MORPH_ARCHON || arg == AB_MORPH_DARK_ARCHON) {
                BWAPI::Unit u2 = (arg == AB_MORPH_ARCHON) ? ability_ht2_ : ability_dt2_;
                if (u2 == u) u2 = ability_unit_[arg];
                if (!u2 || u2 == u || !u2->exists() || u2->getPlayer() != self) return false;
                return u->useTech(arg == AB_MORPH_ARCHON ? BWAPI::TechTypes::Archon_Warp : BWAPI::TechTypes::Dark_Archon_Meld, u2);
            }
            if (arg == AB_ARM_NUKE || arg == AB_UNLOAD_ALL || arg == AB_LIFTOFF ||
                arg == AB_CANCEL_BLDG || arg == AB_CANCEL_QUEUE || arg == AB_CANCEL_RES_UPG || arg == AB_CANCEL_MORPH) {
                bool ok = false;
                switch (arg) {
                    case AB_ARM_NUKE: ok = u->train(BWAPI::UnitTypes::Terran_Nuclear_Missile); break;
                    case AB_UNLOAD_ALL: ok = u->unloadAll(); break;
                    case AB_LIFTOFF: ok = u->lift(); break;
                    case AB_CANCEL_BLDG: ok = u->cancelConstruction(); break;
                    case AB_CANCEL_MORPH: ok = u->cancelMorph(); break;
                    case AB_CANCEL_QUEUE: ok = u->cancelTrain(); break;
                    case AB_CANCEL_RES_UPG:
                        if (u->isResearching()) ok = u->cancelResearch();
                        else if (u->isUpgrading()) ok = u->cancelUpgrade();
                        break;
                    default: break;
                }
                if (ok && is_toggle_ability(arg)) ability_toggle_cd_until_ = cur_frame + ABILITY_TOGGLE_CD;
                if (ok && is_cancel_ability(arg)) ability_cancel_cd_until_ = cur_frame + ABILITY_CANCEL_CD;
                if (ok && arg == AB_UNLOAD_ALL && u->getType().getID() == 125) ability_transport_cd_until_ = cur_frame + ABILITY_TRANSPORT_CD;
                return ok;
            }
            std::vector<std::vector<BWAPI::Unit>> chunks;
            bool same_t = (arg != AB_HOLD && arg != AB_STOP);
            collect_unit_groups(u, group_mode, false, chunks, false, same_t);
            if (chunks.empty()) return false;
            bool ok = false;
            for (const auto& grp : chunks) {
                for (BWAPI::Unit gu : grp) {
                    bool u_ok = false;
                    switch (arg) {
                        case AB_SIEGE: u_ok = gu->siege(); break;
                        case AB_UNSIEGE: u_ok = gu->unsiege(); break;
                        case AB_STIM: u_ok = gu->useTech(BWAPI::TechTypes::Stim_Packs); break;
                        case AB_BURROW: u_ok = gu->burrow(); break;
                        case AB_UNBURROW: u_ok = gu->unburrow(); break;
                        case AB_CLOAK: u_ok = gu->cloak(); break;
                        case AB_DECLOAK: u_ok = gu->decloak(); break;
                        case AB_HOLD: u_ok = gu->holdPosition(); break;
                        case AB_STOP: u_ok = gu->stop(); break;
                        case AB_TRAIN_FIGHTER:
                            if (gu->getType() == BWAPI::UnitTypes::Protoss_Carrier) u_ok = gu->train(BWAPI::UnitTypes::Protoss_Interceptor);
                            else if (gu->getType() == BWAPI::UnitTypes::Protoss_Reaver) u_ok = gu->train(BWAPI::UnitTypes::Protoss_Scarab);
                            break;
                        default: break;
                    }
                    if (u_ok && is_unit_toggle_ability(arg)) {
                        int cd = ((arg == AB_BURROW || arg == AB_UNBURROW) && gu->getType().getID() != 103)
                                 ? ABILITY_UNIT_BURROW_CD : ABILITY_UNIT_TOGGLE_CD;
                        unit_toggle_cd_[gu->getID()] = cur_frame + cd;
                    }
                    ok |= u_ok;
                }
            }
            if (ok && is_toggle_ability(arg)) ability_toggle_cd_until_ = cur_frame + ABILITY_TOGGLE_CD;
            if (ok && (arg == AB_HOLD || arg == AB_STOP)) ability_stance_cd_until_ = cur_frame + ABILITY_STANCE_CD;
            if (ok && is_cancel_ability(arg)) ability_cancel_cd_until_ = cur_frame + ABILITY_CANCEL_CD;
            return ok;
        }
        default:
            return false;
    }
}

void NovaAIModule::onFrame() {
    try {
        if (!ort_.ready()) return;
        int f = BWAPI::Broodwar->getFrameCount();
        if (f < next_step_frame_) return;
        next_step_frame_ = f + step_frames_;

        pack_obs();
        int32_t actions[6] = {0, 0, 0, 0, 0, 0};
        float vw = 0.0f;
        if (!ort_.step(obs_, actions, &vw)) return;
        last_v_win_ = vw;
        ++steps_taken_;
        bool ok = execute_action(actions);
        if (actions[0] != ACT_NOOP) {
            ++acts_non_noop_;
            if (ok) ++acts_ok_;
        }
    } catch (...) {
        // Never crash StarCraft/BWAPI on any unexpected edge case
    }
}

}  // namespace nova_bot
