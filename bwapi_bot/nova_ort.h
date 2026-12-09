// Dynamic ONNX Runtime C API wrapper for Nova v9 (Windows win32 LoadLibraryA & Linux dlopen).
// Avoids static import-table DLL search failures when Nova.dll lives inside bwapi-data/AI/.
#pragma once

#include "nova_v9_tables.h"
#ifndef NOVA_NO_ORT
#include <onnxruntime_c_api.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace nova_bot {

struct NovaObs {
    std::array<float, GLOB_DIM> globals{};
    std::array<float, MAX_ENT * ENT_DIM> entities{};
    std::array<uint8_t, MAX_ENT> ent_mask{};
    std::array<uint8_t, MAX_ENT> worker_mask{};
    std::array<uint8_t, MAX_ENT> mobile_mask{};
    std::array<uint8_t, MAX_ENT> combat_mask{};
    std::array<uint8_t, MAX_ENT> res_mask{};
    std::array<uint8_t, MAX_ENT> enemy_mask{};
    std::array<float, SPATIAL_CH * GRID_CELLS> spatial{};
    std::array<uint8_t, NUM_ACTS> act_mask{};
    std::array<uint8_t, ARG_MASK_ROWS * ARG_DIM> arg_mask{};
    std::array<uint8_t, POS_MASK_CH * GRID_CELLS> pos_mask{};

    void clear() {
        globals.fill(0.0f);
        entities.fill(0.0f);
        ent_mask.fill(0);
        worker_mask.fill(0);
        mobile_mask.fill(0);
        combat_mask.fill(0);
        res_mask.fill(0);
        enemy_mask.fill(0);
        spatial.fill(0.0f);
        act_mask.fill(0);
        arg_mask.fill(0);
        pos_mask.fill(0);
    }
};

#ifdef NOVA_NO_ORT
class NovaOrtRunner {
public:
    bool init(const std::string&, const std::string&, uint32_t = 0, float = 1.0f) { return false; }
    void reset_state(uint32_t = 0) {}
    bool ready() const { return false; }
    const std::string& last_error() const { return last_error_; }
    bool step(NovaObs&, int32_t[6], float* = nullptr) { return false; }
    void shutdown() {}
private:
    std::string last_error_ = "NOVA_NO_ORT";
};
#else
class NovaOrtRunner {
public:
    ~NovaOrtRunner() { shutdown(); }

    bool init(const std::string& ort_lib_path, const std::string& model_path, uint32_t seed = 0, float temperature = 1.0f) {
        shutdown();
        temperature_ = temperature;
        rng_.seed(seed ? seed : std::random_device{}());
        state_.fill(0.0f);

        using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)(void);
        GetApiBaseFn get_base = nullptr;

#ifdef _WIN32
        std::string win_ort_path = ort_lib_path;
        for (char& c : win_ort_path) {
            if (c == '/') c = '\\';
        }
        // LOAD_WITH_ALTERED_SEARCH_PATH requires backslashes and resolves sibling DLLs (e.g. msvcp140_1.dll) in lib\ first.
        lib_handle_ = LoadLibraryExA(win_ort_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!lib_handle_) lib_handle_ = LoadLibraryA(win_ort_path.c_str());
        if (!lib_handle_) lib_handle_ = LoadLibraryA("onnxruntime.dll");
        if (!lib_handle_) {
            last_error_ = "LoadLibrary failed (" + std::to_string(GetLastError()) + "): " + win_ort_path;
            return false;
        }
        get_base = reinterpret_cast<GetApiBaseFn>(GetProcAddress(static_cast<HMODULE>(lib_handle_), "OrtGetApiBase"));
#else
        lib_handle_ = dlopen(ort_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib_handle_) lib_handle_ = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_handle_) { last_error_ = std::string("dlopen failed: ") + (dlerror() ? dlerror() : ort_lib_path); return false; }
        get_base = reinterpret_cast<GetApiBaseFn>(dlsym(lib_handle_, "OrtGetApiBase"));
#endif
        if (!get_base) { last_error_ = "OrtGetApiBase symbol missing"; shutdown(); return false; }
        api_ = get_base()->GetApi(ORT_API_VERSION);
        if (!api_) {
            // Fallback to ORT 1.17+ C API version if runtime DLL is older than headers
            api_ = get_base()->GetApi(17);
        }
        if (!api_) { last_error_ = "OrtApi version unsupported"; shutdown(); return false; }

        if (!check(api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "nova", &env_))) { shutdown(); return false; }
        if (!check(api_->CreateSessionOptions(&opts_))) { shutdown(); return false; }
        if (!check(api_->SetIntraOpNumThreads(opts_, 1))) { shutdown(); return false; }
        if (!check(api_->SetInterOpNumThreads(opts_, 1))) { shutdown(); return false; }
        if (!check(api_->SetSessionGraphOptimizationLevel(opts_, ORT_ENABLE_ALL))) { shutdown(); return false; }
        if (!check(api_->DisableMemPattern(opts_))) { shutdown(); return false; }
        if (!check(api_->EnableCpuMemArena(opts_))) { shutdown(); return false; }

#ifdef _WIN32
        std::wstring wpath(model_path.begin(), model_path.end());
        if (!check(api_->CreateSession(env_, wpath.c_str(), opts_, &session_))) { shutdown(); return false; }
#else
        if (!check(api_->CreateSession(env_, model_path.c_str(), opts_, &session_))) { shutdown(); return false; }
#endif
        if (!check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_))) { shutdown(); return false; }
        ready_ = true;
        return true;
    }

    void reset_state(uint32_t seed = 0) {
        state_.fill(0.0f);
        if (seed) rng_.seed(seed);
    }

    bool ready() const { return ready_; }
    const std::string& last_error() const { return last_error_; }

    bool step(NovaObs& obs, int32_t out_actions[6], float* out_v_win = nullptr) {
        if (!ready_) return false;
        std::uniform_real_distribution<float> dist(1e-5f, 1.0f - 1e-5f);
        for (int i = 0; i < RAND_U_DIM; ++i) rand_u_[i] = dist(rng_);
        float temp_arr[1] = {temperature_};

        static const char* IN_NAMES[15] = {
            "globals", "entities", "ent_mask", "worker_mask", "mobile_mask", "combat_mask",
            "res_mask", "enemy_mask", "spatial", "act_mask", "arg_mask", "pos_mask",
            "state", "rand_u", "temperature",
        };
        static const char* OUT_NAMES[3] = {"actions", "next_state", "v_win"};

        const int64_t sh_glob[2] = {1, GLOB_DIM};
        const int64_t sh_ent[3] = {1, MAX_ENT, ENT_DIM};
        const int64_t sh_em[2] = {1, MAX_ENT};
        const int64_t sh_spat[4] = {1, SPATIAL_CH, GRID_SIDE, GRID_SIDE};
        const int64_t sh_act[2] = {1, NUM_ACTS};
        const int64_t sh_arg[3] = {1, ARG_MASK_ROWS, ARG_DIM};
        const int64_t sh_pos[3] = {1, POS_MASK_CH, GRID_CELLS};
        const int64_t sh_st[3] = {MEM_LAYERS, 1, MEM_WIDTH};
        const int64_t sh_ru[2] = {1, RAND_U_DIM};
        const int64_t sh_tmp[1] = {1};

        OrtValue* ins[15] = {};
        auto cleanup_ins = [&]() {
            for (int i = 0; i < 15; ++i) if (ins[i]) api_->ReleaseValue(ins[i]);
        };
        auto mk_f32 = [&](int idx, float* data, size_t n, const int64_t* sh, size_t ndim) -> bool {
            return check(api_->CreateTensorWithDataAsOrtValue(mem_info_, data, n * sizeof(float), sh, ndim, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &ins[idx]));
        };
        auto mk_u8 = [&](int idx, uint8_t* data, size_t n, const int64_t* sh, size_t ndim) -> bool {
            return check(api_->CreateTensorWithDataAsOrtValue(mem_info_, data, n * sizeof(uint8_t), sh, ndim, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &ins[idx]));
        };

        bool ok =
            mk_f32(0, obs.globals.data(), obs.globals.size(), sh_glob, 2) &&
            mk_f32(1, obs.entities.data(), obs.entities.size(), sh_ent, 3) &&
            mk_u8(2, obs.ent_mask.data(), obs.ent_mask.size(), sh_em, 2) &&
            mk_u8(3, obs.worker_mask.data(), obs.worker_mask.size(), sh_em, 2) &&
            mk_u8(4, obs.mobile_mask.data(), obs.mobile_mask.size(), sh_em, 2) &&
            mk_u8(5, obs.combat_mask.data(), obs.combat_mask.size(), sh_em, 2) &&
            mk_u8(6, obs.res_mask.data(), obs.res_mask.size(), sh_em, 2) &&
            mk_u8(7, obs.enemy_mask.data(), obs.enemy_mask.size(), sh_em, 2) &&
            mk_f32(8, obs.spatial.data(), obs.spatial.size(), sh_spat, 4) &&
            mk_u8(9, obs.act_mask.data(), obs.act_mask.size(), sh_act, 2) &&
            mk_u8(10, obs.arg_mask.data(), obs.arg_mask.size(), sh_arg, 3) &&
            mk_u8(11, obs.pos_mask.data(), obs.pos_mask.size(), sh_pos, 3) &&
            mk_f32(12, state_.data(), state_.size(), sh_st, 3) &&
            mk_f32(13, rand_u_.data(), rand_u_.size(), sh_ru, 2) &&
            mk_f32(14, temp_arr, 1, sh_tmp, 1);

        if (!ok) { cleanup_ins(); return false; }

        OrtValue* outs[3] = {nullptr, nullptr, nullptr};
        ok = check(api_->Run(session_, nullptr, IN_NAMES, ins, 15, OUT_NAMES, 3, outs));
        cleanup_ins();
        if (!ok) {
            for (int i = 0; i < 3; ++i) if (outs[i]) api_->ReleaseValue(outs[i]);
            return false;
        }

        int64_t* act_ptr = nullptr;
        float* st_ptr = nullptr;
        float* vw_ptr = nullptr;
        bool rd_ok =
            check(api_->GetTensorMutableData(outs[0], reinterpret_cast<void**>(&act_ptr))) &&
            check(api_->GetTensorMutableData(outs[1], reinterpret_cast<void**>(&st_ptr))) &&
            check(api_->GetTensorMutableData(outs[2], reinterpret_cast<void**>(&vw_ptr)));
        if (rd_ok) {
            for (int i = 0; i < 6; ++i) out_actions[i] = static_cast<int32_t>(act_ptr[i]);
            std::memcpy(state_.data(), st_ptr, state_.size() * sizeof(float));
            if (out_v_win) *out_v_win = vw_ptr[0];
        }
        for (int i = 0; i < 3; ++i) if (outs[i]) api_->ReleaseValue(outs[i]);
        return rd_ok;
    }

    void shutdown() {
        ready_ = false;
        if (api_) {
            if (mem_info_) { api_->ReleaseMemoryInfo(mem_info_); mem_info_ = nullptr; }
            if (session_) { api_->ReleaseSession(session_); session_ = nullptr; }
            if (opts_) { api_->ReleaseSessionOptions(opts_); opts_ = nullptr; }
            if (env_) { api_->ReleaseEnv(env_); env_ = nullptr; }
        }
        api_ = nullptr;
        if (lib_handle_) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(lib_handle_));
#else
            dlclose(lib_handle_);
#endif
            lib_handle_ = nullptr;
        }
    }

private:
    bool check(OrtStatus* st) {
        if (!st) return true;
        const char* msg = api_->GetErrorMessage(st);
        last_error_ = msg ? msg : "ORT error";
        api_->ReleaseStatus(st);
        return false;
    }

    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSessionOptions* opts_ = nullptr;
    OrtSession* session_ = nullptr;
    OrtMemoryInfo* mem_info_ = nullptr;
    void* lib_handle_ = nullptr;
    bool ready_ = false;
    float temperature_ = 1.0f;
    std::mt19937 rng_{};
    std::array<float, MEM_LAYERS * MEM_WIDTH> state_{};
    std::array<float, RAND_U_DIM> rand_u_{};
    std::string last_error_;
};
#endif

}  // namespace nova_bot
