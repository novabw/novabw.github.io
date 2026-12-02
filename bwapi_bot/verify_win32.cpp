// 32-bit Windows smoke test for Nova.dll + onnxruntime.dll + nova_v9_s49c.onnx.
// Simulates StarCraft.exe running from Starcraft/ and loading bwapi-data\AI\Nova.dll.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "nova_ort.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: verify_win32 <Nova.dll> <onnxruntime.dll> <nova_v9_s49c.onnx>\n");
        return 2;
    }
    const std::string dll_path = argv[1];
    const std::string ort_path = argv[2];
    const std::string model_path = argv[3];

    // 1. Load Nova.dll from a parent CWD (no onnxruntime.dll on PATH or CWD)
    HMODULE h = LoadLibraryA(dll_path.c_str());
    if (!h) {
        std::fprintf(stderr, "FAIL: LoadLibraryA(%s) error=%lu\n", dll_path.c_str(), GetLastError());
        return 1;
    }
    FARPROC p_init = GetProcAddress(h, "gameInit");
    FARPROC p_new = GetProcAddress(h, "newAIModule");
    if (!p_init || !p_new) {
        std::fprintf(stderr, "FAIL: missing exports gameInit=%p newAIModule=%p\n", (void*)p_init, (void*)p_new);
        return 1;
    }
    std::printf("OK: LoadLibraryA(%s) succeeded; exports gameInit & newAIModule present.\n", dll_path.c_str());

    // 2. Verify 32-bit Windows ONNX Runtime dynamic load + 3 inference steps
    nova_bot::NovaOrtRunner runner;
    if (!runner.init(ort_path, model_path, 42, 1.0f)) {
        std::fprintf(stderr, "FAIL: NovaOrtRunner::init failed: %s\n", runner.last_error().c_str());
        return 1;
    }

    nova_bot::NovaObs obs;
    obs.clear();
    obs.act_mask[nova_bot::ACT_NOOP] = 1;
    obs.ent_mask[0] = 1;
    obs.worker_mask[0] = 1;
    obs.mobile_mask[0] = 1;

    int32_t act[6] = {};
    float v_win = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) {
        if (!runner.step(obs, act, &v_win)) {
            std::fprintf(stderr, "FAIL: NovaOrtRunner::step %d failed: %s\n", i, runner.last_error().c_str());
            return 1;
        }
        if (!std::isfinite(v_win)) {
            std::fprintf(stderr, "FAIL: non-finite v_win=%f\n", v_win);
            return 1;
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
    std::printf("OK: Win32 ORT 5-step inference succeeded: act=[%d,%d,%d,%d,%d,%d] v_win=%.4f avg_ms=%.2f\n",
                act[0], act[1], act[2], act[3], act[4], act[5], v_win, ms);
    FreeLibrary(h);
    return 0;
}
#endif
