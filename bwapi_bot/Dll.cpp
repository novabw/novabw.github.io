// Standard BWAPI 4.4.0 Windows DLL entry point for Nova v9.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <BWAPI.h>
#include "NovaBot.h"

namespace {
HMODULE g_module = nullptr;
}

extern "C" __declspec(dllexport) void gameInit(BWAPI::Game* game) {
    BWAPI::BroodwarPtr = game;
}

BOOL APIENTRY DllMain(HANDLE hModule, DWORD ul_reason_for_call, LPVOID /*lpReserved*/) {
    if (ul_reason_for_call == DLL_PROCESS_ATTACH) {
        g_module = static_cast<HMODULE>(hModule);
        DisableThreadLibraryCalls(g_module);
    }
    return TRUE;
}

extern "C" __declspec(dllexport) BWAPI::AIModule* newAIModule() {
    char dll_path[MAX_PATH] = {};
    std::string dll_dir;
    if (g_module && GetModuleFileNameA(g_module, dll_path, MAX_PATH) > 0) {
        std::string full(dll_path);
        size_t sep = full.find_last_of("\\/");
        if (sep != std::string::npos) dll_dir = full.substr(0, sep);
    }
    return new nova_bot::NovaAIModule(dll_dir);
}
#endif
