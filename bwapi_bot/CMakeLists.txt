cmake_minimum_required(VERSION 3.20)
project(NovaBWAPI LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(BWAPI_ROOT "" CACHE PATH "Path to extracted official BWAPI 4.4.0 Release_Binary directory")
set(BWAPI_INCLUDE_DIR "" CACHE PATH "Path to BWAPI 4.4.0 include/ directory (optional if BWAPI_ROOT is set)")
set(ORT_INCLUDE_DIR "" CACHE PATH "Path to ONNX Runtime C API headers (onnxruntime_c_api.h)")

if (NOT BWAPI_INCLUDE_DIR AND BWAPI_ROOT)
    set(BWAPI_INCLUDE_DIR "${BWAPI_ROOT}/include")
endif()
if (NOT BWAPI_INCLUDE_DIR)
    message(FATAL_ERROR "Set -DBWAPI_ROOT=<path to Release_Binary> or -DBWAPI_INCLUDE_DIR=<path to BWAPI include>")
endif()
if (NOT ORT_INCLUDE_DIR)
    message(FATAL_ERROR "Set -DORT_INCLUDE_DIR=<path to onnxruntime include>")
endif()

if (WIN32)
    if (NOT BWAPI_ROOT)
        message(FATAL_ERROR "On Windows, set -DBWAPI_ROOT=<path to BWAPI 4.4.0 Release_Binary>")
    endif()
    # Match official BWAPI 4.4.0 BWAPI.dll and onnxruntime.dll (/MD MultiThreadedDLL)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

    file(GLOB BWAPILIB_SOURCES
        "${BWAPI_ROOT}/BWAPILIB/Source/*.cpp"
        "${BWAPI_ROOT}/BWAPILIB/*.cpp"
    )
    if (NOT BWAPILIB_SOURCES)
        message(FATAL_ERROR "No BWAPILIB sources found under ${BWAPI_ROOT}/BWAPILIB")
    endif()

    add_library(BWAPILIB STATIC ${BWAPILIB_SOURCES})
    target_include_directories(BWAPILIB PUBLIC "${BWAPI_INCLUDE_DIR}")
    target_compile_definitions(BWAPILIB PUBLIC
        NOMINMAX
        WIN32
        _CRT_SECURE_NO_WARNINGS
    )
    if (MSVC)
        target_compile_options(BWAPILIB PRIVATE /O2 /W1 /EHsc)
    endif()

    add_library(Nova SHARED
        Dll.cpp
        NovaBot.cpp
        NovaBot.h
        nova_ort.h
        nova_v9_tables.h
    )
    target_include_directories(Nova PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${BWAPI_INCLUDE_DIR}"
        "${ORT_INCLUDE_DIR}"
    )
    target_compile_definitions(Nova PRIVATE
        NOMINMAX
        WIN32
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
        _WINDOWS
        _USRDLL
    )
    if (MSVC)
        target_compile_options(Nova PRIVATE /O2 /W3 /EHsc /bigobj)
    endif()
    target_link_libraries(Nova PRIVATE BWAPILIB)
    set_target_properties(Nova PROPERTIES
        PREFIX ""
        OUTPUT_NAME "Nova"
        SUFFIX ".dll"
    )

    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/verify_win32.cpp")
        add_executable(verify_win32 verify_win32.cpp)
        target_include_directories(verify_win32 PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${BWAPI_INCLUDE_DIR}"
            "${ORT_INCLUDE_DIR}"
        )
        target_compile_definitions(verify_win32 PRIVATE
            NOMINMAX
            WIN32
            WIN32_LEAN_AND_MEAN
            _CRT_SECURE_NO_WARNINGS
        )
        if (MSVC)
            target_compile_options(verify_win32 PRIVATE /O2 /W3 /EHsc)
        endif()
    endif()
else()
    # Linux local verification harness against OpenBW's BWAPI + BWAPILIB
    set(OPENBW_ROOT "" CACHE PATH "Path to openbw repo root")
    set(OPENBW_BWAPI_LIB_DIR "" CACHE PATH "Path containing libBWAPI.so, libBWAPILIB.so, libOpenBWData.so")

    add_executable(nova_bwapi_test
        linux_test_main.cpp
        NovaBot.cpp
        NovaBot.h
        nova_ort.h
        nova_v9_tables.h
    )
    target_include_directories(nova_bwapi_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${BWAPI_INCLUDE_DIR}"
        "${ORT_INCLUDE_DIR}"
        "${OPENBW_ROOT}"
        "${OPENBW_ROOT}/deps/bwapi/bwapi/BWAPI/Source"
        "${OPENBW_ROOT}/deps/bwapi/bwapi/BWAPICore"
        "${OPENBW_ROOT}/deps/bwapi/bwapi/Util/Source"
        "${OPENBW_ROOT}/deps/bwapi/bwapi/Shared"
        "${OPENBW_ROOT}/deps/bwapi/bwapi/OpenBWData"
    )
    target_compile_options(nova_bwapi_test PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare)
    target_link_libraries(nova_bwapi_test PRIVATE
        "${OPENBW_BWAPI_LIB_DIR}/libBWAPI.so"
        "${OPENBW_BWAPI_LIB_DIR}/libBWAPILIB.so"
        "${OPENBW_BWAPI_LIB_DIR}/libOpenBWData.so"
        ${CMAKE_DL_LIBS}
    )
    set_target_properties(nova_bwapi_test PROPERTIES
        BUILD_RPATH "${OPENBW_BWAPI_LIB_DIR}"
    )
endif()
