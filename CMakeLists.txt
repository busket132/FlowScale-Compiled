cmake_minimum_required(VERSION 3.24)
project(FlowScale VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FLOWSCALE_WITH_NEURAL "Enable the ONNX Runtime neural engine" OFF)
option(FLOWSCALE_RIFE_QUALITY "Experimental RIFE native RGB quality path" OFF)
option(FLOWSCALE_CONTOUR_AB "Experimental coherent contour shader for A/B" OFF)
option(FLOWSCALE_SURFACE_PROBE "Export experimental local-surface midpoint on Stop" OFF)
option(FLOWSCALE_SURFACE_LIVE_AB "Opt-in Balanced x2 live surface A/B build" OFF)
option(FLOWSCALE_BUILD_TESTS "Build the pure-math unit tests (build on any OS)" ON)

# --------------------------------------------------------------- sources ----
set(FS_UTIL_SRC
    src/core/Settings.cpp
    src/core/Profile.cpp
    src/core/Stats.cpp
)

set(FS_APP_SRC
    src/app/main.cpp
    src/app/App.cpp
    src/app/MainWindow.cpp
    src/core/Engine.cpp
    src/gfx/Device.cpp
    src/gfx/Presenter.cpp
    src/gfx/CShader.cpp
    src/gfx/Hud.cpp
    src/capture/WGCCapture.cpp
    src/capture/DDACapture.cpp
    src/framegen/FrameGen.cpp
    src/framegen/IfrNetD3D12.cpp
    src/neural/NeuralEngine.cpp
)

# ------------------------------------------------------------- main exe -----
if (WIN32)
    add_executable(FlowScale WIN32 ${FS_APP_SRC} ${FS_UTIL_SRC})

    # Embedded comctl32-v6 manifest (themed dark native controls) + version info.
    target_sources(FlowScale PRIVATE src/app/FlowScale.rc)

    # Sources include their headers as "mod/Header.h" relative to src/.
    target_include_directories(FlowScale PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

    if(FLOWSCALE_CONTOUR_AB)
        target_compile_definitions(FlowScale PRIVATE FS_CONTOUR_AB=1)
    endif()
    if(FLOWSCALE_SURFACE_PROBE OR FLOWSCALE_SURFACE_LIVE_AB)
        if(FLOWSCALE_CONTOUR_AB OR FLOWSCALE_RIFE_QUALITY OR (FLOWSCALE_SURFACE_LIVE_AB AND FLOWSCALE_WITH_NEURAL))
            message(FATAL_ERROR "Surface probe needs ordinary optical Balanced as its reference")
        endif()
        target_compile_definitions(FlowScale PRIVATE FS_SURFACE_PROBE=1)
    endif()
    if(FLOWSCALE_SURFACE_LIVE_AB)
        target_compile_definitions(FlowScale PRIVATE FS_SURFACE_LIVE_AB=1)
    endif()
    target_compile_definitions(FlowScale PRIVATE
        _WIN32_WINNT=0x0A00
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        UNICODE _UNICODE
        FS_VERSION="${PROJECT_VERSION}"
    )
    if (FLOWSCALE_RIFE_QUALITY)
        target_compile_definitions(FlowScale PRIVATE FS_RIFE_QUALITY=1)
        target_sources(FlowScale PRIVATE src/neural/RifeQuality.cpp)
    endif()
    if (FLOWSCALE_WITH_NEURAL)
        target_compile_definitions(FlowScale PRIVATE FS_WITH_NEURAL=1)
    endif()
    if (FLOWSCALE_WITH_NEURAL OR FLOWSCALE_RIFE_QUALITY)
        set(ONNXRUNTIME_ROOT_DIR "" CACHE PATH
            "Prebuilt onnxruntime-win-x64 directory containing include/ and lib/")
        # An explicit prebuilt path must win over any CPU-only vcpkg copy.
        if (NOT ONNXRUNTIME_ROOT_DIR)
            find_package(onnxruntime CONFIG QUIET)
        endif()
        if (NOT ONNXRUNTIME_ROOT_DIR AND onnxruntime_FOUND)
            if (TARGET onnxruntime::onnxruntime)
                target_link_libraries(FlowScale PRIVATE onnxruntime::onnxruntime)
            else()
                target_link_libraries(FlowScale PRIVATE onnxruntime)
            endif()
            message(STATUS "Neural engine: using onnxruntime CMake package")
        else()
            # Route B (recommended, what CI uses): the official prebuilt release zip.
            #   scripts\fetch-onnxruntime.ps1  ->  _deps\onnxruntime-win-x64-<ver>\
            # then configure with -DONNXRUNTIME_ROOT_DIR=<that directory>
            if (ONNXRUNTIME_ROOT_DIR)
                find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
                    HINTS "${ONNXRUNTIME_ROOT_DIR}/include" NO_DEFAULT_PATH REQUIRED)
                find_library(ONNXRUNTIME_LIBRARY onnxruntime
                    HINTS "${ONNXRUNTIME_ROOT_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
            else()
                find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h REQUIRED)
                find_library(ONNXRUNTIME_LIBRARY onnxruntime REQUIRED)
            endif()
            target_include_directories(FlowScale PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
            target_link_libraries(FlowScale PRIVATE "${ONNXRUNTIME_LIBRARY}")
            # Ship the runtime DLLs next to the exe so the zip is self-contained.
            get_filename_component(_ort_bin_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
            foreach(_ort_dll onnxruntime.dll onnxruntime_providers_shared.dll DirectML.dll)
                if (EXISTS "${_ort_bin_dir}/${_ort_dll}")
                    add_custom_command(TARGET FlowScale POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                                "${_ort_bin_dir}/${_ort_dll}" $<TARGET_FILE_DIR:FlowScale>)
                endif()
            endforeach()
            unset(_ort_bin_dir)
            unset(_ort_dll)
            message(STATUS "Neural engine: using prebuilt onnxruntime from ${ONNXRUNTIME_ROOT_DIR}")
        endif()
    endif()

    target_compile_options(FlowScale PRIVATE /permissive- /W4 /MP /utf-8 /EHsc)
    target_link_libraries(FlowScale PRIVATE
        d3d11 d3d12 dxgi d3dcompiler d2d1 dwrite
        windowsapp runtimeobject
        user32 gdi32 shell32 advapi32 ole32
        comctl32 dwmapi psapi shlwapi uxtheme winmm
    )

    # Compile all runtime HLSL with the actual D3DCompiler SM5 profile during
    # CI. This catches shader syntax/resource-binding regressions without
    # requiring a physical GPU or launching the application.
    if (FLOWSCALE_BUILD_TESTS)
        add_executable(fs_shader_compile_tests tests/shader_compile_tests.cpp)
        target_include_directories(fs_shader_compile_tests PRIVATE src)
        target_compile_features(fs_shader_compile_tests PRIVATE cxx_std_20)
        target_compile_options(fs_shader_compile_tests PRIVATE /W4 /EHsc)
        target_link_libraries(fs_shader_compile_tests PRIVATE d3dcompiler)
    endif()

    find_package(nlohmann_json CONFIG REQUIRED)
    target_link_libraries(FlowScale PRIVATE nlohmann_json::nlohmann_json)

    # Shader-only edits must also reach incremental builds.
    add_custom_target(fs_runtime_assets
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                ${CMAKE_SOURCE_DIR}/src/framegen/shaders $<TARGET_FILE_DIR:FlowScale>/shaders/framegen
        COMMAND ${CMAKE_COMMAND} -E make_directory         $<TARGET_FILE_DIR:FlowScale>/models
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${CMAKE_SOURCE_DIR}/src/neural/models/neural_hlsl_weights.bin $<TARGET_FILE_DIR:FlowScale>/models/neural_hlsl_weights.bin
        COMMENT "Copying HLSL sources next to the executable"
        VERBATIM
    )
    add_dependencies(FlowScale fs_runtime_assets)
else()
    message(STATUS "Non-Windows host: only the pure-math tests will be built here; run the app build on Windows.")
endif()

# ----------------------------------------------------------------- tests ----
if (FLOWSCALE_BUILD_TESTS)
    add_executable(fs_math_tests tests/math_tests.cpp src/core/Stats.cpp)
    target_include_directories(fs_math_tests PRIVATE src)
    target_compile_definitions(fs_math_tests PRIVATE NOMINMAX)
    if (MSVC)
        target_compile_options(fs_math_tests PRIVATE /W4 /EHsc)
    else()
        target_compile_options(fs_math_tests PRIVATE -Wall -Wextra -O2)
    endif()
    enable_testing()
    add_executable(fs_gpu_scheduling_tests tests/gpu_scheduling_tests.cpp)
    target_include_directories(fs_gpu_scheduling_tests PRIVATE src)
    add_test(NAME gpu_scheduling_tests COMMAND fs_gpu_scheduling_tests)
    add_test(NAME math_tests COMMAND fs_math_tests)
    add_executable(fs_shader_package_tests tests/shader_package_tests.cpp)
    target_include_directories(fs_shader_package_tests PRIVATE src)
    add_test(NAME shader_package_tests COMMAND fs_shader_package_tests)
    add_executable(fs_rife_quality_math tests/rife_quality_math.cpp)
    target_compile_definitions(fs_rife_quality_math PRIVATE NOMINMAX)
    if(MSVC)
        target_compile_options(fs_rife_quality_math PRIVATE /UNDEBUG)
    else()
        target_compile_options(fs_rife_quality_math PRIVATE -UNDEBUG)
    endif()
    add_test(NAME rife_quality_math COMMAND fs_rife_quality_math)
    add_executable(fs_surface_occupancy_tests tests/surface_occupancy_tests.cpp)
    target_compile_definitions(fs_surface_occupancy_tests PRIVATE NOMINMAX)
    if(MSVC)
        target_compile_options(fs_surface_occupancy_tests PRIVATE /W4 /EHsc /UNDEBUG)
    else()
        target_compile_options(fs_surface_occupancy_tests PRIVATE -Wall -Wextra -O2 -UNDEBUG)
    endif()
    add_test(NAME surface_occupancy_tests COMMAND fs_surface_occupancy_tests)
    if (WIN32)
        add_test(NAME shader_compile_tests
            COMMAND fs_shader_compile_tests "${CMAKE_CURRENT_SOURCE_DIR}/src/framegen/shaders"
                "$<TARGET_FILE_DIR:FlowScale>/shaders/framegen")
    endif()
endif()

if (TARGET FlowScale)
    install(TARGETS FlowScale RUNTIME DESTINATION .)
    install(FILES src/neural/models/neural_hlsl_weights.bin DESTINATION models)
    install(DIRECTORY src/framegen/shaders/ DESTINATION shaders/framegen)
    install(FILES LICENSE THIRD_PARTY_NOTICES.md README.md DESTINATION .)
    install(FILES docs/BUILDING.md docs/FRAME_DIAGNOSTICS.md docs/NEURAL_ENGINE.md DESTINATION docs)
    if (FLOWSCALE_WITH_NEURAL OR FLOWSCALE_RIFE_QUALITY)
        install(FILES "$<TARGET_FILE_DIR:FlowScale>/onnxruntime.dll" DESTINATION . OPTIONAL)
        install(FILES "$<TARGET_FILE_DIR:FlowScale>/DirectML.dll" DESTINATION . OPTIONAL)
        install(FILES "$<TARGET_FILE_DIR:FlowScale>/onnxruntime_providers_shared.dll" DESTINATION . OPTIONAL)
    endif()
endif()

if(MSVC)
    target_link_options(FlowScale PRIVATE /MANIFEST:NO)
endif()
