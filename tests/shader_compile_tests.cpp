// Compile every runtime compute shader with the same D3DCompiler profile used
// by FlowScale. This is a compile-time CI smoke test; it does not require a GPU.
#ifdef _WIN32
#include "gfx/ShaderPackage.h"
#include <d3dcompiler.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: fs_shader_compile_tests <shader-directory> [package-directory]\n";
        return 2;
    }

    const std::filesystem::path shaderDirectory = std::filesystem::path(argv[1]);
    if (!std::filesystem::is_directory(shaderDirectory)) {
        std::cerr << "shader directory does not exist: " << shaderDirectory << '\n';
        return 2;
    }

    const std::filesystem::path packageDirectory = argc==3 ? argv[2] : "";
    if (!packageDirectory.empty() && !std::filesystem::is_directory(packageDirectory)) return 2;

    int failed = 0;
    int compiled = 0;
    const auto compile = [&](const std::filesystem::path& shader, const char* entryPoint) {

        std::ifstream file(shader,std::ios::binary);
        const std::string source((std::istreambuf_iterator<char>(file)),std::istreambuf_iterator<char>());
        if (source.empty()) { ++failed; return; }
        ID3DBlob* bytecode = nullptr;
        ID3DBlob* errors = nullptr;
        const auto label=shader.filename().string();
        // Keep this contract identical to CShader::Compile.
        const HRESULT hr = D3DCompile(source.data(),source.size(),label.c_str(),nullptr,nullptr,
            entryPoint, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &bytecode, &errors);

        if (FAILED(hr)) {
            std::cerr << "FAIL " << shader.filename().string() << ":" << entryPoint << " (0x"
                      << std::hex << static_cast<unsigned long>(hr) << std::dec << ")\n";
            if (errors && errors->GetBufferPointer())
                std::cerr << static_cast<const char*>(errors->GetBufferPointer()) << '\n';
            ++failed;
        } else {
            std::cout << "ok   " << shader.filename().string() << ":" << entryPoint << '\n';
            ++compiled;
            if (!packageDirectory.empty()) {
                const auto out=fs::shader_package::PathFor(packageDirectory/shader.filename(),entryPoint);
                const std::string_view blob(static_cast<const char*>(bytecode->GetBufferPointer()),
                                            bytecode->GetBufferSize());
                if (!fs::shader_package::Save(out,source,blob) ||
                    fs::shader_package::Load(out,source)!=blob) {
                    std::cerr << "Invalid shader package: " << out << '\n';
                    ++failed;
                }
            }
        }
        if (errors) errors->Release();
        if (bytecode) bytecode->Release();
    };
    for (const auto& entry : std::filesystem::directory_iterator(shaderDirectory)) {
        if (!entry.is_regular_file() || entry.path().extension() != L".hlsl") continue;
        compile(entry.path(), "main");
        if (entry.path().filename() == L"neural_guard.hlsl") {
            compile(entry.path(), "clean");
            compile(entry.path(), "resolve");
        }
        if (entry.path().filename() == L"neural_align.hlsl") {
            for (const char* ep : {"acceptMotion", "shiftInputs", "layerMask"}) compile(entry.path(), ep);
        }
        if (entry.path().filename() == L"neural_flow.hlsl") {
            for (const char* ep : {"mainConvPair", "mainConv3x3", "mainDwPw", "mainEnc0", "mainEnc1Norm", "mainCorr", "mainSynth"})
                compile(entry.path(), ep);
        }
        if (entry.path().filename() == L"warp_fast.hlsl") {
            compile(entry.path(), "mainContourAB");
            compile(entry.path(), "mainLocalSurfaceAB");
            compile(entry.path(), "mainLocalSurfaceFast");
            compile(entry.path(), "mainLocalSurfaceShared");
        }
    }

    std::cout << "D3DCompiler SM5 shaders: " << compiled << " compiled, "
              << failed << " failed\n";
    return failed == 0 && compiled > 0 ? 0 : 1;
}
#else
int main() { return 0; }
#endif
