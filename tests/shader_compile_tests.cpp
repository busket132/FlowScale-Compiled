// Compile every runtime compute shader with the same D3DCompiler profile used
// by FlowScale. This is a compile-time CI smoke test; it does not require a GPU.
#ifdef _WIN32
#include <d3dcompiler.h>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: fs_shader_compile_tests <shader-directory>\n";
        return 2;
    }

    const std::filesystem::path shaderDirectory = std::filesystem::path(argv[1]);
    if (!std::filesystem::is_directory(shaderDirectory)) {
        std::cerr << "shader directory does not exist: " << shaderDirectory << '\n';
        return 2;
    }

    int failed = 0;
    int compiled = 0;
    for (const auto& entry : std::filesystem::directory_iterator(shaderDirectory)) {
        if (!entry.is_regular_file() || entry.path().extension() != L".hlsl") continue;

        ID3DBlob* bytecode = nullptr;
        ID3DBlob* errors = nullptr;
        const HRESULT hr = D3DCompileFromFile(
            entry.path().c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
            "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
            &bytecode, &errors);

        if (FAILED(hr)) {
            std::cerr << "FAIL " << entry.path().filename().string() << " (0x"
                      << std::hex << static_cast<unsigned long>(hr) << std::dec << ")\n";
            if (errors && errors->GetBufferPointer())
                std::cerr << static_cast<const char*>(errors->GetBufferPointer()) << '\n';
            ++failed;
        } else {
            std::cout << "ok   " << entry.path().filename().string() << '\n';
            ++compiled;
        }
        if (errors) errors->Release();
        if (bytecode) bytecode->Release();
    }

    std::cout << "D3DCompiler SM5 shaders: " << compiled << " compiled, "
              << failed << " failed\n";
    return failed == 0 && compiled > 0 ? 0 : 1;
}
#else
int main() { return 0; }
#endif
