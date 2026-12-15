#include "gfx/ShaderPackage.h"
#include <chrono>
#include <iostream>

int main() {
    using namespace fs::shader_package;
    namespace f=std::filesystem;
    const auto dir=f::temp_directory_path()/("flowscale-package-test-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!f::create_directory(dir)) return 2;
    struct Cleanup {
        f::path path;
        ~Cleanup() { std::error_code ec; f::remove_all(path,ec); }
    } cleanup{dir};
    const auto shader=dir/"warp.hlsl";
    const auto main=PathFor(shader,"main");
    const auto other=PathFor(shader,"mainLocalSurfaceShared");
    const std::string source="This stands for exact source bytes.\r\n";
    const std::string code("DXBC\0abc",8);
    if (main==other || !PathFor(shader,"../bad").empty() ||
        !Save(main,source,code) || Load(main,source)!=code ||
        !Load(main,"changed source bytes").empty() ||
        !Load(main,std::string(source.size(),'x')).empty() ||
        !Load(main,"This stands for exact source bytes.\n").empty() ||
        !Load(other,source).empty() || Save(other,source,"BAD!")) return 1;

    const auto complete=f::file_size(main);
    f::resize_file(main,complete-1);
    if (!Load(main,source).empty()) return 1;
    if (!Save(main,source,code)) return 1;
    {
        std::ofstream append(main,std::ios::binary|std::ios::app);
        append.put('x');
    }
    if (!Load(main,source).empty()) return 1;
    if (!Save(main,source,code)) return 1;
    {
        std::fstream corrupt(main,std::ios::in|std::ios::out|std::ios::binary);
        corrupt.seekp(kMagic.size()+4);
        WriteU32(corrupt,static_cast<std::uint32_t>(kMaxCode+1));
    }
    if (!Load(main,source).empty()) return 1;
    std::cout << "shader package tests passed\n";
}
