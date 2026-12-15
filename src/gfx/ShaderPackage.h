// FlowScale SM5 package: exact source snapshot followed by DXBC bytecode.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace fs::shader_package {

constexpr std::string_view kMagic = "FSDXBC01"; // CS 5.0, O3, no macros/includes
constexpr std::size_t kMaxSource = 2u*1024u*1024u;
constexpr std::size_t kMaxCode = 16u*1024u*1024u;

inline std::filesystem::path PathFor(const std::filesystem::path& shader,
                                    std::string_view entry) {
    if (entry.empty() || entry.size()>80 ||
        entry.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
            != std::string_view::npos) return {};
    auto out=shader;
    out += "." + std::string(entry) + ".fscso";
    return out;
}

inline void WriteU32(std::ostream& out, std::uint32_t v) {
    const std::array<unsigned char,4> bytes{
        static_cast<unsigned char>(v),static_cast<unsigned char>(v>>8u),
        static_cast<unsigned char>(v>>16u),static_cast<unsigned char>(v>>24u)};
    out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
}

inline bool ReadU32(std::istream& in, std::uint32_t& v) {
    std::array<unsigned char,4> bytes{};
    if (!in.read(reinterpret_cast<char*>(bytes.data()),bytes.size())) return false;
    v=std::uint32_t(bytes[0]) | std::uint32_t(bytes[1])<<8u |
      std::uint32_t(bytes[2])<<16u | std::uint32_t(bytes[3])<<24u;
    return true;
}

inline bool Save(const std::filesystem::path& path, std::string_view source,
                 std::string_view code) {
    if (path.empty() || source.empty() || source.size()>kMaxSource ||
        code.size()>kMaxCode || !code.starts_with("DXBC")) return false;
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    if (!out) return false;
    out.write(kMagic.data(),kMagic.size());
    WriteU32(out,static_cast<std::uint32_t>(source.size()));
    WriteU32(out,static_cast<std::uint32_t>(code.size()));
    out.write(source.data(),source.size());
    out.write(code.data(),code.size());
    out.close();
    return out.good();
}

inline std::string Load(const std::filesystem::path& path, std::string_view source) {
    if (path.empty() || source.empty() || source.size()>kMaxSource) return {};
    std::ifstream in(path,std::ios::binary);
    if (!in) return {};
    std::array<char,kMagic.size()> magic{};
    std::uint32_t sourceSize=0, codeSize=0;
    if (!in.read(magic.data(),magic.size()) ||
        std::string_view(magic.data(),magic.size())!=kMagic ||
        !ReadU32(in,sourceSize) || !ReadU32(in,codeSize) ||
        sourceSize!=source.size() || codeSize<4 || codeSize>kMaxCode) return {};
    std::string snapshot(sourceSize,'\0');
    if (!in.read(snapshot.data(),snapshot.size()) || snapshot!=source) return {};
    std::string code(codeSize,'\0');
    if (!in.read(code.data(),code.size()) || !code.starts_with("DXBC") ||
        in.peek()!=std::char_traits<char>::eof()) return {};
    return code;
}

} // namespace fs::shader_package
