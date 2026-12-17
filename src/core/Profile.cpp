#include "core/Profile.h"
#include "util/Common.h"
#include "util/Log.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>

namespace fs {

using json = nlohmann::json;

std::wstring ProfileStore::FilePath() const { return AppDataDir() + L"\\profiles.json"; }

void ProfileStore::Load() {
    profiles_.clear();
    if (AppDataDir().empty()) return;
    std::ifstream f{ std::filesystem::path(FilePath()) };
    if (!f) return;

    json j = json::parse(f, nullptr, false);
    if (j.is_discarded()) return;
    // Read the previous array format too; legacy process-match keys are ignored.
    const json* entries = j.is_array() ? &j :
        (j.is_object() && j.contains("presets") && j["presets"].is_array()
            ? &j["presets"] : nullptr);
    if (!entries) return;

    for (const auto& e : *entries) {
        Profile p;
        if (!e.is_object() || !e.contains("name") || !e["name"].is_string()) continue;
        p.name = Utf8ToWide(e["name"].get<std::string>());
        if (e.contains("settings") && e["settings"].is_object())
            p.settings.FromJson(e["settings"].dump());
        p.settings.targetHwnd = nullptr;
        p.settings.targetTitle.clear();
        p.settings.targetExe.clear();
        profiles_.push_back(std::move(p));
    }
    LOGI("Loaded %zu user presets", profiles_.size());
}

bool ProfileStore::Save() const {
    json j;
    j["version"] = 2;
    j["presets"] = json::array();
    for (const auto& p : profiles_) {
        Settings saved = p.settings;
        saved.targetHwnd = nullptr;
        saved.targetTitle.clear();
        saved.targetExe.clear();
        j["presets"].push_back({
            { "name",      WideToUtf8(p.name) },
            { "settings",  json::parse(saved.ToJson(), nullptr, false) },
        });
    }
    // Keep the last complete file if writing or replacing the new one fails.
    if (AppDataDir().empty()) {
        LOGE("Cannot locate Local AppData for presets");
        return false;
    }
    const std::filesystem::path target(FilePath());
    std::error_code error;
    std::filesystem::create_directories(target.parent_path(), error);
    if (error) {
        LOGE("Cannot create preset directory (error %d)", error.value());
        return false;
    }
    auto temporary = target;
    temporary += L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    const auto data = j.dump(2);
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    if (!file) {
        LOGE("Cannot create temporary preset file");
        return false;
    }
    file << data;
    file.close();
    if (file) {
        if (MoveFileExW(temporary.wstring().c_str(), target.wstring().c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
        LOGE("Cannot replace profiles.json (Win32 error %lu)",
             static_cast<unsigned long>(GetLastError()));
    } else {
        LOGE("Cannot finish writing presets");
    }
    std::filesystem::remove(temporary, error);
    return false;
}

void ProfileStore::Upsert(const Profile& p) {
    const auto it = std::find_if(profiles_.begin(), profiles_.end(),
        [&](const Profile& e) { return _wcsicmp(e.name.c_str(), p.name.c_str()) == 0; });
    if (it != profiles_.end()) *it = p; else profiles_.push_back(p);
}

bool ProfileStore::Erase(const std::wstring& name) {
    const auto it = std::remove_if(profiles_.begin(), profiles_.end(),
        [&](const Profile& e) { return _wcsicmp(e.name.c_str(), name.c_str()) == 0; });
    const bool removed = it != profiles_.end();
    profiles_.erase(it, profiles_.end());
    return removed;
}

} // namespace fs
