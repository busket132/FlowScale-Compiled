// FlowScale — named user presets (%LOCALAPPDATA%\FlowScale\profiles.json).
//
// A preset snapshots generation and presentation settings and is selected
// explicitly by the user; presets are not bound to an application/process.
#pragma once
#include <string>
#include <vector>
#include "core/Settings.h"

namespace fs {

struct Profile {
    std::wstring name;          // display name
    Settings     settings;      // the stored snapshot (target fields ignored)
};

class ProfileStore {
public:
    // Loads %LOCALAPPDATA%\FlowScale\profiles.json (missing file = empty store).
    void Load();
    bool Save() const;

    const std::vector<Profile>& All() const { return profiles_; }

    void Upsert(const Profile& p);                 // matched by name
    bool Erase(const std::wstring& name);

private:
    std::vector<Profile> profiles_;
    std::wstring FilePath() const;
};

} // namespace fs
