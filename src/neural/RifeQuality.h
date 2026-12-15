#pragma once
#include <memory>
#include <string>
#include <vector>
#include "gfx/CShader.h"
#include "gfx/Device.h"

namespace fs {
struct RifeState;

class RifeQuality {
public:
    RifeQuality();
    ~RifeQuality();
    void Shutdown();
    bool Init(Device& dev, uint32_t w, uint32_t h, const std::wstring& shaderDir);
    // Session or resource failure is latched so the caller falls back once.
    enum class Result { NotAvailable, Neural, SceneCut };
    Result Render(ID3D11Texture2D* a, ID3D11Texture2D* b,
                  ID3D11ShaderResourceView* aView, ID3D11ShaderResourceView* bView,
                  ID3D11SamplerState* sampler, ID3D11UnorderedAccessView* output, float t);
    ID3D11UnorderedAccessView* BackupUav() const { return backupUav_.Get(); }
    bool Pure() const { return pure_; }
    bool Ready() const { return bool(state_) && !failed_; }
    const wchar_t* Provider() const { return directML_ ? L"DirectML" : L"CPU"; }

private:
    bool Read(ID3D11Texture2D* src,std::vector<float>& dst);
    Device* device_=nullptr;
    uint32_t w_=0,h_=0,fw_=0,fh_=0,pw_=0,ph_=0;
    bool directML_=false, failed_=false, pure_=false;
    std::unique_ptr<RifeState> state_;
    CShader warp_;
    CPtr<ID3D11Texture2D> staging_,field_,mask_,backup_;
    CPtr<ID3D11ShaderResourceView> fieldView_,maskView_,backupView_;
    CPtr<ID3D11UnorderedAccessView> backupUav_;
    std::vector<float> a_,b_,packed_,visibility_;
};
}
