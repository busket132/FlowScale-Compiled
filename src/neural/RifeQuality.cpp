#include "neural/RifeQuality.h"
#include "neural/RifeQualityMath.h"
#include "util/Log.h"
#include <onnxruntime_cxx_api.h>
#include <filesystem>
#include <stdexcept>

namespace fs {
struct RifeState {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "FlowScaleRIFE"};
    std::unique_ptr<Ort::Session> session;
};
RifeQuality::RifeQuality() = default;
RifeQuality::~RifeQuality() = default;

void RifeQuality::Shutdown() {
    state_.reset(); warp_={}; staging_.Reset();
    fieldView_.Reset(); maskView_.Reset(); field_.Reset(); mask_.Reset();
    backupUav_.Reset(); backupView_.Reset(); backup_.Reset();
    a_.clear(); b_.clear(); packed_.clear(); visibility_.clear();
    device_=nullptr; failed_=directML_=pure_=false;
}

bool RifeQuality::Init(Device& dev,uint32_t w,uint32_t h,const std::wstring& shaderDir) {
    Shutdown();
    if (!w || !h || w>7680 || h>4320) return false;
    const std::wstring path=(std::filesystem::path(ModelsDir()) / L"rife46_flow.onnx").wstring();
    try {
        if (!std::filesystem::is_regular_file(path)) {
            LOGW("RIFE Quality inactive: models/rife46_flow.onnx not found");
            return false;
        }
        auto candidate=std::make_unique<RifeState>();
        auto configure=[](Ort::SessionOptions& opts) {
            opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            opts.SetIntraOpNumThreads(3);
        };
        // Official DirectML build exports this from onnxruntime.dll. Match
        // the D3D11 capture adapter by LUID rather than assuming adapter zero.
        HMODULE rt=GetModuleHandleW(L"onnxruntime.dll");
        using AppendProvider=OrtStatus* (ORT_API_CALL *)(OrtSessionOptions*,int);
        auto append=rt ? reinterpret_cast<AppendProvider>(
            GetProcAddress(rt,"OrtSessionOptionsAppendExecutionProvider_DML")) : nullptr;
        int adapter=-1;
        if (append && dev.Factory()) {
            for (UINT i=0;i<64;++i) {
                CPtr<IDXGIAdapter1> value;
                if (FAILED(dev.Factory()->EnumAdapters1(i,value.GetAddressOf()))) break;
                DXGI_ADAPTER_DESC1 desc{};
                if (FAILED(value->GetDesc1(&desc))) continue;
                const uint64_t id=(uint64_t(uint32_t(desc.AdapterLuid.HighPart))<<32) |
                                  uint64_t(desc.AdapterLuid.LowPart);
                if (id==dev.AdapterLuid()) { adapter=static_cast<int>(i); break; }
            }
        }
        if (adapter>=0) {
            try {
                Ort::SessionOptions opts;
                configure(opts);
                opts.DisableMemPattern();
                opts.SetExecutionMode(ORT_SEQUENTIAL);
                Ort::ThrowOnError(append(opts,adapter));
                candidate->session=std::make_unique<Ort::Session>(candidate->env,path.c_str(),opts);
                directML_=true;
            } catch (const Ort::Exception& e) {
                LOGW("RIFE DirectML unavailable: %s",e.what());
            }
        }
        if (!candidate->session) {
            // CPU explicitly opt-in: it can block a capture on this lab path.
            wchar_t v[2]{};
            if (GetEnvironmentVariableW(L"FLOWSCALE_RIFE_ALLOW_CPU",v,2)!=1 || v[0]!=L'1') {
                LOGW("RIFE Quality inactive: no DirectML session on capture adapter");
                return false;
            }
            Ort::SessionOptions opts;
            configure(opts);
            candidate->session=std::make_unique<Ort::Session>(candidate->env,path.c_str(),opts);
        }
        if (candidate->session->GetInputCount()!=3 || candidate->session->GetOutputCount()!=1)
            throw std::runtime_error("unexpected RIFE model contract");
        if (!warp_.Compile(dev.Dev(),(std::filesystem::path(shaderDir) / L"rife_native.hlsl").wstring()))
            throw std::runtime_error("native RIFE warp compilation failed");

        w_=w;h_=h;fw_=(w+1)/2;fh_=(h+1)/2;pw_=(fw_+31)&~31u;ph_=(fh_+31)&~31u;
        field_=dev.CreateTexture(fw_,fh_,DXGI_FORMAT_R32G32B32A32_FLOAT,D3D11_BIND_SHADER_RESOURCE);
        mask_=dev.CreateTexture(fw_,fh_,DXGI_FORMAT_R32_FLOAT,D3D11_BIND_SHADER_RESOURCE);
        backup_=dev.CreateTexture(w_,h_,DXGI_FORMAT_R8G8B8A8_UNORM,
                                 D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS);
        if (!field_ || !mask_ || !backup_ ||
            FAILED(dev.Dev()->CreateUnorderedAccessView(backup_.Get(),nullptr,backupUav_.GetAddressOf())) ||
            FAILED(dev.Dev()->CreateShaderResourceView(backup_.Get(),nullptr,backupView_.GetAddressOf())) ||
            FAILED(dev.Dev()->CreateShaderResourceView(field_.Get(),nullptr,fieldView_.GetAddressOf())) ||
            FAILED(dev.Dev()->CreateShaderResourceView(mask_.Get(),nullptr,maskView_.GetAddressOf())))
            throw std::runtime_error("native RIFE flow textures unavailable");
        state_=std::move(candidate);
        device_=&dev;
        wchar_t mode[2]{};
        pure_=GetEnvironmentVariableW(L"FLOWSCALE_RIFE_PURE",mode,2)==1 && mode[0]==L'1';
        LOGI("RIFE Quality experiment ready: %ls, %s, analysis %ux%u, native %ux%u",
            Provider(),pure_ ? "pure" : "hybrid",fw_,fh_,w_,h_);
        return true;
    } catch (const std::exception& e) {
        LOGW("RIFE Quality unavailable: %s",e.what());
        Shutdown();
        return false;
    }
}

bool RifeQuality::Read(ID3D11Texture2D* src,std::vector<float>& dst) {
    if (!src) return false;
    D3D11_TEXTURE2D_DESC desc{};
    src->GetDesc(&desc);
    const bool bgra=desc.Format==DXGI_FORMAT_B8G8R8A8_UNORM;
    if ((!bgra && desc.Format!=DXGI_FORMAT_R8G8B8A8_UNORM) || desc.Width!=w_ ||
        desc.Height!=h_ || desc.SampleDesc.Count!=1 || desc.ArraySize!=1 || desc.MipLevels!=1) return false;
    D3D11_TEXTURE2D_DESC old{};
    if (staging_) staging_->GetDesc(&old);
    if (!staging_ || old.Format!=desc.Format) {
        staging_.Reset();
        desc.Usage=D3D11_USAGE_STAGING; desc.BindFlags=0;
        desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ; desc.MiscFlags=0;
        if (FAILED(device_->Dev()->CreateTexture2D(&desc,nullptr,staging_.GetAddressOf()))) return false;
    }
    auto* ctx=device_->Ctx();
    ctx->CopyResource(staging_.Get(),src);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(ctx->Map(staging_.Get(),0,D3D11_MAP_READ,0,&mapped))) return false;
    bool ok=false;
    try {
        ok=rife::PackHalf(static_cast<const uint8_t*>(mapped.pData),mapped.RowPitch,w_,h_,bgra,dst);
    } catch (...) {
        ctx->Unmap(staging_.Get(),0);
        throw;
    }
    ctx->Unmap(staging_.Get(),0);
    return ok;
}

RifeQuality::Result RifeQuality::Render(ID3D11Texture2D* a, ID3D11Texture2D* b,
                   ID3D11ShaderResourceView* aView, ID3D11ShaderResourceView* bView,
                   ID3D11SamplerState* sampler, ID3D11UnorderedAccessView* output, float t) {
    if (!Ready() || !aView || !bView || !sampler || !output || !(t>0.f && t<1.f))
        return Result::NotAvailable;
    try {
        if (!Read(a,a_) || !Read(b,b_)) throw std::runtime_error("capture surface unavailable");
        const bool cut=rife::ObviousCut(a_.data(),b_.data(),fw_,fh_,pw_,ph_);
        if (cut) {
            packed_.assign(size_t(fw_)*fh_*4,0.f);
            visibility_.assign(size_t(fw_)*fh_,t<0.5f ? -2.f : -1.f);
        } else {
            const int64_t dims[]={1,3,ph_,pw_}, time[]={1};
            auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
            Ort::Value v[]={
                Ort::Value::CreateTensor<float>(mem,a_.data(),a_.size(),dims,4),
                Ort::Value::CreateTensor<float>(mem,b_.data(),b_.size(),dims,4),
                Ort::Value::CreateTensor<float>(mem,&t,1,time,1)};
            const char* inputs[]={"a","b","t"};
            const char* outputs[]={"result"};
            auto out=state_->session->Run(Ort::RunOptions{nullptr},inputs,v,3,outputs,1);
            auto info=out.at(0).GetTensorTypeAndShapeInfo();
            if (info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                info.GetShape()!=std::vector<int64_t>({1,5,ph_,pw_}) ||
                !rife::CropFields(out[0].GetTensorData<float>(),info.GetElementCount(),
                                 fw_,fh_,pw_,ph_,packed_,visibility_))
                throw std::runtime_error("invalid RIFE flow/mask output");
            // Uniform positive tag distinguishes pure interpolation from hybrid.
            if (pure_) for (float& weight : visibility_) weight+=2.f;
        }
        auto* ctx=device_->Ctx();
        ctx->UpdateSubresource(field_.Get(),0,nullptr,packed_.data(),fw_*16,0);
        ctx->UpdateSubresource(mask_.Get(),0,nullptr,visibility_.data(),fw_*4,0);
        ID3D11ShaderResourceView* srvs[]={aView,bView,fieldView_.Get(),maskView_.Get(),backupView_.Get()};
        ctx->CSSetShaderResources(0,5,srvs);
        ctx->CSSetSamplers(1,1,&sampler);
        ctx->CSSetUnorderedAccessViews(0,1,&output,nullptr);
        ctx->CSSetShader(warp_.Get(),nullptr,0);
        ctx->Dispatch((w_+7)/8,(h_+7)/8,1);
        ID3D11UnorderedAccessView* nullOut=nullptr;
        ID3D11ShaderResourceView* nullIn[5]{};
        ctx->CSSetUnorderedAccessViews(0,1,&nullOut,nullptr);
        ctx->CSSetShaderResources(0,5,nullIn);
        ctx->CSSetShader(nullptr,nullptr,0);
        return cut ? Result::SceneCut : Result::Neural;
    } catch (const std::exception& e) {
        LOGW("RIFE Quality stopped for this activation, returning to optical flow: %s",e.what());
        failed_=true;
        return Result::NotAvailable;
    }
}
}
