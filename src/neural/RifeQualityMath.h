#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fs::rife {

// Source surfaces are BGRA8 or RGBA8 UNORM. Average 2x2 at original
// resolution before padding the half-scale RGB tensor to multiples of 32.
inline bool PackHalf(const uint8_t* src, size_t pitch, uint32_t width,
                     uint32_t height, bool bgra, std::vector<float>& chw) {
    if (!src || !width || !height || width>8192 || height>8192 || pitch<size_t(width)*4)
        return false;
    const uint32_t w=(width+1)/2, h=(height+1)/2, pw=(w+31)&~31u, ph=(h+31)&~31u;
    const size_t plane=size_t(pw)*ph;
    chw.assign(3*plane,0.0f);
    const int red=bgra ? 2 : 0, blue=bgra ? 0 : 2;
    for(uint32_t y=0;y<h;++y) for(uint32_t x=0;x<w;++x) {
        const auto* ap=src+size_t(y*2)*pitch+size_t(x*2)*4;
        const auto* bp=src+size_t(std::min(y*2+1,height-1))*pitch+size_t(x*2)*4;
        const int right=x*2+1<width ? 4 : 0;
        const size_t j=size_t(y)*pw+x;
        const auto tap=[&](int c) { return (ap[c]+ap[right+c]+bp[c]+bp[right+c])*(1.f/1020.f); };
        chw[j]=tap(red); chw[plane+j]=tap(1); chw[2*plane+j]=tap(blue);
    }
    return true;
}

// Only suppress obvious unrelated frames: require a broad color change
// and histogram separation. This deliberately is not a universal detector.
inline bool ObviousCut(const float* a, const float* b, uint32_t w, uint32_t h,
                       uint32_t pw, uint32_t ph) {
    if (!a || !b || !w || !h || w>pw || h>ph) return false;
    std::array<unsigned,64> histA{},histB{};
    size_t plane=size_t(pw)*ph;
    unsigned votes=0,total=0;
    for (uint32_t j=0;j<20;++j) for (uint32_t i=0;i<32;++i) {
        const size_t k=size_t((2*j+1)*h/40)*pw+(2*i+1)*w/64;
        std::array<float,3> c{},d{};float r=0;
        for (size_t z=0;z<3;++z) {
            c[z]=a[k+z*plane]; d[z]=b[k+z*plane]; r+=std::abs(c[z]-d[z]);
        }
        votes+=r>.57f; ++total;
        const auto ix=[](float v) { return std::clamp(int(v*4),0,3); };
        ++histA[ix(c[0])*16+ix(c[1])*4+ix(c[2])];
        ++histB[ix(d[0])*16+ix(d[1])*4+ix(d[2])];
    }
    unsigned overlap=0;
    for (size_t i=0;i<histA.size();++i) overlap+=std::min(histA[i],histB[i]);
    return votes*100>total*72 && overlap*100<total*54;
}

inline bool CropFields(const float* values, size_t count, uint32_t w, uint32_t h,
                       uint32_t pw, uint32_t ph, std::vector<float>& flow, std::vector<float>& mask) {
    if (!values || !w || !h || w>pw || h>ph || pw>4096 || ph>4096 ||
        count!=size_t(pw)*ph*5) return false;
    const size_t plane=size_t(pw)*ph;
    flow.resize(size_t(w)*h*4);
    mask.resize(size_t(w)*h);
    for(uint32_t y=0;y<h;++y) for(uint32_t x=0;x<w;++x) {
        const size_t k=size_t(y)*pw+x,j=size_t(y)*w+x;
        for (size_t c=0;c<5;++c) {
            const float v=values[c*plane+k];
            if (!std::isfinite(v)) return false;
            if (c<4) flow[4*j+c]=v;
            else mask[j]=std::clamp(v,0.f,1.f);
        }
    }
    return true;
}
}
