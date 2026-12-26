// OSFG / FlowIFRNet, FlowIFRNetLite & FlowFastNet — D3D12 Compute Shader Model 6.2 (-enable-16bit-types)
// Shared constants, FSNW v7/v8/v9 layer indices, and FP16 math helpers.
#ifndef IFRNET_COMMON_HLSLI
#define IFRNET_COMMON_HLSLI

// ===========================================================================
// FSNW v7 (FlowIFRNet, arch_id = 7, 43 layers)
// ===========================================================================
static const uint L_ENC_S1_0 = 0;   // Conv3x3 s2 (3 -> 16)
static const uint L_ENC_S1_2 = 1;   // DW3x3   s1 (16)
static const uint L_ENC_S1_3 = 2;   // PW1x1      (16 -> 16)
static const uint L_ENC_S2_0 = 3;   // Conv3x3 s2 (16 -> 24)
static const uint L_ENC_S2_2 = 4;   // Conv3x3 s1 (24 -> 24)
static const uint L_ENC_S3_0 = 5;   // Conv3x3 s2 (24 -> 32)
static const uint L_ENC_S3_2 = 6;   // Conv3x3 s1 (32 -> 32)
static const uint L_ENC_S4_0 = 7;   // Conv3x3 s2 (32 -> 48)
static const uint L_ENC_S4_2 = 8;   // Conv3x3 s1 (48 -> 48)
static const uint L_ENC_S5_0 = 9;   // Conv3x3 s2 (48 -> 48)
static const uint L_ENC_S5_2 = 10;  // Conv3x3 s1 (48 -> 48)

static const uint L_ROUTER_0 = 11;  // Linear (144 -> 32)
static const uint L_ROUTER_2 = 12;  // Linear (32 -> K)

static const uint L_D32_IN   = 13;  // PW1x1 (133 -> 48)
static const uint L_D32_DW   = 14;  // DW3x3 d2 (48)
static const uint L_D32_MOE  = 15;  // CondConv1x1 (K, 48 -> 48)
static const uint L_D32_DW2  = 16;  // DW3x3 d1 (48)
static const uint L_D32_PW2  = 17;  // PW1x1 (48 -> 48)
static const uint L_D32_OUT  = 18;  // Conv3x3 (48 -> 37)

static const uint L_D16_IN   = 19;  // PW1x1 (143 -> 48)
static const uint L_D16_DW   = 20;  // DW3x3 d2 (48)
static const uint L_D16_MOE  = 21;  // CondConv1x1 (K, 48 -> 48)
static const uint L_D16_DW2  = 22;  // DW3x3 d1 (48)
static const uint L_D16_PW2  = 23;  // PW1x1 (48 -> 48)
static const uint L_D16_OUT  = 24;  // Conv3x3 (48 -> 37)

static const uint L_D8_IN    = 25;  // PW1x1 (102 -> 32)
static const uint L_D8_DW    = 26;  // DW3x3 d1 (32)
static const uint L_D8_MOE   = 27;  // CondConv1x1 (K, 32 -> 32)
static const uint L_D8_DW2   = 28;  // DW3x3 d1 (32)
static const uint L_D8_PW2   = 29;  // PW1x1 (32 -> 32)
static const uint L_D8_OUT   = 30;  // PW1x1 (32 -> 29)

static const uint L_D4_IN    = 31;  // PW1x1 (78 -> 24)
static const uint L_D4_DW    = 32;  // DW3x3 d1 (24)
static const uint L_D4_MOE   = 33;  // CondConv1x1 (K, 24 -> 24)
static const uint L_D4_DW2   = 34;  // DW3x3 d1 (24)
static const uint L_D4_PW2   = 35;  // PW1x1 (24 -> 24)
static const uint L_D4_OUT   = 36;  // PW1x1 (24 -> 21)

static const uint L_D2_IN    = 37;  // PW1x1 (54 -> 16)
static const uint L_D2_DW    = 38;  // DW3x3 d1 (16)
static const uint L_D2_MOE   = 39;  // CondConv1x1 (K, 16 -> 16)
static const uint L_D2_DW2   = 40;  // DW3x3 d1 (16)
static const uint L_D2_PW2   = 41;  // PW1x1 (16 -> 16)
static const uint L_D2_OUT   = 42;  // PW1x1 (16 -> 44)

static const uint MOE_OFF_D32    = 0;
static const uint MOE_OFF_D16    = 588;
static const uint MOE_OFF_D8     = 1176;
static const uint MOE_OFF_D4     = 1440;
static const uint MOE_OFF_D2     = 1590;
static const uint MOE_TOTAL_VEC4 = 1658;

// ===========================================================================
// FSNW v8 (FlowIFRNetLite, arch_id = 8, 29 layers)
// ===========================================================================
static const uint L8_ROUTER_0   = 8;   // Linear (120 -> 32)
static const uint L8_ROUTER_2   = 9;   // Linear (32 -> K)

static const uint L8_D32_MOE    = 12;  // CondConv1x1 (K, 40 -> 40)
static const uint L8_D16_MOE    = 16;  // CondConv1x1 (K, 32 -> 32)
static const uint L8_D8_MOE     = 20;  // CondConv1x1 (K, 24 -> 24)
static const uint L8_D4_MOE     = 24;  // CondConv1x1 (K, 20 -> 20)
static const uint L8_SYNTH_IN   = 26;  // PW1x1 (30 -> 16), DW(27), Out(28)

static const uint MOE8_OFF_D32    = 0;
static const uint MOE8_OFF_D16    = 410;
static const uint MOE8_OFF_D8     = 674;
static const uint MOE8_OFF_D4     = 824;
static const uint MOE8_TOTAL_VEC4 = 929;

// FSNW v12 (FlowFastNetV5 K=4) Router & MoE layout (25 layers + 4 appended src-offset slots at 26..29)
static const uint L12_ROUTER_0      = 23;  // Linear (120 -> 32)
static const uint L12_ROUTER_2      = 24;  // Linear (32 -> K)
static const uint L12_MOE_SRC_D32   = 26;  // Expert slabs for layer 6  (d32.pw: 32->32, 264 vec4/expert)
static const uint L12_MOE_SRC_D16   = 27;  // Expert slabs for layer 10 (d16.pw: 32->32, 264 vec4/expert)
static const uint L12_MOE_SRC_D8    = 28;  // Expert slabs for layer 14 (d8.pw:  32->32, 264 vec4/expert)
static const uint L12_MOE_SRC_D4    = 29;  // Expert slabs for layer 18 (d4.pw:  24->24, 150 vec4/expert)
static const uint MOE12_OFF_D32     = 0;
static const uint MOE12_OFF_D16     = 264;
static const uint MOE12_OFF_D8      = 528;
static const uint MOE12_OFF_D4      = 792;
static const uint MOE12_TOTAL_VEC4  = 942;

// ===========================================================================
// FSNW v9 (FlowFastNet, arch_id = 9, 18 layers, zero-MoE)
// ===========================================================================
static const uint L9_ENC_S4     = 0;   // Conv4x4 s4 (3 -> 24)
static const uint L9_ENC_S8     = 1;   // Conv3x3 s2 (24 -> 32)
static const uint L9_ENC_S16    = 2;   // Conv3x3 s2 (32 -> 40)
static const uint L9_D16_IN     = 3;   // PW1x1 (99 -> 32), DW(4), PW(5), Out3x3(6)
static const uint L9_D8_IN      = 7;   // PW1x1 (86 -> 32), DW(8), PW(9), Out1x1(10)
static const uint L9_D4_IN      = 11;  // PW1x1 (70 -> 24), DW(12), PW(13), Out1x1(14)
static const uint L9_SYNTH_IN   = 15;  // PW1x1 (30 -> 16), DW(16), Out1x1(17)

inline float16_t4 LeakyRelu01(float16_t4 x) {
    return max(x, x * (float16_t)0.1h);
}

inline float LeakyRelu01f(float x) {
    return max(x, x * 0.1f);
}

inline float SigmoidF(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -20.0f, 20.0f)));
}

inline float SmoothstepF(float edge0, float edge1, float x) {
    float t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

// Load zero-padded Texture2DArray slice at integer pixel coordinate
inline float16_t4 LoadZeroPad(Texture2DArray<float16_t4> tex, int2 p, uint slice, int2 size) {
    if (p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y) {
        return (float16_t4)0.0h;
    }
    return tex.Load(int4(p.x, p.y, (int)slice, 0));
}

// Load clamp-to-edge Texture2DArray slice at integer pixel coordinate
inline float16_t4 LoadClamp(Texture2DArray<float16_t4> tex, int2 p, uint slice, int2 size) {
    int2 c = clamp(p, int2(0, 0), size - 1);
    return tex.Load(int4(c.x, c.y, (int)slice, 0));
}

#endif // IFRNET_COMMON_HLSLI
