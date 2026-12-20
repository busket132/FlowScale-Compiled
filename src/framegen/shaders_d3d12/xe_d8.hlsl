// FSNW v10: fixed d8 dimensions; shared math with generic kernels.
#define XE_SLICES 8
#define CS_FastDecLvl_In CS_XeD8In
#define CS_FastDec_DwPwOut CS_XeD8Out
#include "fastnet_v9.hlsl"
