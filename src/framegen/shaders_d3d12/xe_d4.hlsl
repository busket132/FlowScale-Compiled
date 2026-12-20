// FSNW v10: fixed d4 dimensions; shared math with generic kernels.
#define XE_SLICES 6
#define CS_FastDecLvl_In CS_XeD4In
#define CS_FastDec_DwPwOut CS_XeD4Out
#include "fastnet_v9.hlsl"
