#pragma once
#include <windows.h>
typedef UINT MMRESULT;
#ifndef TIMERR_NOERROR
#define TIMERR_NOERROR 0
#endif
inline MMRESULT timeBeginPeriod(UINT) { return TIMERR_NOERROR; }
inline MMRESULT timeEndPeriod(UINT) { return TIMERR_NOERROR; }
