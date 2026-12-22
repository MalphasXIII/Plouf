#pragma once

// Included before MetalPerformancePrimitives, keeps its matrix products on the
// code path of a macOS 26 target. On macOS 27.2 (M6) the one it takes at a
// target of 27.0 gave gguf-projection's af8g32 prefill chunks wrong values
// under MTL_SHADER_VALIDATION=1 in most runs, whatever the dispatch order, and
// 26.4's in none. The Makefile includes it before every kernel.
#include <MetalPerformancePrimitives/__impl/MPPTensorOpsAvailability.h>
#undef __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0 0
