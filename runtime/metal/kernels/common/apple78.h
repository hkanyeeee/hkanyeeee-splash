#pragma once

#include <metal_stdlib>
using namespace metal;

// Optional. MetalBackend specializes only functions that use this constant on Apple7/8.
constant bool kApple78 [[function_constant(1023)]];
constant bool kUseApple78 = is_function_constant_defined(kApple78) && kApple78;
