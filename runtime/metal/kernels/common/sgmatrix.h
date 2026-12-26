#pragma once

// Apple7/8 kernel adaptations from paperniuk/splash, apple7-m1-1.5
// https://github.com/paperniuk/splash/tree/5e0098eda1f7334bc99a5ab5196fcdcaa65f809f
#include "metal/kernels/common/apple78.h"
using namespace metal;

constant bool kFloatOperands = kUseApple78;

namespace sgmatrix {
// A lane's thread_elements() are M[fm][fn] and M[fm][fn + 1].
struct Lane {
  ushort fm;
  ushort fn;
};
inline Lane lane_map(uint lane) {
  const uint qid = lane >> 2;
  Lane l;
  l.fm = ushort((qid & 4) | ((lane >> 1) & 3));
  l.fn = ushort(((qid & 2) << 1) | ((lane & 1) << 1));
  return l;
}

template <typename T>
__attribute__((always_inline)) inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
  return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

// c += a x b. A simdgroup_matrix that outlives this call would be kept in thread memory, not registers.
template <typename T, typename U = T>
__attribute__((always_inline)) inline void
mma_acc(thread float2 &c, vec<T, 2> a, vec<U, 2> b) {
  simdgroup_matrix<T, 8, 8> A;
  simdgroup_matrix<U, 8, 8> B;
  simdgroup_matrix<float, 8, 8> C, D;
  te(A) = a;
  te(B) = b;
  te(C) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = te(D);
}
} // namespace sgmatrix
