#pragma once

#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Apple7/8 (M1/M2) register-matrix sparse attention (the Register tile of
// sparse_attention_tile.h): the MPP tile's lists, partition, masks, partials
// and statistics, on q8sgf's fragments. Each of the tile's G simdgroups owns
// eight fused rows and keeps their scores, softmax and O^T in registers, as
// q8sgf::tile does over a page. A step takes kSparseSgfBlocks list entries,
// 32 tokens: the entries' pages and places, and the step's values transposed
// to [dimension][token] (the dense page's value layout, which PV reads as
// q8sgf::tile does), go through threadgroup memory; each lane reads its keys
// and scales from the cache itself. Tokens of a slot past the list's end, of
// a block a row does not attend or past a row's causal end never contribute.
namespace q8sgf {

constant constexpr uint kSparseSgfBlocks = 32 / SPLASH_ATTENTION_BLOCK_TOKENS;
static_assert(SplashSparsePartitionBlocks % kSparseSgfBlocks == 0,
              "a partition unit is whole register steps");

template <typename CacheElement> struct SparseScratch {
  uint entries[kSparseSgfBlocks];
  SplashKvPage pages[kSparseSgfBlocks];
  uint places[kSparseSgfBlocks];
  alignas(16) CacheElement values[256 * 32];
};

// Copies the step's values, token-major in the cache, into the stage as
// [dimension][token]; tokens of a slot past the list's end are zero.
template <uint KVHeads, typename CacheElement>
inline void sparse_gather_values(threadgroup SparseScratch<CacheElement> &scratch,
                                 const SplashKvAddressing<KVHeads, 256, CacheElement> addressing,
                                 uint thread_index, uint threads) {
  constexpr uint D = 256;
  constexpr uint PerChunk = 16 / sizeof(CacheElement);
  constexpr uint RowChunks = D / PerChunk;
  for (uint chunk = thread_index; chunk < 32 * RowChunks; chunk += threads) {
    const uint token = chunk / RowChunks, first = chunk % RowChunks * PerChunk;
    const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
    uint4 data = 0;
    if (scratch.entries[slot] != SplashSparseNoEntry) {
      const uint page_token =
          scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
      device const CacheElement *row = addressing.page(scratch.pages[slot]).values + ulong(page_token) * D + first;
      data = *reinterpret_cast<device const uint4 *>(row);
    }
    thread const CacheElement *element = reinterpret_cast<thread const CacheElement *>(&data);
#pragma unroll
    for (uint e = 0; e < PerChunk; ++e)
      scratch.values[(first + e) * 32 + token] = element[e];
  }
}

// One simdgroup per query token. Its eight heads share every selected key.
// Compact the union list for that token and form Q K^T and P V directly
// from token-major KV. The other query tokens can select different blocks.
constant constexpr uint kCompactEntries = 64;
struct SelectedBlock {
  device const bfloat *keys;
  device const bfloat *values;
  uint tokens;
};

template <bool Located>
inline void compact_bf16_row(device const bfloat *queries, device const SplashKvPage *table,
                             SplashKvLayer kv, uint head, uint first, uint rows, device const uint *list,
                             uint begin, uint end, device const uint *locations, device const SplashKvPage *pages,
                             device float *partials, device float *statistics, ulong slot,
                             threadgroup SelectedBlock *blocks, uint sg, uint lane) {
  constexpr uint D = 256, Block = SPLASH_ATTENTION_BLOCK_TOKENS, BlocksPerPage = SplashKvPageTokens / Block;
  static_assert(Block == 4);
  const Lane l = lane_map(lane);
  const uint query = min(sg, rows - 1), causal = first + query + 1;
  const uint headRow = sg * 8 + l.fm;
  const SplashKvAddressing<2, D, bfloat> address(kv, head);
  uint packedQuery[D / 8];
  float2 output[D / 8];
#pragma unroll
  for (uint d = 0; d < D / 8; ++d) {
    const uint base = headRow * D + (d / 8) * 64 + (d % 8);
    packedQuery[d] = uint(as_type<ushort>(queries[base + 8 * l.fn])) |
                     (uint(as_type<ushort>(queries[base + 8 * (l.fn + 1)])) << 16);
    output[d] = 0;
  }
  float rowMax = -INFINITY, rowSum = 0;
  for (uint start = begin; start < end; start += kCompactEntries) {
    uint count = 0;
    for (uint offset = 0; offset < kCompactEntries && start + offset < end; offset += 32) {
      const uint entry = start + offset + lane < end ? list[start + offset + lane] : 0u;
      const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      const bool take = ((entry >> query) & 1u) && block * Block < causal;
      const uint rank = count + simd_prefix_exclusive_sum(uint(take));
      count += simd_sum(uint(take));
      if (take) {
        uint place = block % BlocksPerPage;
        SplashKvPage page;
        if constexpr (Located) {
          const uint location = locations[start + offset + lane];
          if (location == SPLASH_ATTENTION_PAGED) page = table[block / BlocksPerPage];
          else {
            page = pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
            place = location % BlocksPerPage;
          }
        } else page = table[block / BlocksPerPage];
        const auto tensors = address.page(page);
        blocks[rank] = {tensors.keys + place * Block * D, tensors.values + place * Block * D,
                        min(Block, causal - block * Block)};
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint at = 0; at < count; at += 8) {
      float2 scores[4];
      bool2 allowed[4];
      device const bfloat *values[4];
      float peak = rowMax;
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        const uint keyBlock = at + 2 * j + l.fn / Block;
        const uint valueBlock = at + 2 * j + l.fm / Block;
        const auto keys = blocks[min(keyBlock, count - 1)];
        const auto vals = blocks[min(valueBlock, count - 1)];
        const uint pos = l.fn % Block;
        allowed[j] = bool2(keyBlock < count && pos < keys.tokens, keyBlock < count && pos + 1 < keys.tokens);
        // Masked lanes have zero weight. Point their loads at the block's first valid value.
        values[j] = vals.values + (valueBlock < count && l.fm % Block < vals.tokens ? l.fm % Block : 0) * D;
        float2 score = 0;
        if (at + 2 * j < count) {
          device const bfloat *k = keys.keys + pos * D + 8 * l.fm;
#pragma unroll
          for (uint part = 0; part < D / 64; ++part) {
            const uint4 left = *reinterpret_cast<device const uint4 *>(k + 64 * part);
            const uint4 right = *reinterpret_cast<device const uint4 *>(k + 64 * part + D);
#pragma unroll
            for (uint t = 0; t < 8; ++t)
              mma(score, bfloat_pair(packedQuery[8 * part + t]), bfloat_halves(left[t / 2], right[t / 2], t & 1));
          }
        }
        scores[j] = select(float2(-INFINITY), score * 0.0625f, allowed[j]);
        peak = max(peak, max(scores[j].x, scores[j].y));
      }
      peak = max(peak, simd_shuffle_xor(peak, 1));
      peak = max(peak, simd_shuffle_xor(peak, 8));
      const float scale = peak == rowMax ? 1.0f : fast::exp(rowMax - peak);
      float sum = 0;
      float2 weights[4];
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        const float2 p = select(float2(0), fast::exp(scores[j] - peak), allowed[j]);
        weights[j] = float2(bfloat2(p));
        sum += p.x + p.y;
      }
      sum += simd_shuffle_xor(sum, 1);
      sum += simd_shuffle_xor(sum, 8);
      rowSum = rowSum * scale + sum;
      rowMax = peak;
#pragma unroll
      for (uint part = 0; part < D / 64; ++part) {
#pragma unroll
        for (uint t = 0; t < 8; ++t) output[8 * part + t] *= scale;
#pragma unroll
        for (uint j = 0; j < 4; ++j)
          if (at + 2 * j < count) {
            const uint4 lo = *reinterpret_cast<device const uint4 *>(values[j] + 64 * part + 8 * l.fn);
            const uint4 hi = *reinterpret_cast<device const uint4 *>(values[j] + 64 * part + 8 * (l.fn + 1));
#pragma unroll
            for (uint t = 0; t < 8; ++t)
              mma(output[8 * part + t], weights[j], bfloat_halves(lo[t / 2], hi[t / 2], t & 1));
          }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  device float *out = partials + (slot * 64 + headRow) * D;
#pragma unroll
  for (uint d = 0; d < D / 8; ++d) {
    const uint offset = (d / 8) * 64 + (d % 8) + 8 * l.fn;
    out[offset] = output[d].x;
    out[offset + 8] = output[d].y;
  }
  if (!l.fn) *reinterpret_cast<device float2 *>(statistics + (slot * 64 + headRow) * 2) = float2(rowMax, rowSum);
}

// One list of four or eight query rows x G heads over its split's run of its block
// list (`list`, `count` entries), or with a null list over its history's
// blocks, as splash_sparse_attention_tile. Takes 32 x G / Parts threads; every thread
// reaches each barrier.
template <uint KVHeads, uint QueryHeadsPerKVHead, typename CacheElement, bool Located, uint Parts>
__attribute__((always_inline)) inline void sparse_tile(
    device const bfloat *tile_queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    uint first_position, uint active_rows, device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, uint splits, uint split, device float *partials,
    device float *statistics, ulong slot, threadgroup SparseScratch<CacheElement> &scratch, SplashAttentionTree tree, device const uint *attended, uint sg, uint lane) {
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr uint G = QueryHeadsPerKVHead;
  // The caller offsets both outputs to this list's first row within the full slot.
  constexpr uint M = SPLASH_ATTENTION_TILE_ROWS * G;
  static_assert(Parts == 1 || Parts == 2, "one or two lists per tile");
  constexpr uint N = 32;
  constexpr uint D = 256;
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr uint AllRows = (1u << 8) - 1u;
  static_assert(D == 256, "fragment maps assume D = 256");
  static_assert(SPLASH_ATTENTION_TILE_ROWS == 8 &&
                    SPLASH_ATTENTION_BLOCK_ROW_BITS == 8,
                "one simdgroup per G fused rows of an eight-row tile");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  if constexpr (G == 8 && KVHeads == 2 && is_same<CacheElement, bfloat>::value) {
    if (!tree.rows && list && first_position >= 4096) {
      static_assert(sizeof(scratch.values) >= 8 * kCompactEntries * sizeof(SelectedBlock));
      auto blocks = reinterpret_cast<threadgroup SelectedBlock *>(scratch.values) + kCompactEntries * sg;
      compact_bf16_row<Located>(tile_queries, page_table, kv, kv_head, first_position, active_rows,
                                list, begin, end, locations, location_pages, partials, statistics, slot, blocks, sg, lane);
      return;
    }
  }
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  const uint thread_index = sg * 32 + lane;
  const Lane l = lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  // This lane's fused rows are row and row + 1, the columns of its fragments;
  // a tile row past the active ones mirrors the last active row.
  const uint row = sg * 8 + fn;
  const uint2 tile_row(min(row / G, active_rows - 1), min((row + 1) / G, active_rows - 1));
  const uint2 causal_end = first_position + tile_row + 1;
  const auto sees = [&](uint token, uint r) {
    if (!tree.rows || token < tree.anchor) return true;
    const uint path = tree.rows[r].ancestors & (attended ? attended[r] : ~0u);
    return ((path >> min(token - tree.anchor, 31u)) & 1u) != 0;
  };

  uint queries[4][8];
  {
    device const ushort *q0 = reinterpret_cast<device const ushort *>(tile_queries) + row * D;
    device const ushort *q1 = q0 + D;
#pragma unroll
    for (uint b = 0; b < 4; ++b)
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        const uint d = 64 * b + block_dimension(fm, t);
        queries[b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
      }
  }
  float2 output[32];
#pragma unroll
  for (uint d = 0; d < 32; ++d)
    output[d] = float2(0.0f);
  float2 row_max(-INFINITY), row_sum(0.0f);
  const SplashKvAddressing<KVHeads, D, CacheElement> addressing(kv, kv_head);

  for (uint step = begin; step < end; step += kSparseSgfBlocks) {
    if (thread_index < kSparseSgfBlocks) {
      const uint index = step + thread_index;
      uint entry = SplashSparseNoEntry;
      if (index < end)
        entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
      if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
        entry = SplashSparseNoEntry;
      const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      scratch.entries[thread_index] = entry;
      if constexpr (Located) {
        const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
        const bool paged = location == SPLASH_ATTENTION_PAGED;
        scratch.pages[thread_index] = entry == SplashSparseNoEntry ? SplashKvPage(0)
                                      : paged ? page_table[block / PageBlocks]
                                              : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
        scratch.places[thread_index] = (paged ? block : location) % PageBlocks;
      } else {
        scratch.pages[thread_index] = entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
        scratch.places[thread_index] = block % PageBlocks;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sparse_gather_values<KVHeads, CacheElement>(scratch, addressing, thread_index, 32 * G / Parts);

    // This lane's four score tokens page_token(fm, s): which rows attend
    // each, its key rows, and for INT8 its scales.
    bool2 allowed[4];
    device const CacheElement *key_rows[4];
    float key_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float value_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      const uint token = page_token(fm, s), slot_index = token / BlockTokens;
      const uint entry = scratch.entries[slot_index];
      const bool valid = entry != SplashSparseNoEntry;
      const uint position = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + token % BlockTokens;
      allowed[s] = bool2(valid && ((entry >> tile_row.x) & 1u) && position < causal_end.x && sees(position, tile_row.x),
                         valid && ((entry >> tile_row.y) & 1u) && position < causal_end.y && sees(position, tile_row.y));
      key_rows[s] = nullptr;
      if (valid) {
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot_index]);
        const uint page_token_index = scratch.places[slot_index] * BlockTokens + token % BlockTokens;
        key_rows[s] = tensors.keys + ulong(page_token_index) * D;
        if constexpr (Quantized) {
          key_scale[s] = tensors.key_scales[page_token_index];
          value_scale[s] = tensors.value_scales[page_token_index];
        }
      }
    }

    float2 scores[4];
#pragma unroll
    for (uint s = 0; s < 4; ++s)
      scores[s] = float2(0.0f);
#pragma unroll
    for (uint b = 0; b < 4; ++b)
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        KeyRun<CacheElement> run{};
        if (key_rows[s]) run.load(key_rows[s] + 64 * b + 8 * fn);
#pragma unroll
        for (uint t = 0; t < 8; ++t)
          mma(scores[s], run.step(t), bfloat_pair(queries[b][t]));
      }

    float2 local_max(-INFINITY);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      float2 score = scores[s];
      if constexpr (Quantized)
        score *= key_scale[s];
      score *= 0.0625f;
      scores[s] = float2(allowed[s].x ? score.x : -INFINITY, allowed[s].y ? score.y : -INFINITY);
      local_max = max(local_max, scores[s]);
    }
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
    local_max = max(local_max, simd_shuffle_xor(local_max, 4));
    local_max = max(local_max, simd_shuffle_xor(local_max, 16));
    const float2 next_max = max(row_max, local_max);
    float2 probability[4];
    float2 local_sum(0.0f);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      probability[s] = float2(allowed[s].x ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                              allowed[s].y ? fast::exp(scores[s].y - next_max.y) : 0.0f);
      local_sum += probability[s];
    }
    local_sum += simd_shuffle_xor(local_sum, 2);
    local_sum += simd_shuffle_xor(local_sum, 4);
    local_sum += simd_shuffle_xor(local_sum, 16);
    const float2 scale(next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f : fast::exp(row_max.x - next_max.x),
                       next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f : fast::exp(row_max.y - next_max.y));
    row_sum = row_sum * scale + local_sum;
    row_max = next_max;
    if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
#pragma unroll
      for (uint d = 0; d < 32; ++d)
        output[d] *= scale;
    }
    float2 weights[4];
#pragma unroll
    for (uint s = 0; s < 4; ++s)
      weights[s] = float2(allowed[s].x ? float(bfloat(probability[s].x * value_scale[s])) : 0.0f,
                          allowed[s].y ? float(bfloat(probability[s].y * value_scale[s])) : 0.0f);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const CacheElement *value_row = scratch.values + fm * N + 4 * fn;
#pragma unroll
    for (uint d = 0; d < 32; ++d) {
      ValueRun<CacheElement> run;
      run.load(value_row + d * 8 * N);
      mma(output[d], run.step(0), weights[0]);
      mma(output[d], run.step(1), weights[1]);
      mma(output[d], run.step(2), weights[2]);
      mma(output[d], run.step(3), weights[3]);
    }
    // PV's reads of the stage and every lane's reads of the entries end
    // before the next step replaces them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float *target = partials + slot * M * D;
#pragma unroll
  for (uint d = 0; d < 32; ++d) {
    target[row * D + 8 * d + fm] = output[d].x;
    target[(row + 1) * D + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    device float *stat = statistics + (slot * M + row) * 2;
    stat[0] = row_max.x;
    stat[1] = row_sum.x;
    stat[2] = row_max.y;
    stat[3] = row_sum.y;
  }
}
} // namespace q8sgf
