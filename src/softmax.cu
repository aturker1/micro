#include "tmem.cuh"

#include <cuda_fp8.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kRows = 128;
constexpr int kCols = 128;
constexpr int kChunk = 32;
constexpr int kChunks = kCols / kChunk;
constexpr int kPackedCols = kCols / 4;  // Four E4M3 values in each TMEM column.
constexpr int kResidentTiles = 2;
constexpr int kValidationTiles = 3;
constexpr float kMaxOffset = 8.f;  // FA4's FP8 weight range shift in log2 units.
constexpr int kSmemBytes = 128 * 1024;  // Limit residency to one tile per SM.

struct Timing {
    unsigned long long clocks, ns;
};

struct RowStats {
    float maximum, sum, correction;
};

struct Output {
    unsigned weights[kPackedCols];
    RowStats stats;
};

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template<class T>
auto allocate(size_t count) {
    T* device = nullptr;
    check(cudaMalloc(&device, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&cudaFree)>(device, cudaFree);
}

__host__ __device__ float score(int row, int tile, int col) {
    if (row == 4) return -256.f;  // Tied maxima.
    if (row == 5 || (row == 6 && tile == 0)) return -INFINITY;

    unsigned bits = ((row * kResidentTiles + tile) * kCols + col + 1234u) * 0x85ebca6bu;
    bits = (bits ^ (bits >> 13)) * 0xc2b2ae35u;
    bits ^= bits >> 16;
    const unsigned sum = (bits & 255) + ((bits >> 8) & 255) + ((bits >> 16) & 255) + (bits >> 24);
    const float noise = (float(sum) - 510.f) / 64.f;
    if (row >= kChunks) return noise;

    // Cover each max-reduction chunk, large logits, and both directions of max change.
    const float offset = row % 2 ? 256.f : -256.f;
    const float peak = 16.375f + tile * (row % 2 ? -1.875f : 1.875f);
    return offset + (col == ((row + tile) % kChunks) * kChunk + 17 ? peak : noise);
}

__device__ __forceinline__ unsigned long long timestamp(bool ns) {
    unsigned long long t;
    if (ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    else asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ unsigned pack_e4m3(float a, float b, float c, float d) {
    unsigned packed;
    asm("{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3; mov.b32 %0, {lo, hi}; }"
        : "=r"(packed) : "f"(a), "f"(b), "f"(c), "f"(d));
    return packed;
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float2 add_pair(float2 a, float2 b) {
    float2 result;
    asm("{ .reg .b64 x, y; mov.b64 x, {%2, %3}; mov.b64 y, {%4, %5}; "
        "add.rn.f32x2 x, x, y; mov.b64 {%0, %1}, x; }"
        : "=f"(result.x), "=f"(result.y) : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    return result;
}

template<bool Online>
__device__ __forceinline__ void softmax_tile(unsigned source, unsigned dest, RowStats& stats,
                                            volatile float* correction_scale) {
    unsigned scores[kChunks][kChunk];
    float chunk_max[kChunks];
    #pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
#if __CUDA_ARCH__ == 1030
        chunk_max[chunk] = tmem_load_max32(scores[chunk], source + chunk * kChunk);
#else
        tmem_load(scores[chunk], source + chunk * kChunk);
#endif
    }
    tmem_wait_load();

#if __CUDA_ARCH__ != 1030
    #pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
        float highest = __uint_as_float(scores[chunk][0]);
        #pragma unroll
        for (int i = 1; i < kChunk; ++i) highest = fmaxf(highest, __uint_as_float(scores[chunk][i]));
        chunk_max[chunk] = highest;
    }
#endif
    float row_max = fmaxf(fmaxf(chunk_max[0], chunk_max[1]), fmaxf(chunk_max[2], chunk_max[3]));
    if constexpr (Online) row_max = fmaxf(row_max, stats.maximum);
    const float safe_max = row_max == -INFINITY ? 0.f : row_max;
    if constexpr (Online) {
        stats.correction = exp2_approx(stats.maximum - safe_max);
        stats.maximum = row_max;
        *correction_scale = stats.correction;  // Scale the previous O accumulator by this factor.
    }

    const float bias = kMaxOffset - safe_max;
    const float2 bias_pair = make_float2(bias, bias);
    float2 weights[kPackedCols][2];
    unsigned packed[kPackedCols];
    #pragma unroll
    for (int col = 0; col < kPackedCols; ++col) {
        const int key = 4 * col;
        const unsigned* s = &scores[key / kChunk][key % kChunk];
        const float2 x = add_pair(make_float2(__uint_as_float(s[0]), __uint_as_float(s[1])), bias_pair);
        const float2 y = add_pair(make_float2(__uint_as_float(s[2]), __uint_as_float(s[3])), bias_pair);
        const float2 w0 = make_float2(exp2_approx(x.x), exp2_approx(x.y));
        const float2 w1 = make_float2(exp2_approx(y.x), exp2_approx(y.y));
        packed[col] = pack_e4m3(w0.x, w0.y, w1.x, w1.y);
        if constexpr (Online) {
            weights[col][0] = w0;
            weights[col][1] = w1;
        }
    }
    tmem_store(dest, packed);
    tmem_wait_store();

    if constexpr (Online) {
        // Publish P before updating the FP32 row sum, as in the FA4 softmax warp.
        float2 sums[4] = {};
        #pragma unroll
        for (int col = 0; col < kPackedCols; ++col) {
            const int pair = 2 * (col % 2);
            sums[pair] = add_pair(sums[pair], weights[col][0]);
            sums[pair + 1] = add_pair(sums[pair + 1], weights[col][1]);
        }
        const float2 sum = add_pair(add_pair(sums[0], sums[1]), add_pair(sums[2], sums[3]));
        stats.sum = fmaf(stats.sum, stats.correction, sum.x + sum.y);
    }
}

template<bool Online, bool Validate>
__global__ void measure(Output* output, Timing* timings, int repeats) {
    __shared__ unsigned base;
    __shared__ float correction_scale[kRows];
    const int row = threadIdx.x;
    if (row < 32) {
        const unsigned shared = unsigned(__cvta_generic_to_shared(&base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(shared) : "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // One lane owns one row. Alternate two resident S tiles and two packed P slots.
    const unsigned source = base + (unsigned(row / 32 * 32) << 16);
    const unsigned dest = source + kResidentTiles * kCols;
    const int global_row = blockIdx.x * kRows + row;
    const int total_rows = gridDim.x * kRows;
    #pragma unroll 1
    for (int col = 0; col < kResidentTiles * kCols; col += kChunk) {
        unsigned values[kChunk];
        #pragma unroll
        for (int i = 0; i < kChunk; ++i)
            values[i] = __float_as_uint(score(global_row, col / kCols, col % kCols + i));
        tmem_store(source + col, values);
        tmem_wait_store();
    }
    __syncthreads();

    RowStats stats{-INFINITY, 0.f, 0.f};
    volatile float* const scale_slot = &correction_scale[row];
    const auto start_ns = Validate ? 0 : timestamp(true), start = Validate ? 0 : timestamp(false);
    #pragma unroll 1
    for (int iteration = 0; iteration < repeats; ++iteration) {
        const int tile = iteration % kResidentTiles;
        const unsigned p = dest + tile * kPackedCols;
        softmax_tile<Online>(source + tile * kCols, p, stats, scale_slot);
        if constexpr (Validate) {
            Output& result = output[iteration * total_rows + global_row];
            unsigned packed[kPackedCols];
            tmem_load(packed, p);
            tmem_wait_load();
            #pragma unroll
            for (int i = 0; i < kPackedCols; ++i) result.weights[i] = packed[i];
            result.stats = {stats.maximum, stats.sum, Online ? *scale_slot : 0.f};
        }
    }
    if constexpr (!Validate) {
        __syncthreads();
        if (row == 0) timings[blockIdx.x] = {timestamp(false) - start, timestamp(true) - start_ns};
        if constexpr (Online) output[global_row].stats = stats;
    }

    __syncthreads();
    if (row < 32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(base) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
}

template<bool Online>
void validate(Output* device_output, int sms) {
    check(cudaFuncSetAttribute(measure<Online, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    measure<Online, true><<<sms, kRows, kSmemBytes>>>(device_output, nullptr, kValidationTiles);
    check(cudaGetLastError());
    const int rows = sms * kRows;
    std::vector<Output> output(kValidationTiles * rows);
    check(cudaMemcpy(output.data(), device_output, output.size() * sizeof(Output), cudaMemcpyDeviceToHost));
    for (int row = 0; row < rows; ++row) {
        double running_max = -INFINITY, running_sum = 0.;
        for (int step = 0; step < kValidationTiles; ++step) {
            const auto& result = output[step * rows + row];
            const int tile = step % kResidentTiles;
            const double previous_max = running_max;
            running_max = Online ? previous_max : -INFINITY;
            for (int i = 0; i < kCols; ++i) running_max = std::max(running_max, double(score(row, tile, i)));
            const double safe_max = running_max == -INFINITY ? 0. : running_max;
            const double bias = kMaxOffset - safe_max;
            double tile_sum = 0.;
            for (int i = 0; i < kCols; ++i) {
                const double expected = std::exp2(score(row, tile, i) + bias);
                tile_sum += expected;
                // Tolerate FP32 exp2 rounding at E4M3 rounding boundaries.
                const unsigned lo = __nv_fp8_e4m3(float(expected * (1. - 1e-5))).__x;
                const unsigned hi = __nv_fp8_e4m3(float(expected * (1. + 1e-5))).__x;
                const unsigned actual = (result.weights[i / 4] >> (8 * (i % 4))) & 0xffu;
                if (actual < lo || actual > hi)
                    throw std::runtime_error("FP8 weight mismatch at step " + std::to_string(step) +
                                             ", row " + std::to_string(row) + ", column " + std::to_string(i));
            }
            if constexpr (Online) {
                const double correction = std::exp2(previous_max - safe_max);
                running_sum = running_sum * correction + tile_sum;
                const auto& actual = result.stats;
                if (actual.maximum != running_max ||
                    !(std::abs(actual.sum - running_sum) <= 1e-5 * running_sum) ||
                    !(std::abs(actual.correction - correction) <= 1e-5 * correction))
                    throw std::runtime_error("Online softmax stats mismatch at step " + std::to_string(step) +
                                             ", row " + std::to_string(row));
            }
        }
    }
}

template<class Container>
auto median(Container& values, unsigned long long Timing::*field) {
    auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end(),
                     [field](const Timing& a, const Timing& b) { return a.*field < b.*field; });
    return (*middle).*field;
}

template<bool Online>
void report(Output* output, Timing* device, int sms, int repeats) {
    check(cudaFuncSetAttribute(measure<Online, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    std::vector<Timing> timings(sms);
    std::array<Timing, 5> samples;
    for (int sample = -1; sample < int(samples.size()); ++sample) {
        measure<Online, false><<<sms, kRows, kSmemBytes>>>(output, device, repeats);
        check(cudaGetLastError());
        check(cudaMemcpy(timings.data(), device, sms * sizeof(Timing), cudaMemcpyDeviceToHost));
        if (sample >= 0) samples[sample] = {median(timings, &Timing::clocks), median(timings, &Timing::ns)};
    }
    const double clocks_per_tile = double(median(samples, &Timing::clocks)) / repeats;
    const double ns_per_tile = double(median(samples, &Timing::ns)) / repeats;
    std::printf("%-22s %12.1f %10.1f %12.2f\n", Online ? "FA4 online softmax" : "Tile max + exp2",
                clocks_per_tile, ns_per_tile, double(sms) * kRows * kCols / ns_per_tile);
}
}  // namespace

int main(int argc, char** argv) try {
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    const int repeats = argc > 1 ? std::stoi(argv[1]) : 262144;
    const int sms = argc > 2 ? std::stoi(argv[2]) : gpu.multiProcessorCount;
    if (argc > 3 || repeats <= 0 || sms <= 0 || sms > gpu.multiProcessorCount)
        throw std::runtime_error("Usage: softmax_bench [positive iterations] [SM count]");

    auto output = allocate<Output>(kValidationTiles * sms * kRows);
    auto timings = allocate<Timing>(sms);
    validate<false>(output.get(), sms);
    validate<true>(output.get(), sms);

    std::printf("%s: %dx%d FP32 scores to packed FP8 E4M3 via TMEM, %d SM(s), %d iterations\n",
                gpu.name, kRows, kCols, sms, repeats);
    std::puts("Both modes passed CPU reference validation.");
    std::printf("%-22s %12s %10s %12s\n", "Mode", "Clocks/tile", "ns/tile", "Gvalues/s");
    report<false>(output.get(), timings.get(), sms, repeats);
    report<true>(output.get(), timings.get(), sms, repeats);
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
