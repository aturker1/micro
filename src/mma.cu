#include "tmem.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

// FP8 MMA on every SM, queued back to back: M=128, N up to 192, K up to 192.
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Result { unsigned long long clocks, ns; unsigned errors; };  // one per CTA (= per SM)
__device__ unsigned shared_address(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }
__device__ unsigned long long timer(bool ns) {
    unsigned long long t;
    if (ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    else asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory");
    return t;
}
// K-major, unswizzled: eight rows of 16-byte vectors, then the next K vector; KB bytes per row.
__device__ int offset(int row, int k, int KB) { return row / 8 * (8 * KB) + k / 16 * 128 + row % 8 * 16 + k % 16; }
__device__ unsigned long long descriptor(const void* p, int KB) {
    return (shared_address(p) >> 4) | (8ull << 16) | ((unsigned long long)(KB / 2) << 32) | (1ull << 46);
}
template<int N>
__device__ void mma(unsigned d, unsigned long long a, unsigned long long b, bool accumulate) {
    // FP32 output, E4M3 A/B, M=128; native K=32.
    constexpr unsigned idesc = (1u << 4) | (unsigned(N >> 3) << 17) | (8u << 24);
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(unsigned(accumulate)) : "memory");
}
// Normal-distributed value from a hash. Random operands toggle more bits than small
// integers, so they draw more power and give the power-capped clock.
__device__ float hash_normal(unsigned i) {
    i *= 0x85ebca6bu; i ^= i >> 13; i *= 0xc2b2ae35u; i ^= i >> 16;
    const float u0 = ((i & 0xffff) + 0.5f) / 65536.f, u1 = ((i >> 16) + 0.5f) / 65536.f;
    return sqrtf(-2.f * __logf(u0)) * __cosf(6.2831853f * u1);
}

template<int N, int Atoms>
__global__ void measure(Result* results, int repeats, bool random) {
    constexpr int KB = Atoms * 32, Rows = N > 128 ? N : 128;
    extern __shared__ __align__(128) unsigned char a[];  // A: 128 rows, then B: N rows, KB bytes each
    unsigned char* b = a + 128 * KB;
    __shared__ unsigned base;
    __shared__ unsigned long long barrier;
    const int tid = threadIdx.x;
    // Pattern: A[m][k] = (m%3+1)(k%2+1), B[n][k] = (n%5+1)(k odd ? 1 : -1); each k pair adds A_m B_n.
    for (int i = tid; i < Rows * KB; i += 128) {
        const int row = i / KB, k = i % KB;
        const unsigned salt = i + 0x9e3779b9u * (2 * blockIdx.x + 1);
        if (row < 128) a[offset(row, k, KB)] = __nv_fp8_e4m3(random ? hash_normal(salt) : float((row % 3 + 1) * (k % 2 + 1))).__x;
        if (row < N) b[offset(row, k, KB)] = __nv_fp8_e4m3(random ? hash_normal(~salt) : float((row % 5 + 1) * (k % 2 ? 1 : -1))).__x;
    }
    const unsigned bar = shared_address(&barrier);
    if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    if (tid < 32) {
        const unsigned holding = shared_address(&base);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(holding) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    Result& result = results[blockIdx.x];
    if (tid == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const auto da = descriptor(a, KB), db = descriptor(b, KB);
        const auto start_ns = timer(true), start = timer(false);
        #pragma unroll 1
        for (int iteration = 0; iteration < repeats; ++iteration) {
            #pragma unroll
            for (int atom = 0; atom < Atoms; ++atom)
                mma<N>(base, da + atom * 16, db + atom * 16, iteration != 0 || atom != 0);
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(bar) : "memory");
        asm volatile("{ .reg .pred p; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; "
                     "@!p bra wait_loop; }" :: "r"(bar) : "memory");
        result.clocks = timer(false) - start;
        result.ns = timer(true) - start_ns;
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (!random) {  // exact: lane = row, column = n
        unsigned errors = 0;
        for (int c0 = 0; c0 < N; c0 += 8) {
            unsigned words[8];
            tmem_load(words, base + ((tid / 32 * 32) << 16) + c0);
            tmem_wait_load();
            for (int i = 0; i < 8; ++i)
                errors += __uint_as_float(words[i]) != float(16 * Atoms * repeats * (tid % 3 + 1) * ((c0 + i) % 5 + 1));
        }
        atomicAdd(&result.errors, errors);
    }
    __syncthreads();
    if (tid < 32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(base) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
}

// Operands plus padding: exactly one CTA fits on each SM.
constexpr int kSmemBytes = 128 * 1024;
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template<int N, int Atoms>
std::vector<Result> launch(Result* device, int sms, int repeats, bool random) {
    static_assert((128 + N) * Atoms * 32 <= kSmemBytes);
    check(cudaFuncSetAttribute(measure<N, Atoms>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    check(cudaMemset(device, 0, sizeof(Result) * sms));
    measure<N, Atoms><<<sms, 128, kSmemBytes>>>(device, repeats, random);
    check(cudaGetLastError());
    std::vector<Result> r(sms);
    check(cudaMemcpy(r.data(), device, sizeof(Result) * sms, cudaMemcpyDeviceToHost));
    for (auto& c : r) if (c.errors) throw std::runtime_error("MMA output validation failed");
    return r;
}

// Validate with the integer pattern, then ~seconds of random operands (power-capped steady clock).
template<int N, int Atoms>
void report(Result* device, int sms, double seconds) {
    launch<N, Atoms>(device, sms, 2, false);
    const int repeats = int(seconds * 1.9e9 / (Atoms * std::max(50.0, N / 2.0)));  // ~clocks per iteration
    std::vector<double> mhz, ns;
    for (auto& r : launch<N, Atoms>(device, sms, repeats, true)) {
        mhz.push_back(1000.0 * r.clocks / r.ns);
        ns.push_back(double(r.ns));
    }
    const double flops = 2.0 * 128 * N * Atoms * 32 * double(repeats) * sms;
    std::printf("128x%3dx%3d %6.0f %8.2f %8.1f\n", N, Atoms * 32, median(mhz), flops / median(ns) / 1e6,
                median(ns) / repeats);
    std::fflush(stdout);
}
template<int N, int... Atoms>
void shape(Result* device, int sms, double seconds) { (report<N, Atoms>(device, sms, seconds), ...); }
template<int... Ns>
void sweep(Result* device, int sms, double seconds) { (shape<Ns, 1, 2, 3, 4, 5, 6>(device, sms, seconds), ...); }
} // namespace
int main(int argc, char** argv) {
    try {
        const double seconds = argc > 1 ? std::atof(argv[1]) : 1.0;
        cudaDeviceProp prop; check(cudaGetDeviceProperties(&prop, 0));
        const int sms = prop.multiProcessorCount;
        std::printf("%s: FP8 MMA on %d SMs, random operands, ~%.1f s per shape\n", prop.name, sms, seconds);
        std::puts("M x  N x  K    MHz  PFLOP/s  ns/MMA");
        Result* device; check(cudaMalloc(reinterpret_cast<void**>(&device), sizeof(Result) * sms));
        sweep<16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192>(device, sms, seconds);
        check(cudaFree(device));
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
