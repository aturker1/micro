#include "tmem.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

// NVFP4 MMA on every SM, queued back to back: M=128, N up to 192, K up to 192.
// E2M1 A/B with an E4M3 scale per 16 elements. One instruction = K=64 (32 bytes per row), or K=96
// (48 bytes) with the sm_103 "ultra" form (instruction descriptor bit 31, as CUTLASS SM103_MXF4_ULTRA).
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
// TMEM columns of the scale factors: 8 per instruction (4 per 128 rows; N > 128 needs two groups for B).
constexpr unsigned kSfa = 192, kSfb = 224;
template<bool Ultra> constexpr int kBytes = Ultra ? 48 : 32;  // bytes of each operand row per instruction
template<bool Ultra, int N>
__device__ void mma(unsigned d, unsigned long long a, unsigned long long b, int atom, bool accumulate) {
    // FP32 output, E2M1 A/B, K-major, E4M3 scales (scale_vec::4X), M=128.
    // K=64: E2M1 format 5. K=96 (ultra): MXF4 format 1 and k_size (bit 31) = 1.
    constexpr unsigned idesc = (Ultra ? (1u << 7) | (1u << 10) | (1u << 31) : (5u << 7) | (5u << 10))
                             | (unsigned(N >> 3) << 17) | (8u << 24);
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(d + kSfa + 8 * atom), "r"(d + kSfb + 8 * atom),
                    "r"(unsigned(accumulate)) : "memory");
}
__device__ unsigned hash(unsigned i) { i *= 0x85ebca6bu; i ^= i >> 13; i *= 0xc2b2ae35u; return i ^ i >> 16; }
// Normal-distributed value from a hash. Random operands toggle more bits than small
// integers, so they draw more power and give the power-capped clock.
__device__ float hash_normal(unsigned i) {
    i = hash(i);
    const float u0 = ((i & 0xffff) + 0.5f) / 65536.f, u1 = ((i >> 16) + 0.5f) / 65536.f;
    return sqrtf(-2.f * __logf(u0)) * __cosf(6.2831853f * u1);
}
// Nearest E2M1 code (sign in bit 3) for |x| in {0, .5, 1, 1.5, 2, 3, 4, 6}.
__device__ unsigned e2m1(float x) {
    const float m = fabsf(x);
    const unsigned c = m < .25f ? 0 : m < .75f ? 1 : m < 1.25f ? 2 : m < 1.75f ? 3 : m < 2.5f ? 4 : m < 3.5f ? 5 : m < 5.f ? 6 : 7;
    return c | (x < 0 && c ? 8u : 0u);
}
// Pattern: A[m][k] = (m%3+1)(k%2+1), B[n][k] = (n%4+1)(k odd ? 1 : -1); each k pair adds A_m B_n.
// Random: N(0, 2^2). Two E2M1 per byte, low nibble first.
__device__ unsigned char byte(bool is_b, int row, int kb, bool random, unsigned salt) {
    unsigned codes = 0;
    for (int h = 0; h < 2; ++h) {
        const int k = 2 * kb + h;
        const float v = random ? 2.f * hash_normal(2 * salt + h)
                      : is_b ? float((row % 4 + 1) * (k % 2 ? 1 : -1)) : float((row % 3 + 1) * (k % 2 + 1));
        codes |= e2m1(v) << (4 * h);
    }
    return (unsigned char)codes;
}

template<bool Ultra, int N, int Atoms>
__global__ void measure(Result* results, int repeats, bool random) {
    constexpr int KB = Atoms * kBytes<Ultra>, Rows = N > 128 ? N : 128;
    extern __shared__ __align__(128) unsigned char a[];  // A: 128 rows, then B: N rows, KB bytes each
    unsigned char* b = a + 128 * KB;
    __shared__ unsigned base;
    __shared__ unsigned long long barrier;
    const int tid = threadIdx.x;
    for (int i = tid; i < Rows * KB; i += 128) {
        const int row = i / KB, kb = i % KB;
        const unsigned salt = i + 0x9e3779b9u * (2 * blockIdx.x + 1);
        if (row < 128) a[offset(row, kb, KB)] = byte(false, row, kb, random, salt);
        if (row < N) b[offset(row, kb, KB)] = byte(true, row, kb, random, ~salt);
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
    // Scale factors: 1.0 (0x38) for the exact check; random E4M3 in [0.5, 2) like real NVFP4 scales.
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned lane = base + ((unsigned(tid) / 32 * 32) << 16);
    for (int c = 0; c < 32; ++c) {
        const unsigned h = hash(tid * 64 + c + blockIdx.x * 8192);
        const unsigned sa[1] = {random ? 0x30303030u | (h & 0x0f0f0f0fu) : 0x38383838u};
        const unsigned sb[1] = {random ? 0x30303030u | (h >> 4 & 0x0f0f0f0fu) : 0x38383838u};
        tmem_store(lane + kSfa + c, sa);
        tmem_store(lane + kSfb + c, sb);
    }
    tmem_wait_store();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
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
                mma<Ultra, N>(base, da + atom * kBytes<Ultra> / 2, db + atom * kBytes<Ultra> / 2, atom,
                              iteration != 0 || atom != 0);
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(bar) : "memory");
        asm volatile("{ .reg .pred p; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; "
                     "@!p bra wait_loop; }" :: "r"(bar) : "memory");
        result.clocks = timer(false) - start;
        result.ns = timer(true) - start_ns;
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (!random) {  // exact: lane = row, column = n; K/2 k pairs per instruction
        unsigned errors = 0;
        for (int c0 = 0; c0 < N; c0 += 8) {
            unsigned words[8];
            tmem_load(words, lane + c0);
            tmem_wait_load();
            for (int i = 0; i < 8; ++i)
                errors += __uint_as_float(words[i]) != float(kBytes<Ultra> * Atoms * repeats * (tid % 3 + 1) * ((c0 + i) % 4 + 1));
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

template<bool Ultra, int N, int Atoms>
std::vector<Result> launch(Result* device, int sms, int repeats, bool random) {
    static_assert((128 + N) * Atoms * kBytes<Ultra> <= kSmemBytes);
    check(cudaFuncSetAttribute(measure<Ultra, N, Atoms>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    check(cudaMemset(device, 0, sizeof(Result) * sms));
    measure<Ultra, N, Atoms><<<sms, 128, kSmemBytes>>>(device, repeats, random);
    check(cudaGetLastError());
    std::vector<Result> r(sms);
    check(cudaMemcpy(r.data(), device, sizeof(Result) * sms, cudaMemcpyDeviceToHost));
    for (auto& c : r) if (c.errors) throw std::runtime_error("MMA output validation failed");
    return r;
}

// Validate with the integer pattern, then ~seconds of random operands (power-capped steady clock).
template<bool Ultra, int N, int Atoms>
void report(Result* device, int sms, double seconds) {
    launch<Ultra, N, Atoms>(device, sms, 2, false);
    const int repeats = int(seconds * 1.9e9 / (Atoms * std::max(50.0, N / 2.0 * kBytes<Ultra> / 32)));  // ~clocks/iteration
    std::vector<double> mhz, ns;
    for (auto& r : launch<Ultra, N, Atoms>(device, sms, repeats, true)) {
        mhz.push_back(1000.0 * r.clocks / r.ns);
        ns.push_back(double(r.ns));
    }
    const int K = Atoms * kBytes<Ultra> * 2;
    const double flops = 2.0 * 128 * N * K * double(repeats) * sms;
    std::printf("%-6s 128x%3dx%3d %6.0f %8.2f %8.1f\n", Ultra ? "ultra" : "NVFP4", N, K, median(mhz), flops / median(ns) / 1e6,
                median(ns) / repeats);
    std::fflush(stdout);
}
template<bool Ultra, int N, int... Atoms>
void shape(Result* device, int sms, double seconds) { (report<Ultra, N, Atoms>(device, sms, seconds), ...); }
template<int... Ns>
void sweep(Result* device, int sms, double seconds) {
    (shape<false, Ns, 1, 2, 3>(device, sms, seconds), ...);  // K = 64, 128, 192
    (shape<true, Ns, 1, 2>(device, sms, seconds), ...);      // ultra: K = 96, 192
}
} // namespace
int main(int argc, char** argv) {
    try {
        const double seconds = argc > 1 ? std::atof(argv[1]) : 1.0;
        cudaDeviceProp prop; check(cudaGetDeviceProperties(&prop, 0));
        const int sms = prop.multiProcessorCount;
        std::printf("%s: NVFP4 MMA on %d SMs, random operands, ~%.1f s per shape\n", prop.name, sms, seconds);
        std::puts("Type   M x  N x  K    MHz  PFLOP/s  ns/MMA");
        Result* device; check(cudaMalloc(reinterpret_cast<void**>(&device), sizeof(Result) * sms));
        sweep<16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192>(device, sms, seconds);
        check(cudaFree(device));
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
