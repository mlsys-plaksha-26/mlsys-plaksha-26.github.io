//Code by GPT-6 Astra. Reviewed by Pankaj Pansari (course instructor)

// Build: nvcc -O3 -arch=sm_86 -std=c++14 memory_latency.cu -o memory_latency
// Run:   ./memory_latency [all|l1|dram]
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        const cudaError_t error = (expr);                                     \
        if (error != cudaSuccess) {                                          \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__,       \
                         #expr, cudaGetErrorString(error));                   \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr size_t kKiB = 1024;
constexpr size_t kMiB = 1024 * kKiB;
constexpr size_t kSpacing = 128;
constexpr int kRepetitions = 5;
constexpr uint32_t kSeed = 12345;
constexpr uint64_t kTargetLoads = 1000000;
constexpr float kMinimumMs = 10.0f;

// Padding sets the stride; cudaMalloc aligns the device allocation. Avoid an
// over-aligned host type, which std::vector need not support in C++14.
struct Node {
    uint32_t next;
    unsigned char padding[kSpacing - sizeof(uint32_t)];
};
static_assert(sizeof(Node) == kSpacing, "Incorrect node spacing");

// Explicit cache policies permit caching; neither guarantees cache hits.
template <bool CacheL1>
__device__ __forceinline__ uint32_t load_index(const uint32_t* p);

template <>
__device__ __forceinline__ uint32_t load_index<true>(const uint32_t* p) {
    uint32_t value;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(p));
    return value;
}

template <>
__device__ __forceinline__ uint32_t load_index<false>(const uint32_t* p) {
    uint32_t value;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(p));
    return value;
}

// One block, one active lane, no shared memory. Every launch establishes its
// own residency through repeated complete cycles, including the initial fill.
template <bool CacheL1>
__global__ void chase(const Node* nodes, uint32_t start, uint64_t loads,
                     uint32_t* result) {
    uint32_t index = start;
#pragma unroll 1
    for (uint64_t i = 0; i < loads; ++i) {
        index = load_index<CacheL1>(&nodes[index].next);
    }
    *result = index;
}

// Launch with one thread: it initializes and chases the same shuffled chain.
// Only next fields need copying; padding retains the global test's spacing.
// No cache warm-up or barrier is needed with this single active thread.
__global__ void chase_shared(const Node* nodes, uint32_t count, uint32_t start,
                             uint64_t loads, uint32_t* result) {
    extern __shared__ uint32_t shared_indices[];
    constexpr size_t stride = kSpacing / sizeof(uint32_t);
    for (uint32_t i = 0; i < count; ++i) {
        shared_indices[i * stride] = nodes[i].next;
    }
    uint32_t index = start;
#pragma unroll 1
    for (uint64_t i = 0; i < loads; ++i) {
        const uint32_t address = static_cast<uint32_t>(
            __cvta_generic_to_shared(&shared_indices[index * stride]));
        asm volatile("ld.shared.u32 %0, [%1];"
                     : "=r"(index) : "r"(address) : "memory");
    }
    *result = index;
}

// Rejection sampling avoids modulo bias and makes the shuffle reproducible
// without depending on a library's std::shuffle implementation.
uint32_t bounded_random(std::mt19937& rng, uint32_t bound) {
    const uint32_t threshold = (uint32_t(0) - bound) % bound;
    uint32_t value;
    do {
        value = static_cast<uint32_t>(rng());
    } while (value < threshold);
    return value % bound;
}

std::vector<Node> make_cycle(uint32_t count) {
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), uint32_t(0));
    std::mt19937 rng(kSeed);
    for (uint32_t i = count - 1; i > 0; --i) {
        std::swap(order[i], order[bounded_random(rng, i + 1)]);
    }
    std::vector<Node> nodes(count);
    for (uint32_t i = 0; i < count; ++i) {
        nodes[order[i]].next = order[(i + 1) % count];
    }

    // Check the actual stored links, starting at the kernel's start index.
    std::vector<unsigned char> seen(count, 0);
    uint32_t index = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (index >= count || seen[index]) {
            throw std::runtime_error("Chain is out of bounds or repeats early");
        }
        seen[index] = 1;
        index = nodes[index].next;
    }
    if (index != 0 || std::find(seen.begin(), seen.end(), 0) != seen.end()) {
        throw std::runtime_error("Chain does not form a single full cycle");
    }
    return nodes;
}

template <bool CacheL1, bool Shared = false>
void measure(const char* label, size_t bytes, cudaStream_t stream) {
    const uint32_t count = static_cast<uint32_t>(bytes / sizeof(Node));
    uint64_t cycles = (kTargetLoads + count - 1) / count;
    auto host_nodes = make_cycle(count);
    Node* device_nodes = nullptr;
    uint32_t* device_result = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_nodes), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_result), sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyAsync(device_nodes, host_nodes.data(), bytes,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));

    uint32_t final_index = 0;
    auto timed_launch = [&](uint64_t loads) {
        // Events include all traversals and cache fills, or shared setup.
        // Count chasing loads only; shared initialization is amortized.
        CUDA_CHECK(cudaEventRecord(begin, stream));
        if (Shared) {
            chase_shared<<<1, 1, bytes, stream>>>(device_nodes, count, 0, loads,
                                                 device_result);
        } else {
            chase<CacheL1><<<1, 1, 0, stream>>>(device_nodes, 0, loads, device_result);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float elapsed_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, begin, end));
        CUDA_CHECK(cudaMemcpy(&final_index, device_result, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        if (final_index != 0) {
            std::fprintf(stderr, "Cycle validation failed: nodes=%u, loads=%llu, "
                         "final index=%u (expected 0)\n", count,
                         static_cast<unsigned long long>(loads), final_index);
            throw std::runtime_error("Timed final index mismatch");
        }
        if (!(elapsed_ms > 0)) throw std::runtime_error("Invalid event duration");
        return elapsed_ms;
    };

    // Calibration also warms the GPU generally, but later launches do not
    // depend on it for SM-local L1 residency. Preserve complete cycles.
    while (true) {
        const float elapsed_ms = timed_launch(cycles * count);
        if (elapsed_ms >= kMinimumMs) break;
        if (cycles > std::numeric_limits<uint64_t>::max() / count / 2) {
            throw std::runtime_error("Calibration load count overflow");
        }
        cycles *= 2;
    }
    if (cycles > std::numeric_limits<uint64_t>::max() / count / 2) {
        throw std::runtime_error("Doubled traversal load count overflow");
    }
    const uint64_t loads = cycles * count;
    std::array<std::array<double, kRepetitions>, 2> samples{};
    bool short_sample = false;
    // Interleave baseline and doubled counts to reduce ordering effects from
    // GPU clock drift. Both lengths get five independent event measurements.
    for (int run = 0; run < kRepetitions; ++run) {
        for (int order = 0; order < 2; ++order) {
            const int length = (order + run) % 2;
            const uint64_t nloads = loads * (length + 1);
            const float elapsed_ms = timed_launch(nloads);
            samples[length][run] = double(elapsed_ms) * 1e6 / double(nloads);
            short_sample |= elapsed_ms < kMinimumMs;
        }
    }
    for (auto& values : samples) std::sort(values.begin(), values.end());
    const double baseline = samples[0][kRepetitions / 2];
    for (int length = 0; length < 2; ++length) {
        const auto& values = samples[length];
        const double median = values[kRepetitions / 2];
        std::printf("%-10s %9zu %2dx %12llu %9.2f %9.2f %9.2f %+8.2f%%\n",
                    label, bytes / kKiB, length + 1,
                    static_cast<unsigned long long>(loads * (length + 1)),
                    median, values.front(), values.back(),
                    100.0 * (median / baseline - 1.0));
    }
    if (short_sample) {
        std::fprintf(stderr, "%s (%zu KiB): sample below %.0f ms target\n",
                     label, bytes / kKiB, kMinimumMs);
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaFree(device_result));
    CUDA_CHECK(cudaFree(device_nodes));
}

#ifndef MEMORY_LATENCY_DEFAULT_MODE
#define MEMORY_LATENCY_DEFAULT_MODE "all"
#endif

int main(int argc, char** argv) {
    const char* mode = argc == 2 ? argv[1] : MEMORY_LATENCY_DEFAULT_MODE;
    if (argc > 2 || (std::strcmp(mode, "all") != 0 &&
                     std::strcmp(mode, "l1") != 0 &&
                     std::strcmp(mode, "dram") != 0)) {
        const bool help = argc == 2 && (std::strcmp(mode, "--help") == 0 ||
                                       std::strcmp(mode, "-h") == 0);
        std::fprintf(help ? stdout : stderr, "Usage: %s [all|l1|dram]\n", argv[0]);
        return help ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    const bool run_l1 = std::strcmp(mode, "dram") != 0;
    const bool run_dram = std::strcmp(mode, "l1") != 0;
    try {
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU: %s (sm_%d%d) | L2: %.2f MiB | mode: %s\n",
                    prop.name, prop.major, prop.minor,
                    double(prop.l2CacheSize) / kMiB, mode);
        constexpr std::array<size_t, 2> dram_footprints = {{128 * kMiB, 256 * kMiB}};
        if (run_dram) {
            for (size_t bytes : dram_footprints) {
                if (prop.l2CacheSize <= 0 || bytes < 16ull * prop.l2CacheSize) {
                    throw std::runtime_error("Each DRAM footprint must be at least 16x reported L2 capacity");
                }
            }
        }
        std::printf("Stride: %zu B | seed: %u | runs: %d | target: %.0f ms\n",
                    kSpacing, kSeed, kRepetitions, kMinimumMs);
        std::printf("Latency: ns/access; delta vs 1x. Includes overhead; cache hits unverified.\n"
                    "Case        Span(KiB) Len        Loads    Median       Min       Max     Delta\n");
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (run_l1) {
            for (size_t bytes : {8 * kKiB, 16 * kKiB}) {
                if (bytes > prop.sharedMemPerBlock) {
                    throw std::runtime_error("Shared chain exceeds per-block shared-memory capacity");
                }
                measure<true>("L1 (.ca)", bytes, stream);
                measure<false>("L1 bypass", bytes, stream);
                measure<false, true>("Shared", bytes, stream);
            }
        }
        if (run_dram) {
            for (size_t bytes : dram_footprints) {
                measure<false>("DRAM (.cg)", bytes, stream);
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
