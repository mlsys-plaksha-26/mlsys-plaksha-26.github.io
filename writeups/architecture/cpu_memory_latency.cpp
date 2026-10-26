//Code by GPT-6 Astra. Reviewed by Pankaj Pansari (course instructor)

// Linux, C++17. Build: g++ -O3 -std=c++17 cpu_memory_latency.cpp -o build/cpu_memory_latency
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

constexpr size_t KiB = 1024, MiB = 1024 * KiB;
constexpr int repetitions = 5;
constexpr double minimum_ns = 10e6;
struct Node { Node* next; };
struct Cache { int level; size_t bytes, line; };

std::string read(const std::filesystem::path& path) {
    std::ifstream f(path);
    std::string value;
    if (!(f >> value)) throw std::runtime_error("Cannot read " + path.string());
    return value;
}

size_t capacity(const std::string& s) {
    size_t used = 0;
    size_t n = std::stoull(s, &used);
    if (s.substr(used) == "K") return n * KiB;
    if (s.substr(used) == "M") return n * MiB;
    if (used == s.size()) return n;
    throw std::runtime_error("Unknown cache size: " + s);
}

// Volatile accesses keep every dependent load observable to the compiler.
// Eight dependent loads per iteration amortize loop overhead, without creating
// independent chains or memory-level parallelism.
__attribute__((noinline)) Node* chase(Node* p, uint64_t loads) {
    while (loads >= 8) {
        for (int j = 0; j < 8; ++j) p = static_cast<volatile Node*>(p)->next;
        loads -= 8;
    }
    while (loads--) p = static_cast<volatile Node*>(p)->next;
    return p;
}

struct Mapping {
    void* data;
    size_t bytes;
    explicit Mapping(size_t n) : data(mmap(nullptr, n, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)), bytes(n) {
        if (data == MAP_FAILED) throw std::runtime_error("mmap failed");
        // Make page policy reproducible; translation overhead remains included.
        if (madvise(data, bytes, MADV_NOHUGEPAGE) != 0) {
            munmap(data, bytes);
            throw std::runtime_error("MADV_NOHUGEPAGE failed");
        }
    }
    ~Mapping() { munmap(data, bytes); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};

void measure(const std::string& label, size_t bytes, size_t stride, std::ofstream& csv) {
    const size_t count = bytes / stride;
    bytes = count * stride;
    if (count < 2) throw std::runtime_error("Working set too small");
    Mapping memory(bytes);
    auto node = [&](size_t i) {
        return reinterpret_cast<Node*>(static_cast<char*>(memory.data) + i * stride);
    };
    {
        std::vector<size_t> order(count);
        std::iota(order.begin(), order.end(), size_t(0));
        std::mt19937 rng(12345);
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i = 0; i < count; ++i)
            new (node(order[i])) Node{node(order[(i + 1) % count])};
        // Validate actual links against the permutation before timing.
        Node* p = node(order[0]);
        for (size_t i = 0; i < count; ++i) {
            if (p != node(order[i])) throw std::runtime_error("Invalid chain");
            p = p->next;
        }
        if (p != node(order[0])) throw std::runtime_error("Cycle does not close");
    }
    Node* start = node(0);
    auto timed = [&](uint64_t loads) {
        const auto begin = std::chrono::steady_clock::now();
        Node* end = chase(start, loads);
        const auto finish = std::chrono::steady_clock::now();
        if (end != start) throw std::runtime_error("Timed traversal failed");
        return std::chrono::duration<double, std::nano>(finish - begin).count();
    };
    // Touch all nodes on the pinned CPU before sampling (first-touch placement).
    if (chase(start, count) != start) throw std::runtime_error("Warmup failed");
    uint64_t loads = ((1000000ull + count - 1) / count) * count;
    while (timed(loads) < minimum_ns) {
        if (loads > std::numeric_limits<uint64_t>::max() / 4)
            throw std::runtime_error("Calibration overflow");
        loads *= 2;
    }
    std::array<std::array<double, repetitions>, 2> samples{};
    for (int run = 0; run < repetitions; ++run) {
        for (int order = 0; order < 2; ++order) {
            const int length = (run + order) % 2;
            const uint64_t n = loads * (length + 1);
            const double elapsed = timed(n);
            samples[length][run] = elapsed / n;
            if (elapsed < minimum_ns)
                std::fprintf(stderr, "%s: sample below 10 ms target\n", label.c_str());
        }
    }
    for (auto& s : samples) std::sort(s.begin(), s.end());
    for (int length = 0; length < 2; ++length) {
        const auto& s = samples[length];
        const double median = s[repetitions / 2];
        const double delta = 100 * (median / samples[0][repetitions / 2] - 1);
        std::printf("%-14s %10zu %2dx %12llu %9.2f %9.2f %9.2f %+8.2f%%\n",
                    label.c_str(), bytes / KiB, length + 1,
                    static_cast<unsigned long long>(loads * (length + 1)),
                    median, s.front(), s.back(), delta);
        if (csv.is_open()) csv << label << ',' << bytes << ',' << length + 1 << ','
            << loads * (length + 1) << ',' << median << ',' << s.front() << ','
            << s.back() << ',' << delta << '\n';
    }
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    try {
        std::string mode = "all", csv_path;
        int cpu = -1;
        size_t max_mib = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::puts("Usage: cpu_memory_latency [all|sweep|l1|l2|l3|dram]"
                          " [--cpu N] [--max-mib N] [--csv PATH]\n"
                          "--max-mib caps the sweep only; default is 8x last-level cache.");
                return 0;
            } else if ((arg == "--cpu" || arg == "--max-mib" || arg == "--csv") && i + 1 < argc) {
                const std::string value = argv[++i];
                if (arg == "--csv") csv_path = value;
                else {
                    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                        throw std::runtime_error("Expected nonnegative integer for " + arg);
                    const auto n = std::stoull(value);
                    if (arg == "--cpu") {
                        if (n >= CPU_SETSIZE) throw std::runtime_error("CPU index too large");
                        cpu = static_cast<int>(n);
                    } else {
                        if (!n || n > std::numeric_limits<size_t>::max() / MiB)
                            throw std::runtime_error("Invalid maximum size");
                        max_mib = n;
                    }
                }
            } else if (arg == "all" || arg == "sweep" || arg == "l1" || arg == "l2" || arg == "l3" || arg == "dram") mode = arg;
            else throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
        if (max_mib && mode != "sweep") throw std::runtime_error("--max-mib requires sweep mode");
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed)) throw std::runtime_error("Cannot read CPU affinity");
        if (cpu < 0) for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &allowed)) { cpu = i; break; }
        if (cpu < 0 || !CPU_ISSET(cpu, &allowed)) throw std::runtime_error("CPU is outside allowed affinity");
        cpu_set_t selected;
        CPU_ZERO(&selected);
        CPU_SET(cpu, &selected);
        if (sched_setaffinity(0, sizeof(selected), &selected)) throw std::runtime_error("Cannot pin CPU");
        std::vector<Cache> caches;
        size_t stride = sizeof(Node);
        const auto root = std::filesystem::path("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache");
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (entry.path().filename().string().rfind("index", 0) != 0) continue;
            const auto p = entry.path();
            const auto type = read(p / "type");
            if (type != "Data" && type != "Unified") continue;
            Cache c{std::stoi(read(p / "level")), capacity(read(p / "size")), std::stoull(read(p / "coherency_line_size"))};
            if (!c.bytes || !c.line) throw std::runtime_error("Invalid cache geometry");
            caches.push_back(c);
            stride = std::max(stride, c.line);
        }
        if (caches.empty()) throw std::runtime_error("No data caches reported by sysfs");
        std::sort(caches.begin(), caches.end(), [](Cache a, Cache b) { return a.level < b.level; });
        std::printf("CPU: %d (pinned) | mode: %s | stride: %zu B | base pages: %ld B\n", cpu, mode.c_str(), stride, sysconf(_SC_PAGESIZE));
        for (const auto& c : caches) std::printf("Reported L%d data/unified cache: %zu KiB\n", c.level, c.bytes / KiB);
        std::puts("Seed: 12345 | runs: 5 | target: 10 ms | latency: ns/dependent access\n"
                  "Cache levels are candidates, not verified hits. Includes translation and loop overhead.\n"
                  "Case            Span(KiB) Len        Loads    Median       Min       Max     Delta");
        std::ofstream csv;
        if (!csv_path.empty()) {
            csv.open(csv_path);
            if (!csv) throw std::runtime_error("Cannot open CSV: " + csv_path);
            csv << "case,span_bytes,length,loads,median_ns,min_ns,max_ns,delta_percent\n";
        }
        const size_t llc = caches.back().bytes;
        if (llc > std::numeric_limits<size_t>::max() / 8) throw std::runtime_error("Cache size overflow");
        if (mode == "sweep") {
            const size_t limit = max_mib ? max_mib * MiB : 8 * llc;
            for (size_t bytes = 4 * KiB; bytes <= limit;) {
                measure("Sweep", bytes, stride, csv);
                if (bytes == limit) break;
                bytes = bytes > limit / 2 ? limit : bytes * 2;
            }
        } else {
            bool ran = false;
            for (size_t i = 0; i < caches.size(); ++i) {
                const auto& c = caches[i];
                if (mode != "all" && mode != "l" + std::to_string(c.level)) continue;
                for (size_t bytes : {c.bytes / 4, c.bytes / 2}) {
                    if (i && bytes <= caches[i - 1].bytes) continue;
                    measure("L" + std::to_string(c.level) + " candidate", bytes, stride, csv);
                    ran = true;
                }
            }
            if (mode == "all" || mode == "dram") {
                for (size_t bytes : {4 * llc, 8 * llc}) measure("DRAM candidate", bytes, stride, csv);
                ran = true;
            }
            if (!ran) throw std::runtime_error("Requested level absent or no distinct candidate working set; use sweep");
        }
        if (csv.is_open()) { csv.flush(); if (!csv) throw std::runtime_error("CSV write failed"); }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
