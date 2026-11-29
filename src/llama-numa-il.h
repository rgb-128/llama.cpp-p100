// Auto multi-socket NUMA interleaving for host-resident MoE expert models.
// Derived from MIT-licensed llama-pxa-numa-il.h (PXA Network / poisonxa16).
//
// When a large MoE model keeps expert weights in host RAM on a multi-socket Linux host and no
// explicit memory policy is already set (e.g. numactl --membind), default first-touch allocation
// places all weight pages on whichever socket loaded the file, halving effective host DRAM
// bandwidth during CPU/PCIe expert streaming. Setting MPOL_INTERLEAVE across all allowed NUMA
// nodes spreads host expert pages evenly across every socket's memory controllers.
// Single-socket / single-NUMA machines return immediately (no-op).
//
// Override: LLAMA_NUMA_INTERLEAVE=0 disables; LLAMA_NUMA_INTERLEAVE=1 forces for any host buffer.
#pragma once

#include "llama-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#include <sys/syscall.h>
#endif

static inline int llama_numa_interleave_mode() {
    const char * e = getenv("LLAMA_NUMA_INTERLEAVE");
    if (e && *e) {
        return atoi(e) != 0 ? 1 : 0;
    }
    return -1; // auto
}

static inline void llama_numa_interleave_apply(bool has_host_experts, bool has_any_host) {
#if defined(__linux__)
    const int mode = llama_numa_interleave_mode();
    if (mode == 0) {
        return;
    }
    if (mode < 0 && !has_host_experts) {
        return;
    }
    if (mode > 0 && !has_any_host) {
        return;
    }

    int cur = -1;
    if (syscall(SYS_get_mempolicy, &cur, nullptr, 0UL, nullptr, 0UL) != 0) {
        return;
    }
    if (cur != 0 /* MPOL_DEFAULT */) {
        return;
    }

    std::string list;
    if (FILE * f = fopen("/proc/self/status", "r")) {
        char line[4096];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "Mems_allowed_list:", 18) == 0) {
                list = line + 18;
                break;
            }
        }
        fclose(f);
    }

    unsigned long mask[16] = {};
    int n_nodes = 0;
    std::string names;
    const char * q = list.c_str();
    while (*q) {
        while (*q == ' ' || *q == '\t' || *q == ',') {
            ++q;
        }
        if (*q < '0' || *q > '9') {
            break;
        }
        char * end = nullptr;
        const long a = strtol(q, &end, 10);
        long b = a;
        q = end;
        if (*q == '-') {
            b = strtol(q + 1, &end, 10);
            q = end;
        }
        for (long n = a; n <= b && n < 1024; ++n) {
            char path[96];
            snprintf(path, sizeof(path), "/sys/devices/system/node/node%ld/meminfo", n);
            long long kb = 0;
            if (FILE * f = fopen(path, "r")) {
                char line[256];
                while (fgets(line, sizeof(line), f)) {
                    const char * p = strstr(line, "MemTotal:");
                    if (p) {
                        kb = atoll(p + 9);
                        break;
                    }
                }
                fclose(f);
            }
            if (kb <= 0) {
                continue;
            }
            mask[n / 64] |= 1UL << (n % 64);
            names += (n_nodes ? "," : "") + std::to_string(n);
            ++n_nodes;
        }
    }
    if (n_nodes < 2) {
        return;
    }
    const long rc = syscall(SYS_set_mempolicy, 3 /* MPOL_INTERLEAVE */, mask, (unsigned long) (8 * sizeof(mask)));
    LLAMA_LOG_INFO("llama_numa_interleave: host expert pages interleaved across NUMA nodes %s (LLAMA_NUMA_INTERLEAVE=0 to disable)%s\n",
        names.c_str(), rc == 0 ? "" : " [set_mempolicy failed]");
#else
    (void) has_host_experts;
    (void) has_any_host;
#endif
}
