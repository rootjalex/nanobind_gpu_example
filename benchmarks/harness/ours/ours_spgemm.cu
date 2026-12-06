// Times our SpGEMM variants on inputs written by benchmarks/spgemm.py, see
// ../spgemm.h.
//
//   ours_spgemm <dir> --variant <name>
//
// The variants are esc, esc_wide_keys, block_esc, block_esc_wide_keys,
// block_esc_merge, hash_esc, hash_esc_wide_keys, adaptive_esc,
// adaptive_esc_merged, cusparse, and block_esc_segmented with an optional
// sort (_fused, _lookup or _merge) and then an optional _dispatch.

#include <cstring>
#include <functional>

#include "../spgemm.h"
#include "kernels/pool.h"
#include "kernels/spgemm/spgemm.h"

static CSRMatrix to_device(const harness::CSR& host) {
    return {harness::to_device(host.pos, host.m + 1),
            harness::to_device(host.crd, host.nnz),
            harness::to_device(host.val, host.nnz),
            host.m,
            host.n,
            host.nnz};
}

static void free_matrix(const CSRMatrixOut& C) {
    gpu_free(C.pos);
    gpu_free(C.crd);
    gpu_free(C.val);
}

int main(int argc, char** argv) {
    if (argc != 4 || strcmp(argv[2], "--variant") != 0) {
        fprintf(stderr, "Usage: %s <dir> --variant <name>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const std::string name = argv[3];
    std::function<CSRMatrixOut(const CSRMatrix&, const CSRMatrix&)> variant;
    if (name == "esc") {
        variant = spgemm_esc<true>;
    } else if (name == "esc_wide_keys") {
        variant = spgemm_esc<false>;
    } else if (name == "block_esc") {
        variant = spgemm_block_esc<true, true>;
    } else if (name == "block_esc_wide_keys") {
        variant = spgemm_block_esc<false, true>;
    } else if (name == "block_esc_merge") {
        variant = spgemm_block_esc<true, false>;
    } else if (name == "block_esc_segmented") {
        variant = spgemm_block_esc_segmented<SegmentSort::Radix, false>;
    } else if (name == "block_esc_segmented_dispatch") {
        variant = spgemm_block_esc_segmented<SegmentSort::Radix, true>;
    } else if (name == "block_esc_segmented_fused") {
        variant = spgemm_block_esc_segmented<SegmentSort::RadixFused, false>;
    } else if (name == "block_esc_segmented_fused_dispatch") {
        variant = spgemm_block_esc_segmented<SegmentSort::RadixFused, true>;
    } else if (name == "block_esc_segmented_lookup") {
        variant = spgemm_block_esc_segmented<SegmentSort::RadixLookup, false>;
    } else if (name == "block_esc_segmented_lookup_dispatch") {
        variant = spgemm_block_esc_segmented<SegmentSort::RadixLookup, true>;
    } else if (name == "block_esc_segmented_merge") {
        variant = spgemm_block_esc_segmented<SegmentSort::Merge, false>;
    } else if (name == "block_esc_segmented_merge_dispatch") {
        variant = spgemm_block_esc_segmented<SegmentSort::Merge, true>;
    } else if (name == "hash_esc") {
        variant = spgemm_hash_esc<true>;
    } else if (name == "hash_esc_wide_keys") {
        variant = spgemm_hash_esc<false>;
    } else if (name == "adaptive_esc") {
        variant = spgemm_adaptive_esc<false, true>;
    } else if (name == "adaptive_esc_merged") {
        variant = spgemm_adaptive_esc<true, true>;
    } else if (name == "cusparse") {
        variant = spgemm_cusparse;
    } else {
        fprintf(stderr, "Unknown variant %s\n", name.c_str());
        return 1;
    }

    const CSRMatrix A = to_device(harness::read_csr(dir + "/A.bin"));
    const CSRMatrix B = to_device(harness::read_csr(dir + "/B.bin"));

    // Out of GPU memory and too many products are exceptions
    auto compute = [&](CSRMatrixOut& C) {
        try {
            C = variant(A, B);
            return 0;
        } catch (const std::exception&) {
            gpu_free_unused();
            return 1;
        }
    };

    harness::benchmark_spgemm(
        dir,
        [&]() {
            CSRMatrixOut C;
            const int status = compute(C);
            free_matrix(C);
            return status;
        },
        [&]() {
            CSRMatrixOut C;
            harness::CSRResult result;
            result.status = compute(C);
            if (result.status == 0) {
                result.pos = harness::to_host(C.pos, A.m + 1);
                result.crd = harness::to_host(C.crd, C.nnz);
                result.val = harness::to_host(C.val, C.nnz);
            }
            free_matrix(C);
            return result;
        });
    return 0;
}
