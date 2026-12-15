// Times our SpGEMM variants on inputs written by benchmarks/spgemm.py, see
// ../spgemm.h.
//
//   ours_spgemm <dir> --variant <name> [--precision f32|f64]
//
// The variants are esc, esc_wide_keys, esc_one_sort, esc_sort_reduce,
// block_esc, block_esc_wide_keys, block_esc_merge, block_esc_merge_runs,
// hash_esc, hash_esc_wide_keys, hash_esc_sort_reduce, adaptive_esc,
// adaptive_esc_merged, cusparse, and block_esc_segmented with an optional
// sort (_fused, _lookup or _merge) and then an optional _dispatch. Each
// computes in single precision, or in double precision with --precision f64.

#include <cstring>
#include <functional>

#include "../spgemm.h"
#include "kernels/pool.h"
#include "kernels/spgemm/spgemm.h"

template <typename Val>
using Variant = std::function<CSRMatrixOut<Val>(const CSRMatrix<Val>&,
                                                const CSRMatrix<Val>&)>;

// The variant with this name, for the values Val. Empty for an unknown name.
template <typename Val>
static Variant<Val> find_variant(const std::string& name) {
    if (name == "esc") {
        return spgemm_esc<Val, true>;
    } else if (name == "esc_wide_keys") {
        return spgemm_esc<Val, false>;
    } else if (name == "esc_one_sort") {
        return spgemm_esc_one_sort<Val>;
    } else if (name == "esc_sort_reduce") {
        return spgemm_esc_sort_reduce<Val>;
    } else if (name == "block_esc") {
        return spgemm_block_esc<Val, true, true>;
    } else if (name == "block_esc_wide_keys") {
        return spgemm_block_esc<Val, false, true>;
    } else if (name == "block_esc_merge") {
        return spgemm_block_esc<Val, true, false>;
    } else if (name == "block_esc_merge_runs") {
        return spgemm_block_esc_merge_runs<Val>;
    } else if (name == "block_esc_segmented") {
        return spgemm_block_esc_segmented<Val, SegmentSort::Radix, false>;
    } else if (name == "block_esc_segmented_dispatch") {
        return spgemm_block_esc_segmented<Val, SegmentSort::Radix, true>;
    } else if (name == "block_esc_segmented_fused") {
        return spgemm_block_esc_segmented<Val, SegmentSort::RadixFused, false>;
    } else if (name == "block_esc_segmented_fused_dispatch") {
        return spgemm_block_esc_segmented<Val, SegmentSort::RadixFused, true>;
    } else if (name == "block_esc_segmented_lookup") {
        return spgemm_block_esc_segmented<Val, SegmentSort::RadixLookup, false>;
    } else if (name == "block_esc_segmented_lookup_dispatch") {
        return spgemm_block_esc_segmented<Val, SegmentSort::RadixLookup, true>;
    } else if (name == "block_esc_segmented_merge") {
        return spgemm_block_esc_segmented<Val, SegmentSort::Merge, false>;
    } else if (name == "block_esc_segmented_merge_dispatch") {
        return spgemm_block_esc_segmented<Val, SegmentSort::Merge, true>;
    } else if (name == "hash_esc") {
        return spgemm_hash_esc<Val, true>;
    } else if (name == "hash_esc_wide_keys") {
        return spgemm_hash_esc<Val, false>;
    } else if (name == "hash_esc_sort_reduce") {
        return spgemm_hash_esc_sort_reduce<Val>;
    } else if (name == "adaptive_esc") {
        return spgemm_adaptive_esc<Val, false, true>;
    } else if (name == "adaptive_esc_merged") {
        return spgemm_adaptive_esc<Val, true, true>;
    } else if (name == "cusparse") {
        return spgemm_cusparse<Val>;
    }
    return {};
}

template <typename Val>
static CSRMatrix<Val> to_device(const harness::CSR<Val>& host) {
    return {harness::to_device(host.pos, host.m + 1),
            harness::to_device(host.crd, host.nnz),
            harness::to_device(host.val, host.nnz),
            host.m,
            host.n,
            host.nnz};
}

template <typename Val>
static void free_matrix(const CSRMatrixOut<Val>& C) {
    gpu_free(C.pos);
    gpu_free(C.crd);
    gpu_free(C.val);
}

// Times the variant `name` with the values Val
template <typename Val>
static int run(const std::string& dir, const std::string& name) {
    const Variant<Val> variant = find_variant<Val>(name);
    if (!variant) {
        fprintf(stderr, "Unknown variant %s\n", name.c_str());
        return 1;
    }
    const CSRMatrix<Val> A =
        to_device(harness::read_csr<Val>(dir + "/A.bin"));
    const CSRMatrix<Val> B =
        to_device(harness::read_csr<Val>(dir + "/B.bin"));

    // Out of GPU memory and too many products are exceptions
    auto compute = [&](CSRMatrixOut<Val>& C) {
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
            CSRMatrixOut<Val> C;
            const int status = compute(C);
            free_matrix(C);
            return status;
        },
        [&]() {
            CSRMatrixOut<Val> C;
            harness::CSRResult<Val> result;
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

int main(int argc, char** argv) {
    if (argc < 4 || strcmp(argv[2], "--variant") != 0) {
        fprintf(stderr,
                "Usage: %s <dir> --variant <name> [--precision f32|f64]\n",
                argv[0]);
        return 1;
    }
    if (harness::wants_f64(argc - 4, argv + 4)) {
        return run<double>(argv[1], argv[3]);
    }
    return run<float>(argv[1], argv[3]);
}
