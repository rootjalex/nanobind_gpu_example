#include "kernels/spgemm/spgemm.h"

#include <nanobind/stl/tuple.h>

#include <stdexcept>
#include <string>
#include <tuple>

#include "backend.h"

using namespace nb::literals;

namespace {

template <typename Val>
using CSRResult =
    std::tuple<GPUVector<int32_t>, GPUVector<int32_t>, GPUVector<Val>>;

// name is "A" or "B", n is the number of columns
template <typename Val>
CSRMatrix<Val> make_csr(const std::string& name, const GPUVector<int32_t>& pos,
                        const GPUVector<int32_t>& crd,
                        const GPUVector<Val>& val, int32_t n) {
    if (pos.shape(0) == 0) {
        throw std::invalid_argument(name + "_pos must have m + 1 entries");
    }
    if (crd.shape(0) != val.shape(0)) {
        throw std::invalid_argument(name + "_crd and " + name +
                                    "_val have different lengths");
    }
    const int32_t m = static_cast<int32_t>(pos.shape(0)) - 1;
    const int32_t nnz = static_cast<int32_t>(crd.shape(0));
    return {pos.data(), crd.data(), val.data(), m, n, nnz};
}

// A variant with the values Val
template <typename Val>
using Variant = CSRMatrixOut<Val> (*)(const CSRMatrix<Val>&,
                                      const CSRMatrix<Val>&);

// Binds a variant with the signature (A, B) -> C
template <typename Val>
void bind_variant(nb::module_& m, const char* name, Variant<Val> variant) {
    m.def(
        name,
        [variant](
            const GPUVector<int32_t>& A_pos, const GPUVector<int32_t>& A_crd,
            const GPUVector<Val>& A_val, const GPUVector<int32_t>& B_pos,
            const GPUVector<int32_t>& B_crd, const GPUVector<Val>& B_val,
            int32_t n) {
            if (n < 0) {
                throw std::invalid_argument("n is negative");
            }
            const CSRMatrix<Val> B = make_csr("B", B_pos, B_crd, B_val, n);
            // A has one column per row of B
            const CSRMatrix<Val> A = make_csr("A", A_pos, A_crd, A_val, B.m);
            const CSRMatrixOut<Val> C = variant(A, B);
            return CSRResult<Val>{make_gpu_vector(C.pos, A.m + 1),
                             make_gpu_vector(C.crd, C.nnz),
                             make_gpu_vector(C.val, C.nnz)};
        },
        "A_pos"_a.noconvert(), "A_crd"_a.noconvert(), "A_val"_a.noconvert(),
        "B_pos"_a.noconvert(), "B_crd"_a.noconvert(), "B_val"_a.noconvert(),
        "n"_a,
        "Returns (C_pos, C_crd, C_val) for C = A B, with A and B (n columns) "
        "in CSR");
}

// Binds a variant for float32 and for float64 values, as overloads
void bind(nb::module_& m, const char* name, Variant<float> f32,
          Variant<double> f64) {
    bind_variant(m, name, f32);
    bind_variant(m, name, f64);
}

}  // namespace

void bind_spgemm(nb::module_& m) {
    bind(m, "spgemm_esc", spgemm_esc<float, true>, spgemm_esc<double, true>);
    bind(m, "spgemm_esc_wide_keys", spgemm_esc<float, false>,
         spgemm_esc<double, false>);
    bind(m, "spgemm_esc_one_sort", spgemm_esc_one_sort<float>,
         spgemm_esc_one_sort<double>);
    bind(m, "spgemm_esc_sort_reduce", spgemm_esc_sort_reduce<float>,
         spgemm_esc_sort_reduce<double>);
    bind(m, "spgemm_block_esc", spgemm_block_esc<float, true, true>,
         spgemm_block_esc<double, true, true>);
    bind(m, "spgemm_block_esc_wide_keys", spgemm_block_esc<float, false, true>,
         spgemm_block_esc<double, false, true>);
    bind(m, "spgemm_block_esc_merge", spgemm_block_esc<float, true, false>,
         spgemm_block_esc<double, true, false>);
    bind(m, "spgemm_block_esc_merge_runs", spgemm_block_esc_merge_runs<float>,
         spgemm_block_esc_merge_runs<double>);
    bind(m, "spgemm_block_esc_segmented",
         spgemm_block_esc_segmented<float, SegmentSort::Radix, false>,
         spgemm_block_esc_segmented<double, SegmentSort::Radix, false>);
    bind(m, "spgemm_block_esc_segmented_dispatch",
         spgemm_block_esc_segmented<float, SegmentSort::Radix, true>,
         spgemm_block_esc_segmented<double, SegmentSort::Radix, true>);
    bind(m, "spgemm_block_esc_segmented_fused",
         spgemm_block_esc_segmented<float, SegmentSort::RadixFused, false>,
         spgemm_block_esc_segmented<double, SegmentSort::RadixFused, false>);
    bind(m, "spgemm_block_esc_segmented_fused_dispatch",
         spgemm_block_esc_segmented<float, SegmentSort::RadixFused, true>,
         spgemm_block_esc_segmented<double, SegmentSort::RadixFused, true>);
    bind(m, "spgemm_block_esc_segmented_lookup",
         spgemm_block_esc_segmented<float, SegmentSort::RadixLookup, false>,
         spgemm_block_esc_segmented<double, SegmentSort::RadixLookup, false>);
    bind(m, "spgemm_block_esc_segmented_lookup_dispatch",
         spgemm_block_esc_segmented<float, SegmentSort::RadixLookup, true>,
         spgemm_block_esc_segmented<double, SegmentSort::RadixLookup, true>);
    bind(m, "spgemm_block_esc_segmented_merge",
         spgemm_block_esc_segmented<float, SegmentSort::Merge, false>,
         spgemm_block_esc_segmented<double, SegmentSort::Merge, false>);
    bind(m, "spgemm_block_esc_segmented_merge_dispatch",
         spgemm_block_esc_segmented<float, SegmentSort::Merge, true>,
         spgemm_block_esc_segmented<double, SegmentSort::Merge, true>);
    bind(m, "spgemm_block_esc_merge_wide_keys",
         spgemm_block_esc<float, false, false>,
         spgemm_block_esc<double, false, false>);
    bind(m, "spgemm_hash_esc", spgemm_hash_esc<float, true>,
         spgemm_hash_esc<double, true>);
    bind(m, "spgemm_hash_esc_wide_keys", spgemm_hash_esc<float, false>,
         spgemm_hash_esc<double, false>);
    bind(m, "spgemm_hash_esc_sort_reduce", spgemm_hash_esc_sort_reduce<float>,
         spgemm_hash_esc_sort_reduce<double>);
    bind(m, "spgemm_adaptive_esc", spgemm_adaptive_esc<float, false, true>,
         spgemm_adaptive_esc<double, false, true>);
    bind(m, "spgemm_adaptive_esc_wide_keys",
         spgemm_adaptive_esc<float, false, false>,
         spgemm_adaptive_esc<double, false, false>);
    bind(m, "spgemm_adaptive_esc_merged",
         spgemm_adaptive_esc<float, true, true>,
         spgemm_adaptive_esc<double, true, true>);
    bind(m, "spgemm_adaptive_esc_merged_wide_keys",
         spgemm_adaptive_esc<float, true, false>,
         spgemm_adaptive_esc<double, true, false>);
    bind(m, "spgemm_cusparse", spgemm_cusparse<float>, spgemm_cusparse<double>);
}
