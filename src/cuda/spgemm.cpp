#include "kernels/spgemm/spgemm.h"

#include <nanobind/stl/tuple.h>

#include <stdexcept>
#include <string>
#include <tuple>

#include "backend.h"

using namespace nb::literals;

namespace {

using CSRResult =
    std::tuple<GPUVector<int32_t>, GPUVector<int32_t>, GPUVector<float>>;

// name is "A" or "B", n is the number of columns
CSRMatrix make_csr(const std::string& name, const GPUVector<int32_t>& pos,
                   const GPUVector<int32_t>& crd, const GPUVector<float>& val,
                   int32_t n) {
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

// Binds a variant with the signature (A, B) -> C
void bind_variant(nb::module_& m, const char* name,
                  CSRMatrixOut (*variant)(const CSRMatrix&,
                                          const CSRMatrix&)) {
    m.def(
        name,
        [variant](
            const GPUVector<int32_t>& A_pos, const GPUVector<int32_t>& A_crd,
            const GPUVector<float>& A_val, const GPUVector<int32_t>& B_pos,
            const GPUVector<int32_t>& B_crd, const GPUVector<float>& B_val,
            int32_t n) {
            if (n < 0) {
                throw std::invalid_argument("n is negative");
            }
            const CSRMatrix B = make_csr("B", B_pos, B_crd, B_val, n);
            // A has one column per row of B
            const CSRMatrix A = make_csr("A", A_pos, A_crd, A_val, B.m);
            const CSRMatrixOut C = variant(A, B);
            return CSRResult{make_gpu_vector(C.pos, A.m + 1),
                             make_gpu_vector(C.crd, C.nnz),
                             make_gpu_vector(C.val, C.nnz)};
        },
        "A_pos"_a.noconvert(), "A_crd"_a.noconvert(), "A_val"_a.noconvert(),
        "B_pos"_a.noconvert(), "B_crd"_a.noconvert(), "B_val"_a.noconvert(),
        "n"_a,
        "Returns (C_pos, C_crd, C_val) for C = A B, with A and B (n columns) "
        "in CSR");
}

}  // namespace

void bind_spgemm(nb::module_& m) {
    bind_variant(m, "spgemm_esc", spgemm_esc);
    bind_variant(m, "spgemm_cusparse", spgemm_cusparse);
}
