import nanobind_gpu_example
import numpy as np
import pytest
import scipy.sparse
import torch

IMPLS = {
    "esc": nanobind_gpu_example.spgemm_esc,
    "esc_wide_keys": nanobind_gpu_example.spgemm_esc_wide_keys,
    "esc_one_sort": nanobind_gpu_example.spgemm_esc_one_sort,
    "esc_sort_reduce": nanobind_gpu_example.spgemm_esc_sort_reduce,
    "block_esc": nanobind_gpu_example.spgemm_block_esc,
    "block_esc_wide_keys": nanobind_gpu_example.spgemm_block_esc_wide_keys,
    "block_esc_merge": nanobind_gpu_example.spgemm_block_esc_merge,
    "block_esc_merge_runs": nanobind_gpu_example.spgemm_block_esc_merge_runs,
    "block_esc_merge_wide_keys": nanobind_gpu_example.spgemm_block_esc_merge_wide_keys,
    "hash_esc": nanobind_gpu_example.spgemm_hash_esc,
    "hash_esc_wide_keys": nanobind_gpu_example.spgemm_hash_esc_wide_keys,
    "hash_esc_sort_reduce": nanobind_gpu_example.spgemm_hash_esc_sort_reduce,
    "adaptive_esc": nanobind_gpu_example.spgemm_adaptive_esc,
    "adaptive_esc_wide_keys": nanobind_gpu_example.spgemm_adaptive_esc_wide_keys,
    "adaptive_esc_merged": nanobind_gpu_example.spgemm_adaptive_esc_merged,
    "adaptive_esc_merged_wide_keys": nanobind_gpu_example.spgemm_adaptive_esc_merged_wide_keys,
    "cusparse": nanobind_gpu_example.spgemm_cusparse,
}
# Block-ESC with each sort of segments, without and with the radix sort for
# thread blocks with one row
for _sort in ("", "_fused", "_lookup", "_merge"):
    for _one_row in ("", "_dispatch"):
        _name = f"block_esc_segmented{_sort}{_one_row}"
        IMPLS[_name] = getattr(nanobind_gpu_example, f"spgemm_{_name}")


@pytest.fixture(scope="module", autouse=True)
def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("SpGEMM is CUDA only")


@pytest.fixture(params=[np.float32, np.float64], ids=["f32", "f64"])
def dtype(request):
    """The type of the values: every variant has both."""
    return request.param


def random_csr(m: int, n: int, density: float, seed: int) -> scipy.sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    return scipy.sparse.random(
        m,
        n,
        density=density,
        format="csr",
        dtype=np.float32,
        random_state=rng,
        # Positive values, so no sum cancels to zero
        data_rvs=lambda k: rng.uniform(0.5, 1.5, k),
    )


def to_gpu(A: scipy.sparse.csr_matrix, dtype) -> list[torch.Tensor]:
    arrays = [
        A.indptr.astype(np.int32),
        A.indices.astype(np.int32),
        A.data.astype(dtype),
    ]
    return [torch.from_numpy(array).cuda() for array in arrays]


def check(impl: str, dtype, A: scipy.sparse.csr_matrix, B: scipy.sparse.csr_matrix):
    C_pos, C_crd, C_val = IMPLS[impl](
        *to_gpu(A, dtype), *to_gpu(B, dtype), B.shape[1]
    )
    C_pos, C_crd, C_val = (tensor.cpu().numpy() for tensor in (C_pos, C_crd, C_val))

    ref = scipy.sparse.csr_matrix(A @ B)
    ref.sort_indices()

    assert C_pos.dtype == np.int32
    assert C_crd.dtype == np.int32
    assert C_val.dtype == dtype
    assert np.array_equal(C_pos, ref.indptr)
    assert np.array_equal(C_crd, ref.indices)
    # The order of the additions differs between implementations
    assert np.allclose(C_val, ref.data, rtol=1e-4)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "m, l, n, density",
    [
        (1, 1, 1, 1.0),
        (33, 17, 5, 0.5),
        (1000, 1000, 1000, 0.01),
        (100, 5000, 300, 0.05),
        (5000, 100, 20000, 0.05),
        (20000, 20000, 20000, 0.0005),
    ],
)
def test_spgemm(impl: str, dtype, m: int, l: int, n: int, density: float):
    A = random_csr(m, l, density, seed=0)
    B = random_csr(l, n, density, seed=1)
    check(impl, dtype, A, B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_square(impl: str, dtype):
    A = random_csr(3000, 3000, 0.005, seed=0)
    check(impl, dtype, A, A)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_empty_A(impl: str, dtype):
    A = scipy.sparse.csr_matrix((100, 80), dtype=np.float32)
    B = random_csr(80, 60, 0.1, seed=1)
    check(impl, dtype, A, B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_no_products(impl: str, dtype):
    """A only has nonzeros in columns whose rows of B are empty."""
    A = random_csr(100, 100, 0.1, seed=0).tolil()
    A[:, :50] = 0
    B = random_csr(100, 100, 0.1, seed=1).tolil()
    B[50:, :] = 0
    check(impl, dtype, A.tocsr(), B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_empty_rows(impl: str, dtype):
    """Rows of A, rows of B and rows of C are empty."""
    A = random_csr(1000, 1000, 0.01, seed=0).tolil()
    A[::3, :] = 0
    A[-1, :] = 0
    B = random_csr(1000, 1000, 0.01, seed=1).tolil()
    B[::4, :] = 0
    check(impl, dtype, A.tocsr(), B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_dense_rows_and_columns(impl: str, dtype):
    """Many products of a row of C land in the same column."""
    A = random_csr(2000, 2000, 0.002, seed=0).tolil()
    A[[7, 1500], :] = 1.0
    B = random_csr(2000, 2000, 0.002, seed=1).tolil()
    B[:, [3, 999]] = 1.0
    check(impl, dtype, A.tocsr(), B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_rows_of_all_sizes(impl: str, dtype):
    """Rows of C with no product, a few products, and thousands of products."""
    rng = np.random.default_rng(0)
    A = random_csr(600, 400, 0.01, seed=0).tolil()
    for i, count in enumerate([0, 1, 2, 31, 32, 33, 255, 256, 257, 400]):
        A[10 * i, :] = 0
        A[10 * i, rng.choice(400, count, replace=False)] = 1.0
    B = random_csr(400, 500, 0.1, seed=1)
    check(impl, dtype, A.tocsr(), B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_one_column(impl: str, dtype):
    """Every product of a row of C lands in the same column."""
    A = random_csr(50, 3000, 0.5, seed=0)
    B = scipy.sparse.csr_matrix(np.ones((3000, 1), dtype=np.float32))
    check(impl, dtype, A, B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_many_columns(impl: str, dtype):
    """The column indices need more than 22 bits."""
    A = random_csr(300, 2000, 0.05, seed=0)
    B = random_csr(2000, 5_000_000, 2e-6, seed=1).tolil()
    # Columns that many products of a row land in, at both ends
    B[::2, [0, 4_999_999]] = 1.0
    check(impl, dtype, A, B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_all_column_bits(impl: str, dtype):
    """The last column has every bit of 22 set."""
    n = 1 << 22
    A = random_csr(300, 2000, 0.05, seed=0)
    B = random_csr(2000, n, 2e-6, seed=1).tolil()
    B[::2, [0, n - 1]] = 1.0
    check(impl, dtype, A, B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("n", [65536, 65537])
def test_spgemm_column_types(impl: str, dtype, n: int):
    """The columns fit in 16 bits, or need one more."""
    A = random_csr(300, 2000, 0.05, seed=0)
    B = random_csr(2000, n, 1e-4, seed=1).tolil()
    B[::2, [0, 65535, n - 1]] = 1.0
    check(impl, dtype, A, B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "row_products",
    [
        [1023],
        [1024],
        [1025],
        [3000],
        [1, 1023],
        [1023, 1],
        [512, 512],
        [600, 400, 30],
        [1000, 2000, 72],
        [1] * 1024,
        [2] * 700,
        [1500, 1500],
        [1500, 0, 0, 1500],
        [1030, 1018, 2048],
        [2048, 0, 1024, 1500, 500],
    ],
)
def test_spgemm_block_rows(impl: str, dtype, row_products: list[int]):
    """Rows start and end at chosen offsets in thread blocks of 1,024 products."""
    rng = np.random.default_rng(0)
    l, n = 3200, 8
    # Every row of B has one nonzero, so a row of A has one product per nonzero
    B = scipy.sparse.csr_matrix(
        (rng.uniform(0.5, 1.5, l), rng.integers(0, n, l), np.arange(l + 1)),
        shape=(l, n),
        dtype=np.float32,
    )
    indices = [np.sort(rng.choice(l, k, replace=False)) for k in row_products]
    A = scipy.sparse.csr_matrix(
        (
            rng.uniform(0.5, 1.5, sum(row_products)),
            np.concatenate(indices),
            np.concatenate([[0], np.cumsum(row_products)]),
        ),
        shape=(len(row_products), l),
        dtype=np.float32,
    )
    check(impl, dtype, A, B)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "row_products", [[1024], [2500], [700, 700, 700], [1] * 2048, [1500, 1500]]
)
def test_spgemm_block_without_duplicates(impl: str, dtype, row_products: list[int]):
    """No two products of a thread block of 1,024 products have the same column."""
    rng = np.random.default_rng(0)
    l = 3200
    # Every row of B has one nonzero, each in another column
    B = scipy.sparse.csr_matrix(
        (rng.uniform(0.5, 1.5, l), rng.permutation(l), np.arange(l + 1)),
        shape=(l, l),
        dtype=np.float32,
    )
    indices = [np.sort(rng.choice(l, k, replace=False)) for k in row_products]
    A = scipy.sparse.csr_matrix(
        (
            rng.uniform(0.5, 1.5, sum(row_products)),
            np.concatenate(indices),
            np.concatenate([[0], np.cumsum(row_products)]),
        ),
        shape=(len(row_products), l),
        dtype=np.float32,
    )
    check(impl, dtype, A, B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_repeated_calls(impl: str, dtype):
    """Results must not depend on earlier calls."""
    for seed in range(4):
        A = random_csr(500 * (seed + 1), 800, 0.01, seed)
        B = random_csr(800, 300 * (seed + 1), 0.01, seed + 10)
        check(impl, dtype, A, B)


def test_spgemm_shape_mismatch_is_rejected():
    A = random_csr(10, 10, 0.5, seed=0)
    pos, crd, val = to_gpu(A, np.float32)
    with pytest.raises(ValueError):
        nanobind_gpu_example.spgemm_esc(pos, crd, val[:-1], pos, crd, val, 10)
