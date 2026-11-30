import nanobind_gpu_example
import numpy as np
import pytest
import scipy.sparse
import torch

IMPLS = {
    "esc": nanobind_gpu_example.spgemm_esc,
    "cusparse": nanobind_gpu_example.spgemm_cusparse,
}


@pytest.fixture(scope="module", autouse=True)
def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("SpGEMM is CUDA only")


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


def to_gpu(A: scipy.sparse.csr_matrix) -> list[torch.Tensor]:
    arrays = [
        A.indptr.astype(np.int32),
        A.indices.astype(np.int32),
        A.data.astype(np.float32),
    ]
    return [torch.from_numpy(array).cuda() for array in arrays]


def check(impl: str, A: scipy.sparse.csr_matrix, B: scipy.sparse.csr_matrix):
    C_pos, C_crd, C_val = IMPLS[impl](*to_gpu(A), *to_gpu(B), B.shape[1])
    C_pos, C_crd, C_val = (tensor.cpu().numpy() for tensor in (C_pos, C_crd, C_val))

    ref = scipy.sparse.csr_matrix(A @ B)
    ref.sort_indices()

    assert C_pos.dtype == np.int32
    assert C_crd.dtype == np.int32
    assert C_val.dtype == np.float32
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
def test_spgemm(impl: str, m: int, l: int, n: int, density: float):
    A = random_csr(m, l, density, seed=0)
    B = random_csr(l, n, density, seed=1)
    check(impl, A, B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_square(impl: str):
    A = random_csr(3000, 3000, 0.005, seed=0)
    check(impl, A, A)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_empty_A(impl: str):
    A = scipy.sparse.csr_matrix((100, 80), dtype=np.float32)
    B = random_csr(80, 60, 0.1, seed=1)
    check(impl, A, B)


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_no_products(impl: str):
    """A only has nonzeros in columns whose rows of B are empty."""
    A = random_csr(100, 100, 0.1, seed=0).tolil()
    A[:, :50] = 0
    B = random_csr(100, 100, 0.1, seed=1).tolil()
    B[50:, :] = 0
    check(impl, A.tocsr(), B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_empty_rows(impl: str):
    """Rows of A, rows of B and rows of C are empty."""
    A = random_csr(1000, 1000, 0.01, seed=0).tolil()
    A[::3, :] = 0
    A[-1, :] = 0
    B = random_csr(1000, 1000, 0.01, seed=1).tolil()
    B[::4, :] = 0
    check(impl, A.tocsr(), B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_dense_rows_and_columns(impl: str):
    """Many products of a row of C land in the same column."""
    A = random_csr(2000, 2000, 0.002, seed=0).tolil()
    A[[7, 1500], :] = 1.0
    B = random_csr(2000, 2000, 0.002, seed=1).tolil()
    B[:, [3, 999]] = 1.0
    check(impl, A.tocsr(), B.tocsr())


@pytest.mark.parametrize("impl", IMPLS)
def test_spgemm_repeated_calls(impl: str):
    """Results must not depend on earlier calls."""
    for seed in range(4):
        A = random_csr(500 * (seed + 1), 800, 0.01, seed)
        B = random_csr(800, 300 * (seed + 1), 0.01, seed + 10)
        check(impl, A, B)


def test_spgemm_shape_mismatch_is_rejected():
    A = random_csr(10, 10, 0.5, seed=0)
    pos, crd, val = to_gpu(A)
    with pytest.raises(ValueError):
        nanobind_gpu_example.spgemm_esc(pos, crd, val[:-1], pos, crd, val, 10)
