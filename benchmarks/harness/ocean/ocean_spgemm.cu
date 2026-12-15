// Times Ocean (third_party/ocean) on inputs written by benchmarks/spgemm.py,
// see ../spgemm.h.
//
//   ocean_spgemm <dir>
//
// Ocean computes in double precision, f64.
//
// Ocean's entry point is a loop of multiplications, and has no call for one
// of them. An iteration of the loop frees the temporaries and the C of the
// iteration before, allocates C, computes it, has nnz(C) on the host, and
// prints a line. The harness takes its own time at each of these lines. The
// time between two lines is the time of one complete multiplication, with
// the frees, as for the other systems. It is the median of RUNS of them,
// after one warmup iteration. Ocean creates its streams and events once,
// before the loop, which is not timed.

#include <cub/cub.cuh>

#include <iostream>
#include <streambuf>

#include "../spgemm.h"
// Needs cub.cuh before it, as in Ocean's main.cu
#include "SpGEMM.cuh"

static std::shared_ptr<somespgemm::cuCSR> to_ocean(
    const harness::CSR<double>& A) {
    somespgemm::CSR host;
    host.alloc(A.m, A.n, A.nnz);
    std::copy(A.pos.begin(), A.pos.end(), host.row_offsets.get());
    std::copy(A.crd.begin(), A.crd.end(), host.col_ids.get());
    std::copy(A.val.begin(), A.val.end(), host.data.get());
    return std::make_shared<somespgemm::cuCSR>(host);
}

// Stands in for the buffer of std::cout, which Ocean prints to. Takes the
// time at the end of every line that an iteration of Ocean's loop ends with.
struct IterationClock : std::streambuf {
    std::string line;
    // The time in ms at the end of each iteration
    std::vector<double> ends;

    int overflow(int c) override {
        if (c == '\n') {
            if (line.rfind("Iteration ", 0) == 0) {
                ends.push_back(harness::now_ms());
            }
            line.clear();
        } else if (c != EOF) {
            line.push_back(static_cast<char>(c));
        }
        return c;
    }
};

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <dir>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const auto A = to_ocean(harness::read_csr<double>(dir + "/A.bin"));
    const auto B = to_ocean(harness::read_csr<double>(dir + "/B.bin"));

    // The settings of Ocean's config/bench.json, with our iteration counts
    somespgemm::Config config;
    config.warmup_iters = 1;
    config.bench_iters = harness::RUNS;
    somespgemm::SpGEMM spgemm{config};

    IterationClock clock;
    std::streambuf* cout_buffer = std::cout.rdbuf(&clock);
    const std::shared_ptr<somespgemm::cuCSR> C = spgemm.run(A, B);
    std::cout.rdbuf(cout_buffer);
    harness::timed();

    if (clock.ends.size() != 1 + harness::RUNS) {
        fprintf(stderr, "Failed to time the iterations of Ocean\n");
        return 1;
    }
    // The first iteration is the warmup, and each later one is timed from
    // the end of the iteration before it
    std::vector<double> times;
    for (int i = 1; i <= harness::RUNS; i++) {
        times.push_back(clock.ends[i] - clock.ends[i - 1]);
    }
    std::sort(times.begin(), times.end());
    const double median = times[harness::RUNS / 2];

    const somespgemm::CSR host_C(*C);
    harness::CSRResult<double> result;
    result.pos.assign(host_C.row_offsets.get(),
                      host_C.row_offsets.get() + host_C.rows + 1);
    // Ocean does not guarantee the last offset
    result.pos[host_C.rows] = host_C.nnz;
    result.crd.assign(host_C.col_ids.get(), host_C.col_ids.get() + host_C.nnz);
    result.val.assign(host_C.data.get(), host_C.data.get() + host_C.nnz);
    harness::write_result(dir, result, median);
    return 0;
}
