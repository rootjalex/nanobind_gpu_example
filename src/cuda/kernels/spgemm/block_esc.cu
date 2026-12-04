#include <cub/device/device_scan.cuh>
#include <tuple>
#include <type_traits>

#include "esc.h"
#include "kernels/block_reduce.h"

using namespace spgemm;

namespace {

// Warps of slots in the products of a thread block
const int32_t BLOCK_WARPS = BLOCK_PRODUCTS / WARP_SIZE;

// Where reduce_kernel writes. cols and vals have a slot per product, masks
// and counts an entry per warp of slots, and the others an entry per thread
// block and a last entry for the end.
template <typename Col>
struct Reduced {
    Col* cols;
    float* vals;
    uint32_t* masks;
    int32_t* counts;
    int32_t* open_first;
    int32_t* open_count;
    int32_t* finished_count;
};

// Expand and reduce: a thread block computes BLOCK_PRODUCTS consecutive
// products, sorts them by row and column, and sums each run. Run r of the
// block, in this order, is a reduced product. Its column and sum are
// written to slot r of the block in cols and vals, so the reduced products
// of a block are at the start of its slots.
//
// A row with all its products in one thread block is finished: its reduced
// products are its nonzeros. The other rows are open. A block has at most
// two open rows, the row of its first product and the row of its last
// product, and a row that is both counts as the first. open_first gets the
// number of reduced products of the open first row, open_count the number
// of all open ones, and finished_count the number of finished ones.
//
// masks and counts are of the products in sorted order, as in Ranks: the
// last product of each run is a nonzero. Their ranks say where the reduced
// products of a row start.
//
// The sort key of a product is the offset in the thread block of the first
// product of its row, then its column in the low col_bits bits. The products
// of a row are consecutive, so this is the order by row and column. A key
// has at most key_bits bits, and Sort::Key is an unsigned integer with at
// least as many. Sort is MergeSort or RadixSort. Col is the type of the
// columns of the reduced products, as in esc.h.
//
// With NarrowKeys, the sort is on the bits that the keys of the thread block
// have: the largest offset in a key is the one of the row of the last
// product, so a block with products of one row sorts on col_bits bits.
// Without, the sort is on key_bits bits.
template <typename Sort, typename Col, bool NarrowKeys>
__global__ void reduce_kernel(CSRMatrix A, CSRMatrix B, const int32_t* T,
                              const int32_t* R, int32_t n, int col_bits,
                              int key_bits, Reduced<Col> out) {
    using Key = typename Sort::Key;
    using Discontinuity = cub::BlockDiscontinuity<Key, REDUCE_THREADS>;
    using Scan = cub::BlockScan<RunScan, REDUCE_THREADS>;
    // The steps use the shared memory one after the other
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Discontinuity::TempStorage discontinuity;
        typename Scan::TempStorage scan;
    } temp;
    // The reduced products, and how many there are
    __shared__ Col reduced_cols[BLOCK_PRODUCTS];
    __shared__ float reduced_vals[BLOCK_PRODUCTS];
    __shared__ int32_t reduced;
    // Sorted products that are the last of their run
    __shared__ uint32_t tails[BLOCK_WARPS];
    // The rows before first_end in the key are the open first row, and the
    // rows from last_row are the open last row
    __shared__ int32_t first_end;
    __shared__ int32_t last_row;
    // The largest offset in a key of the block
    __shared__ int32_t max_row;
    // Reduced products of the open first row, and reduced products before
    // the open last row
    __shared__ int32_t first_count;
    __shared__ int32_t last_begin;

    const int32_t block_begin = blockIdx.x * BLOCK_PRODUCTS;
    const int32_t block_end = cuda::std::min(block_begin + BLOCK_PRODUCTS, n);
    if (threadIdx.x < BLOCK_WARPS) {
        tails[threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
        first_count = 0;
        last_begin = 0;
    }

    // Expand, in ROUNDS rounds. A warp has consecutive products, and in
    // each round its threads take the next warpSize of them, one each.
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * ROUNDS;
    Key keys[ROUNDS];
    float values[ROUNDS];
    // The nonzero of A and the row of the product of the round before
    int32_t jp = 0;
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        // The products of this round come after the last product of the
        // round before, so their searches start where its searches ended
        const int32_t last_jp = __shfl_sync(0xffffffff, jp, warpSize - 1);
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        if (t >= n) {
            // Past the last product. The key is of a row that starts
            // after the last product, which is after the keys of the
            // products.
            keys[round] = static_cast<Key>(n - block_begin) << col_bits;
            values[round] = 0;
            continue;
        }
        if (round == 0) {
            jp = find_offset(T, A.nnz, t);
            i = find_offset(R, A.m, t);
        } else {
            jp = find_offset(T, A.nnz, last_jp, t);
            i = find_offset(R, A.m, last_i, t);
        }
        const Product product = get_product(A, B, T, jp, t);
        const int32_t row = cuda::std::max(R[i], block_begin) - block_begin;
        keys[round] = static_cast<Key>(row) << col_bits | product.k;
        values[round] = product.v;

        // The row of the first product is open if it starts before the
        // block. The row of the last product is open if it ends after the
        // block, and is not the first row.
        if (t == block_begin) {
            first_end = R[i] < block_begin ? 1 : 0;
        }
        if (t == block_end - 1) {
            const bool open = R[i] >= block_begin && R[i + 1] > block_end;
            last_row = open ? row : BLOCK_PRODUCTS;
            // A block with fewer than BLOCK_PRODUCTS products has keys
            // past the last product
            const int32_t products = block_end - block_begin;
            max_row = products < BLOCK_PRODUCTS ? products : row;
        }
    }
    __syncthreads();

    // Sort. A thread then has ROUNDS consecutive products of the sorted
    // order, from `begin`.
    const int row_bits = cuda::std::bit_width(static_cast<uint32_t>(max_row));
    Sort::sort(temp.sort, keys, values,
               NarrowKeys ? row_bits + col_bits : key_bits);
    __syncthreads();
    const int32_t begin = threadIdx.x * ROUNDS;

    // Reduce: the last product of a run gets the sum of the run and the
    // number of runs up to it
    int32_t head[ROUNDS];
    int32_t tail[ROUNDS];
    Discontinuity(temp.discontinuity)
        .FlagHeadsAndTails(head, tail, keys, cuda::std::not_equal_to<>{});
    __syncthreads();
    RunScan runs[ROUNDS];
    for (int32_t q = 0; q < ROUNDS; q++) {
        runs[q] = {head[q], values[q]};
    }
    Scan(temp.scan).InclusiveScan(runs, runs, AddRuns{});

    // Put the reduced products in shared memory, in order
    const Key col_mask = (Key{1} << col_bits) - 1;
    uint32_t mask = 0;
    for (int32_t q = 0; q < ROUNDS; q++) {
        if (block_begin + begin + q >= block_end || !tail[q]) {
            continue;
        }
        const int32_t r = runs[q].count - 1;
        reduced_cols[r] = static_cast<Col>(keys[q] & col_mask);
        reduced_vals[r] = runs[q].sum;
        mask |= 1u << q;
        // The reduced products are in row order, so the last one of the
        // rows before a row says how many there are
        const int32_t row = static_cast<int32_t>(keys[q] >> col_bits);
        if (row < first_end) {
            atomicMax(&first_count, r + 1);
        }
        if (row < last_row) {
            atomicMax(&last_begin, r + 1);
        }
        if (block_begin + begin + q == block_end - 1) {
            reduced = r + 1;
        }
    }
    // The products of a thread are in one warp of slots
    atomicOr(&tails[begin / WARP_SIZE], mask << (begin % WARP_SIZE));
    __syncthreads();

    // Write the reduced products, in ROUNDS rounds. In each round the
    // threads of the block take consecutive ones.
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t r = round * REDUCE_THREADS + threadIdx.x;
        if (r < reduced) {
            out.cols[block_begin + r] = reduced_cols[r];
            out.vals[block_begin + r] = reduced_vals[r];
        }
    }
    const int32_t warp = block_begin / WARP_SIZE + threadIdx.x;
    if (threadIdx.x < BLOCK_WARPS && warp * WARP_SIZE < n) {
        out.masks[warp] = tails[threadIdx.x];
        out.counts[warp] = cuda::std::popcount(tails[threadIdx.x]);
    }
    if (threadIdx.x == 0) {
        out.open_first[blockIdx.x] = first_count;
        out.open_count[blockIdx.x] = first_count + reduced - last_begin;
        out.finished_count[blockIdx.x] = last_begin - first_count;
        // The entry for the end, after the last block, has no reduced
        // products
        if (blockIdx.x == gridDim.x - 1) {
            out.open_first[gridDim.x] = 0;
            out.open_count[gridDim.x] = 0;
            out.finished_count[gridDim.x] = 0;
        }
    }
}

// The products of a thread block of segment_reduce_kernel, in shared memory.
// The products are in row order, so the products of a row are a segment of
// consecutive slots. The slots past the last product are a segment of their
// own.
template <typename Col>
struct Slots {
    // The products by slot. A merge can read up to ROUNDS columns past the
    // end of a run.
    Col cols[BLOCK_PRODUCTS + ROUNDS];
    float vals[BLOCK_PRODUCTS];
    // Slots that are the first of their segment, per warp of slots. The
    // entry for the end has a first slot.
    uint32_t starts[BLOCK_WARPS + 1];
    // The segment of the first slot of each thread
    int32_t segment_begin[REDUCE_THREADS];
    int32_t segment_end[REDUCE_THREADS];

    // Whether a segment starts at `slot`, which is at most BLOCK_PRODUCTS
    __device__ bool starts_at(int32_t slot) const {
        return starts[slot / WARP_SIZE] >> (slot % WARP_SIZE) & 1;
    }
};

// The sorts of the segments of a thread block by column. A thread has the
// ROUNDS consecutive slots from threadIdx.x * ROUNDS in keys and values, as
// they are in `slots`, and has the sorted ones afterwards. Bit q of `first`
// is set if slot q of the thread is the first of its segment. The columns
// have col_bits bits. A product stays in the segment of its row, so no sort
// needs the row of a product.

struct SegmentSortTag {};

// A merge sort. Each thread sorts its slots, and each merge round merges
// pairs of runs of slots. At most one segment has slots in both runs of a
// pair, and merging these slots by column merges the runs.
template <typename Col>
struct SegmentMergeSort : SegmentSortTag {
    struct TempStorage {};

    __device__ static void sort(TempStorage& temp, Slots<Col>& slots,
                                uint32_t first, Col (&keys)[ROUNDS],
                                float (&values)[ROUNDS], int col_bits) {
        const int32_t begin = threadIdx.x * ROUNDS;
        // An odd-even transposition sort of the slots of the thread. It
        // only swaps slots of the same segment.
        for (int32_t pass = 0; pass < ROUNDS; pass++) {
            for (int32_t q = pass % 2; q + 1 < ROUNDS; q += 2) {
                if (!(first >> (q + 1) & 1) && keys[q + 1] < keys[q]) {
                    const Col key = keys[q];
                    keys[q] = keys[q + 1];
                    keys[q + 1] = key;
                    const float value = values[q];
                    values[q] = values[q + 1];
                    values[q + 1] = value;
                }
            }
        }

        // The merge rounds. In each, runs of `size` slots are sorted, and
        // pairs of them are merged. The sorted slots of the threads are in
        // shared memory, and a thread merges into its own slots.
        bool moved = true;
        for (int32_t size = ROUNDS; size < BLOCK_PRODUCTS; size *= 2) {
            if (moved) {
                for (int32_t q = 0; q < ROUNDS; q++) {
                    slots.cols[begin + q] = keys[q];
                    slots.vals[begin + q] = values[q];
                }
            }
            __syncthreads();
            moved = false;

            // The pair of runs with the slots of this thread: [pair, mid)
            // and [mid, pair + 2 size)
            const int32_t pair = begin / (2 * size) * (2 * size);
            const int32_t mid = pair + size;
            // Only the segment of slot mid can have slots in both runs.
            // Its slots in the pair are [lo, hi).
            const int32_t lo =
                cuda::std::max(slots.segment_begin[mid / ROUNDS], pair);
            const int32_t hi = cuda::std::min(slots.segment_end[mid / ROUNDS],
                                              pair + 2 * size);
            // The slots of this thread in [lo, hi)
            const int32_t merge_begin = cuda::std::max(begin, lo);
            const int32_t merge_end = cuda::std::min(begin + ROUNDS, hi);
            if (lo < mid && merge_begin < merge_end) {
                // The slots that come before merge_begin are `diag` slots
                // of the two runs, of which `before` are of the first run
                const int32_t diag = merge_begin - lo;
                const int32_t before =
                    cub::MergePath(slots.cols + lo, slots.cols + mid, mid - lo,
                                   hi - mid, diag, cuda::std::less<>{});
                const int32_t begin1 = lo + before;
                const int32_t begin2 = mid + diag - before;
                // Merges ROUNDS slots, of which the first ones are needed
                Col merged[ROUNDS];
                int from[ROUNDS];
                cub::SerialMerge(slots.cols, begin1, begin2, mid - begin1,
                                 hi - begin2, merged, from, cuda::std::less<>{},
                                 Col{0});
                for (int32_t slot = merge_begin; slot < merge_end; slot++) {
                    keys[slot - begin] = merged[slot - merge_begin];
                    values[slot - begin] = slots.vals[from[slot - merge_begin]];
                }
                moved = true;
            }
            __syncthreads();
        }
    }
};

// A pass of a radix sort is on DIGIT_BITS bits of the columns
const int32_t DIGIT_BITS = 4;
const int32_t DIGITS = 1 << DIGIT_BITS;
// DigitCounts has one 16-bit field per digit, FIELDS of them in a word
const int32_t FIELDS = 4;
const int32_t FIELD_BITS = 16;

// The digit of a column in the pass on its bits from `shift`
template <typename Col>
__device__ int32_t digit_of(Col col, int shift) {
    return col >> shift & (DIGITS - 1);
}

// The number of slots with each digit, among the slots of a range that are
// in the segment of the last slot of the range. A segment has at most
// BLOCK_PRODUCTS slots, so a count fits in a field.
struct DigitCounts {
    uint64_t words[DIGITS / FIELDS];
    // Whether a segment starts in the range
    int32_t head;

    // The counts of one slot
    __device__ static DigitCounts of(int32_t digit, bool head) {
        DigitCounts counts{};
        counts.words[digit / FIELDS] = uint64_t{1}
                                       << (FIELD_BITS * (digit % FIELDS));
        counts.head = head;
        return counts;
    }

    // Number of slots with `digit`
    __device__ int32_t at(int32_t digit) const {
        return words[digit / FIELDS] >> (FIELD_BITS * (digit % FIELDS)) &
               ((1 << FIELD_BITS) - 1);
    }

    // Number of slots with a digit below `digit`, which is at most DIGITS
    __device__ int32_t below(int32_t digit) const {
        int32_t count = 0;
        for (int32_t w = 0; w < DIGITS / FIELDS; w++) {
            // The fields of this word with a digit below `digit`
            const int32_t fields =
                cuda::std::clamp(digit - FIELDS * w, 0, int32_t{FIELDS});
            const uint64_t mask =
                fields == FIELDS ? ~uint64_t{0}
                                 : (uint64_t{1} << (FIELD_BITS * fields)) - 1;
            // The product has the sum of the fields in its top field
            count += static_cast<int32_t>((words[w] & mask) *
                                              0x0001000100010001ull >>
                                          (FIELD_BITS * (FIELDS - 1)));
        }
        return count;
    }
};

// The counts of the range a followed by the range b
struct AddDigits {
    __device__ DigitCounts operator()(const DigitCounts& a,
                                      const DigitCounts& b) const {
        // The slots of a are not in the segment of the last slot of b
        if (b.head) {
            return b;
        }
        DigitCounts sum = a;
        for (int32_t w = 0; w < DIGITS / FIELDS; w++) {
            sum.words[w] += b.words[w];
        }
        return sum;
    }
};

// The end of a pass of a radix sort: a thread moves the products of its
// slots to the slots `to`, and reads the products that were moved to its
// slots. No thread reads the slots between the barrier before the call and
// the barrier in it.
template <typename Col>
__device__ void move_products(Slots<Col>& slots, const int32_t (&to)[ROUNDS],
                              Col (&keys)[ROUNDS], float (&values)[ROUNDS]) {
    const int32_t begin = threadIdx.x * ROUNDS;
    for (int32_t q = 0; q < ROUNDS; q++) {
        slots.cols[to[q]] = keys[q];
        slots.vals[to[q]] = values[q];
    }
    __syncthreads();
    for (int32_t q = 0; q < ROUNDS; q++) {
        keys[q] = slots.cols[begin + q];
        values[q] = slots.vals[begin + q];
    }
}

// The radix sorts have one pass per DIGIT_BITS bits of a column. A pass
// sorts every segment by a digit, and keeps the order of the slots with the
// same digit. Where a product goes depends on the earlier slots of its
// segment, which a scan of the slots counts, and on the later slots of its
// segment with a smaller digit. The sorts differ in how they count the
// later slots.

// With a second scan, of the slots from the last to the first. A product
// moves to the left by the number of earlier slots of its segment with a
// larger digit, and to the right by the number of later slots of its
// segment with a smaller digit.
template <typename Col>
struct SegmentRadixSort : SegmentSortTag {
    using Scan = cub::BlockScan<DigitCounts, REDUCE_THREADS>;
    struct TempStorage {
        typename Scan::TempStorage scan;
        // For each slot, the later slots of its segment with a smaller
        // digit
        uint16_t later_smaller[BLOCK_PRODUCTS];
    };

    __device__ static void sort(TempStorage& temp, Slots<Col>& slots,
                                uint32_t first, Col (&keys)[ROUNDS],
                                float (&values)[ROUNDS], int col_bits) {
        const int32_t begin = threadIdx.x * ROUNDS;
        for (int shift = 0; shift < col_bits; shift += DIGIT_BITS) {
            int32_t digits[ROUNDS];
            DigitCounts counts[ROUNDS];

            // From the last slot to the first: this thread scans the slots
            // of the thread that is as far from the end as this thread is
            // from the start. In this order, a segment starts at its last
            // slot.
            for (int32_t q = 0; q < ROUNDS; q++) {
                const int32_t slot = BLOCK_PRODUCTS - 1 - begin - q;
                digits[q] = digit_of(slots.cols[slot], shift);
                counts[q] =
                    DigitCounts::of(digits[q], slots.starts_at(slot + 1));
            }
            Scan(temp.scan).InclusiveScan(counts, counts, AddDigits{});
            for (int32_t q = 0; q < ROUNDS; q++) {
                const int32_t slot = BLOCK_PRODUCTS - 1 - begin - q;
                temp.later_smaller[slot] = counts[q].below(digits[q]);
            }
            __syncthreads();

            // From the first slot to the last
            for (int32_t q = 0; q < ROUNDS; q++) {
                digits[q] = digit_of(keys[q], shift);
                counts[q] = DigitCounts::of(digits[q], first >> q & 1);
            }
            Scan(temp.scan).InclusiveScan(counts, counts, AddDigits{});
            __syncthreads();

            int32_t to[ROUNDS];
            for (int32_t q = 0; q < ROUNDS; q++) {
                const int32_t earlier_larger =
                    counts[q].below(DIGITS) - counts[q].below(digits[q] + 1);
                to[q] =
                    begin + q - earlier_larger + temp.later_smaller[begin + q];
            }
            move_products(slots, to, keys, values);
        }
    }
};

// The counts of the two scans of SegmentRadixSort, for one scan of both
struct BothCounts {
    DigitCounts forward;
    DigitCounts backward;
};

struct AddBoth {
    __device__ BothCounts operator()(const BothCounts& a,
                                     const BothCounts& b) const {
        return {AddDigits{}(a.forward, b.forward),
                AddDigits{}(a.backward, b.backward)};
    }
};

// As SegmentRadixSort, with its two scans as one: a thread scans its slots
// and, in the other direction, the slots of the thread that is as far from
// the end as the thread is from the start.
template <typename Col>
struct SegmentFusedRadixSort : SegmentSortTag {
    using Scan = cub::BlockScan<BothCounts, REDUCE_THREADS>;
    struct TempStorage {
        typename Scan::TempStorage scan;
        // For each slot, the later slots of its segment with a smaller
        // digit
        uint16_t later_smaller[BLOCK_PRODUCTS];
    };

    __device__ static void sort(TempStorage& temp, Slots<Col>& slots,
                                uint32_t first, Col (&keys)[ROUNDS],
                                float (&values)[ROUNDS], int col_bits) {
        const int32_t begin = threadIdx.x * ROUNDS;
        for (int shift = 0; shift < col_bits; shift += DIGIT_BITS) {
            int32_t digits[ROUNDS];
            // Of the slots of the other thread, from its last to its first
            int32_t other_digits[ROUNDS];
            BothCounts counts[ROUNDS];
            for (int32_t q = 0; q < ROUNDS; q++) {
                const int32_t other = BLOCK_PRODUCTS - 1 - begin - q;
                digits[q] = digit_of(keys[q], shift);
                other_digits[q] = digit_of(slots.cols[other], shift);
                // From the last slot to the first, a segment starts at its
                // last slot
                counts[q] = {DigitCounts::of(digits[q], first >> q & 1),
                             DigitCounts::of(other_digits[q],
                                             slots.starts_at(other + 1))};
            }
            Scan(temp.scan).InclusiveScan(counts, counts, AddBoth{});
            for (int32_t q = 0; q < ROUNDS; q++) {
                const int32_t other = BLOCK_PRODUCTS - 1 - begin - q;
                temp.later_smaller[other] =
                    counts[q].backward.below(other_digits[q]);
            }
            __syncthreads();

            int32_t to[ROUNDS];
            for (int32_t q = 0; q < ROUNDS; q++) {
                const DigitCounts& earlier = counts[q].forward;
                const int32_t earlier_larger =
                    earlier.below(DIGITS) - earlier.below(digits[q] + 1);
                to[q] =
                    begin + q - earlier_larger + temp.later_smaller[begin + q];
            }
            move_products(slots, to, keys, values);
        }
    }
};

// With one scan. The counts of the scan at the last slot of a segment are
// the counts of the whole segment, and every slot of the segment looks them
// up. A product goes behind the slots of its segment with a smaller digit
// and the earlier slots with the same digit.
template <typename Col>
struct SegmentLookupRadixSort : SegmentSortTag {
    using Scan = cub::BlockScan<DigitCounts, REDUCE_THREADS>;
    struct TempStorage {
        typename Scan::TempStorage scan;
        // For each thread with the last slot of a segment among its slots:
        // the counts at the first such slot. A segment that ends in the
        // slots of another thread than it starts in is the first that ends
        // there.
        DigitCounts ending[REDUCE_THREADS];
    };

    __device__ static void sort(TempStorage& temp, Slots<Col>& slots,
                                uint32_t first, Col (&keys)[ROUNDS],
                                float (&values)[ROUNDS], int col_bits) {
        const int32_t begin = threadIdx.x * ROUNDS;
        const int32_t next = begin + ROUNDS;
        // The last slot of the segment of each slot of the thread. The
        // segment of the last slot of the thread ends before the first
        // segment that starts at `next` or later.
        int32_t last[ROUNDS];
        int32_t w = next / WARP_SIZE;
        uint32_t mask = slots.starts[w] >> (next % WARP_SIZE)
                                               << (next % WARP_SIZE);
        while (mask == 0) {
            w++;
            mask = slots.starts[w];
        }
        last[ROUNDS - 1] = w * WARP_SIZE + cuda::std::countr_zero(mask) - 1;
        for (int32_t q = ROUNDS - 2; q >= 0; q--) {
            last[q] = (first >> (q + 1) & 1) ? begin + q : last[q + 1];
        }

        for (int shift = 0; shift < col_bits; shift += DIGIT_BITS) {
            int32_t digits[ROUNDS];
            DigitCounts counts[ROUNDS];
            for (int32_t q = 0; q < ROUNDS; q++) {
                digits[q] = digit_of(keys[q], shift);
                counts[q] = DigitCounts::of(digits[q], first >> q & 1);
            }
            Scan(temp.scan).InclusiveScan(counts, counts, AddDigits{});
            // The segment of the first slot of the thread is the first
            // that ends
            if (last[0] < next) {
                temp.ending[threadIdx.x] = counts[last[0] - begin];
            }
            __syncthreads();

            int32_t to[ROUNDS];
            for (int32_t q = 0; q < ROUNDS; q++) {
                const DigitCounts segment = last[q] < next
                                                ? counts[last[q] - begin]
                                                : temp.ending[last[q] / ROUNDS];
                // counts[q] is of the slots of the segment up to this one
                const int32_t segment_begin =
                    begin + q + 1 - counts[q].below(DIGITS);
                to[q] = segment_begin + segment.below(digits[q]) +
                        counts[q].at(digits[q]) - 1;
            }
            move_products(slots, to, keys, values);
        }
    }
};

// Sorts a thread block with the products of one row with the radix sort of
// block_reduce.h, on the bits of the columns, and the other thread blocks
// with Sort
template <typename Sort, typename Col>
struct OneRowRadixSort : SegmentSortTag {
    union TempStorage {
        typename RadixSort<Col>::TempStorage radix;
        typename Sort::TempStorage segments;
    };

    __device__ static void sort(TempStorage& temp, Slots<Col>& slots,
                                uint32_t first, Col (&keys)[ROUNDS],
                                float (&values)[ROUNDS], int col_bits) {
        // The segment of the first slot has every slot
        if (slots.segment_end[0] == BLOCK_PRODUCTS) {
            RadixSort<Col>::sort(temp.radix, keys, values, col_bits);
        } else {
            Sort::sort(temp.segments, slots, first, keys, values, col_bits);
        }
    }
};

// Expand and reduce as reduce_kernel, with a sort that has no rows in its
// keys: the segment of each row is sorted by column, see Slots. Sort is a
// sort of segments, and the columns have col_bits bits.
template <typename Sort, typename Col>
__global__ void segment_reduce_kernel(CSRMatrix A, CSRMatrix B,
                                      const int32_t* T, const int32_t* R,
                                      int32_t n, int col_bits,
                                      Reduced<Col> out) {
    using Discontinuity = cub::BlockDiscontinuity<Col, REDUCE_THREADS>;
    using Scan = cub::BlockScan<RunScan, REDUCE_THREADS>;
    // The steps use the shared memory one after the other
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Discontinuity::TempStorage discontinuity;
        typename Scan::TempStorage scan;
    } temp;
    // The products during the sort. Their cols and vals hold the reduced
    // products after it.
    __shared__ Slots<Col> slots;
    // How many reduced products there are
    __shared__ int32_t reduced;
    // Sorted products that are the last of their run
    __shared__ uint32_t tails[BLOCK_WARPS];
    // The slots before first_end are the open first row, and the slots from
    // last_row are the open last row
    __shared__ int32_t first_end;
    __shared__ int32_t last_row;
    // Reduced products of the open first row, and reduced products before
    // the open last row
    __shared__ int32_t first_count;
    __shared__ int32_t last_begin;

    const int32_t block_begin = blockIdx.x * BLOCK_PRODUCTS;
    const int32_t block_end = cuda::std::min(block_begin + BLOCK_PRODUCTS, n);
    if (threadIdx.x < BLOCK_WARPS) {
        tails[threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
        first_count = 0;
        last_begin = 0;
        slots.starts[BLOCK_WARPS] = 1;
    }

    // Expand into the slots, in ROUNDS rounds. A warp has consecutive
    // products, and in each round its threads take the next warpSize of
    // them, one each.
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * ROUNDS;
    // The nonzero of A and the row of the product of the round before
    int32_t jp = 0;
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t slot = t - block_begin;
        // The products of this round come after the last product of the
        // round before, so their searches start where its searches ended
        const int32_t last_jp = __shfl_sync(0xffffffff, jp, warpSize - 1);
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        // The segment of the slot. The slots past the last product are one
        // segment.
        int32_t segment_begin = n - block_begin;
        int32_t segment_end = BLOCK_PRODUCTS;
        if (t >= n) {
            slots.cols[slot] = 0;
            slots.vals[slot] = 0;
        } else {
            if (round == 0) {
                jp = find_offset(T, A.nnz, t);
                i = find_offset(R, A.m, t);
            } else {
                jp = find_offset(T, A.nnz, last_jp, t);
                i = find_offset(R, A.m, last_i, t);
            }
            const Product product = get_product(A, B, T, jp, t);
            slots.cols[slot] = product.k;
            slots.vals[slot] = product.v;
            segment_begin = cuda::std::max(R[i], block_begin) - block_begin;
            segment_end = cuda::std::min(R[i + 1], block_end) - block_begin;

            // The row of the first product is open if it starts before the
            // block. The row of the last product is open if it ends after
            // the block, and is not the first row.
            if (t == block_begin) {
                first_end = R[i] < block_begin ? segment_end : 0;
            }
            if (t == block_end - 1) {
                const bool open = R[i] >= block_begin && R[i + 1] > block_end;
                last_row = open ? segment_begin : BLOCK_PRODUCTS;
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffff, slot == segment_begin);
        if (lane == 0) {
            slots.starts[slot / warpSize] = mask;
        }
        if (slot % ROUNDS == 0) {
            slots.segment_begin[slot / ROUNDS] = segment_begin;
            slots.segment_end[slot / ROUNDS] = segment_end;
        }
    }
    __syncthreads();

    // Sort. A thread has the ROUNDS consecutive slots from `begin`.
    const int32_t begin = threadIdx.x * ROUNDS;
    Col keys[ROUNDS];
    float values[ROUNDS];
    // Bit q is set if slot begin + q is the first of its segment. Bit
    // ROUNDS is of the first slot of the next thread.
    uint32_t first = 0;
    for (int32_t q = 0; q < ROUNDS; q++) {
        keys[q] = slots.cols[begin + q];
        values[q] = slots.vals[begin + q];
    }
    for (int32_t q = 0; q <= ROUNDS; q++) {
        first |= static_cast<uint32_t>(slots.starts_at(begin + q)) << q;
    }
    Sort::sort(temp.sort, slots, first, keys, values, col_bits);
    __syncthreads();

    // Reduce: the last product of a run gets the sum of the run and the
    // number of runs up to it. A segment starts a run.
    int32_t head[ROUNDS];
    int32_t tail[ROUNDS];
    Discontinuity(temp.discontinuity)
        .FlagHeadsAndTails(head, tail, keys, cuda::std::not_equal_to<>{});
    __syncthreads();
    RunScan runs[ROUNDS];
    for (int32_t q = 0; q < ROUNDS; q++) {
        head[q] |= first >> q & 1;
        tail[q] |= first >> (q + 1) & 1;
        runs[q] = {head[q], values[q]};
    }
    Scan(temp.scan).InclusiveScan(runs, runs, AddRuns{});

    // Put the reduced products in shared memory, in order. Every thread has
    // its products of the sorted order, so the slots are free.
    uint32_t mask = 0;
    for (int32_t q = 0; q < ROUNDS; q++) {
        const int32_t slot = begin + q;
        if (block_begin + slot >= block_end || !tail[q]) {
            continue;
        }
        const int32_t r = runs[q].count - 1;
        slots.cols[r] = keys[q];
        slots.vals[r] = runs[q].sum;
        mask |= 1u << q;
        // The reduced products are in row order, so the last one of the
        // rows before a row says how many there are
        if (slot < first_end) {
            atomicMax(&first_count, r + 1);
        }
        if (slot < last_row) {
            atomicMax(&last_begin, r + 1);
        }
        if (block_begin + slot == block_end - 1) {
            reduced = r + 1;
        }
    }
    // The products of a thread are in one warp of slots
    atomicOr(&tails[begin / WARP_SIZE], mask << (begin % WARP_SIZE));
    __syncthreads();

    // Write the reduced products, in ROUNDS rounds. In each round the
    // threads of the block take consecutive ones.
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t r = round * REDUCE_THREADS + threadIdx.x;
        if (r < reduced) {
            out.cols[block_begin + r] = slots.cols[r];
            out.vals[block_begin + r] = slots.vals[r];
        }
    }
    const int32_t warp = block_begin / WARP_SIZE + threadIdx.x;
    if (threadIdx.x < BLOCK_WARPS && warp * WARP_SIZE < n) {
        out.masks[warp] = tails[threadIdx.x];
        out.counts[warp] = cuda::std::popcount(tails[threadIdx.x]);
    }
    if (threadIdx.x == 0) {
        out.open_first[blockIdx.x] = first_count;
        out.open_count[blockIdx.x] = first_count + reduced - last_begin;
        out.finished_count[blockIdx.x] = last_begin - first_count;
        // The entry for the end, after the last block, has no reduced
        // products
        if (blockIdx.x == gridDim.x - 1) {
            out.open_first[gridDim.x] = 0;
            out.open_count[gridDim.x] = 0;
            out.finished_count[gridDim.x] = 0;
        }
    }
}

// Where the reduced products of the thread blocks of reduce_kernel are. The
// reduced products of a block are in row order: those of its open first
// row, those of its finished rows, then those of its open last row. The
// open reduced products of all blocks, in this order, are in row order, and
// so are the finished ones.
struct Blocks {
    int32_t n_blocks;
    // One entry per thread block, and a last entry for the end: the reduced
    // products of the open first row of the block, and the numbers of open
    // and of finished reduced products before the block
    const int32_t* open_first;
    const int32_t* open_offset;
    const int32_t* finished_offset;

    // Number of open reduced products before the finished ones of block b
    __device__ int32_t open_before(int32_t b) const {
        return open_offset[b] + open_first[b];
    }

    // Slot of the open reduced product o of block b, counted from the first
    // open one of the block
    __device__ int32_t open_slot(int32_t b, int32_t o) const {
        // The ones of the last row are after the finished ones
        const int32_t finished = finished_offset[b + 1] - finished_offset[b];
        return b * BLOCK_PRODUCTS + (o < open_first[b] ? o : o + finished);
    }

    // Slot of the finished reduced product o of block b, counted from the
    // first finished one of the block
    __device__ int32_t finished_slot(int32_t b, int32_t o) const {
        return b * BLOCK_PRODUCTS + open_first[b] + o;
    }
};

// Thread i writes the number of open reduced products before row i
__global__ void open_rows_kernel(const int32_t* R, Blocks blocks, int32_t m,
                                 int32_t* open_R) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        // No row starts in the open first row of a block
        open_R[i] = blocks.open_before(R[i] / BLOCK_PRODUCTS);
    }
}

// Copies the n_open open reduced products from the slots of reduce_kernel,
// in order, in rounds: see ROUNDS
template <typename Col>
__global__ void compact_kernel(Blocks blocks, const Col* block_cols,
                               const float* block_vals, int32_t n_open,
                               Col* cols, float* vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The thread block of the reduced product of the round before
    int32_t b = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_b = __shfl_sync(0xffffffff, b, warpSize - 1);
        if (o >= n_open) {
            continue;
        }
        b = round == 0
                ? find_offset(blocks.open_offset, blocks.n_blocks, o)
                : find_offset(blocks.open_offset, blocks.n_blocks, last_b, o);
        const int32_t t = blocks.open_slot(b, o - blocks.open_offset[b]);
        cols[o] = block_cols[t];
        vals[o] = block_vals[t];
    }
}

// Copies the n_finished finished reduced products from the slots of
// reduce_kernel to C, in rounds: see ROUNDS. open_ranks are of the nonzeros
// of the open rows.
template <typename Col>
__global__ void finished_kernel(Blocks blocks, Ranks open_ranks,
                                const Col* block_cols, const float* block_vals,
                                int32_t n_finished, int32_t* crd, float* val) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The thread block of the reduced product of the round before
    int32_t b = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t f = warp_begin + round * warpSize + lane;
        const int32_t last_b = __shfl_sync(0xffffffff, b, warpSize - 1);
        if (f >= n_finished) {
            continue;
        }
        b = round == 0 ? find_offset(blocks.finished_offset, blocks.n_blocks, f)
                       : find_offset(blocks.finished_offset, blocks.n_blocks,
                                     last_b, f);
        const int32_t t =
            blocks.finished_slot(b, f - blocks.finished_offset[b]);
        // Before it in C are the finished reduced products before it, and
        // the nonzeros of the open rows before the finished rows of its
        // block
        const int32_t o = f + open_ranks.before(blocks.open_before(b));
        crd[o] = block_cols[t];
        val[o] = block_vals[t];
    }
}

// The nonzeros of C in row order are the finished reduced products and the
// nonzeros of the open rows. A nonzero of an open row comes after the
// finished reduced products before its row.
struct AfterFinished {
    const int32_t* R;
    // Of the slots of reduce_kernel
    Ranks ranks;
    const int32_t* open_R;
    int32_t m;

    // The row of the open reduced product t
    __device__ int32_t row(int32_t t) const {
        return find_offset(open_R, m, t);
    }
    __device__ int32_t row(int32_t from, int32_t t) const {
        return find_offset(open_R, m, from, t);
    }

    __device__ int32_t operator()(int32_t i, int32_t o) const {
        return o + ranks.before(R[i]) - open_R[i];
    }
};

// Thread i writes the offset of row i of C
__global__ void row_offsets_kernel(const int32_t* R, Ranks ranks,
                                   const int32_t* open_R, Ranks open_ranks,
                                   int32_t m, int32_t* pos) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        // The finished reduced products and the nonzeros of the open rows
        // before the row
        pos[i] = ranks.before(R[i]) - open_R[i] + open_ranks.before(open_R[i]);
    }
}

// Block-ESC on n products, with the sort of the thread blocks as Sort and
// the columns of the reduced products as Col. NarrowKeys, col_bits and
// key_bits are as in reduce_kernel. A sort of segments only has col_bits.
template <typename Sort, typename Col, bool NarrowKeys>
CSRMatrixOut block_esc(const CSRMatrix& A, const CSRMatrix& B, const int32_t* T,
                       int32_t n, int col_bits, int key_bits) {
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T, R.ptr);

    // Expand and reduce in each thread block
    const int32_t n_blocks = (n + BLOCK_PRODUCTS - 1) / BLOCK_PRODUCTS;
    Buffer<Col> block_cols(n);
    Buffer<float> block_vals(n);
    Buffer<uint32_t> masks(num_warps(n) + 1);
    Buffer<int32_t> offsets(num_warps(n) + 1);
    Buffer<int32_t> open_first(n_blocks + 1);
    Buffer<int32_t> open_offset(n_blocks + 1);
    Buffer<int32_t> finished_offset(n_blocks + 1);
    const Reduced<Col> out{block_cols.ptr,     block_vals.ptr, masks.ptr,
                           offsets.ptr,        open_first.ptr, open_offset.ptr,
                           finished_offset.ptr};
    if constexpr (std::is_base_of_v<SegmentSortTag, Sort>) {
        segment_reduce_kernel<Sort, Col>
            <<<n_blocks, REDUCE_THREADS, 0, DEFAULT_STREAM>>>(A, B, T, R.ptr, n,
                                                              col_bits, out);
    } else {
        reduce_kernel<Sort, Col, NarrowKeys>
            <<<n_blocks, REDUCE_THREADS, 0, DEFAULT_STREAM>>>(
                A, B, T, R.ptr, n, col_bits, key_bits, out);
    }
    CHECK_CUDA(cudaGetLastError());
    sum_counts(masks.ptr, offsets.ptr, n);
    const Ranks ranks{masks.ptr, offsets.ptr};

    // The counts of the blocks to offsets. The offset of the entry for the
    // end is the number of reduced products.
    for (int32_t* counts : {open_offset.ptr, finished_offset.ptr}) {
        run_cub([&](void* temp, size_t& bytes) {
            return cub::DeviceScan::ExclusiveSum(temp, bytes, counts,
                                                 n_blocks + 1, DEFAULT_STREAM);
        });
    }
    const int32_t n_open = read_scalar(open_offset.ptr + n_blocks);
    const int32_t n_finished = read_scalar(finished_offset.ptr + n_blocks);
    const Blocks blocks{n_blocks, open_first.ptr, open_offset.ptr,
                        finished_offset.ptr};

    // ESC on the reduced products of the open rows: the ones of row i are
    // [open_R[i], open_R[i + 1])
    Buffer<int32_t> open_R(A.m + 1);
    open_rows_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, blocks, A.m, open_R.ptr);
    CHECK_CUDA(cudaGetLastError());
    Buffer<Col> open_cols(n_open);
    Buffer<float> open_vals(n_open);
    Buffer<uint32_t> open_masks(num_warps(n_open) + 1);
    Buffer<int32_t> open_offsets(num_warps(n_open) + 1);
    const Ranks open_ranks{open_masks.ptr, open_offsets.ptr};
    int32_t open_nnz;
    if (n_open == 0) {
        sum_counts(open_masks.ptr, open_offsets.ptr, 0);
        open_nnz = 0;
    } else {
        compact_kernel<Col>
            <<<num_round_blocks(n_open), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                blocks, block_cols.ptr, block_vals.ptr, n_open, open_cols.ptr,
                open_vals.ptr);
        CHECK_CUDA(cudaGetLastError());
        sort_rows(open_cols, open_vals, n_open, A.m, open_R.ptr);
        open_nnz = count_sorted(open_R.ptr, A.m, open_cols.ptr, n_open,
                                open_masks.ptr, open_offsets.ptr);
    }

    // C: the finished reduced products and the nonzeros of the open rows
    const int32_t nnz = n_finished + open_nnz;
    Buffer<int32_t> C_crd(nnz);
    Buffer<float> C_val(nnz);
    if (n_open > 0) {
        CHECK_CUDA(
            cudaMemsetAsync(C_val.ptr, 0, nnz * sizeof(float), DEFAULT_STREAM));
        emit_kernel<Col, AfterFinished>
            <<<num_round_blocks(n_open), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                open_ranks, open_cols.ptr, open_vals.ptr, n_open,
                AfterFinished{R.ptr, ranks, open_R.ptr, A.m}, C_crd.ptr,
                C_val.ptr);
        CHECK_CUDA(cudaGetLastError());
    }
    if (n_finished > 0) {
        finished_kernel<Col>
            <<<num_round_blocks(n_finished), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                blocks, open_ranks, block_cols.ptr, block_vals.ptr, n_finished,
                C_crd.ptr, C_val.ptr);
        CHECK_CUDA(cudaGetLastError());
    }

    Buffer<int32_t> C_pos(A.m + 1);
    row_offsets_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, ranks, open_R.ptr, open_ranks, A.m, C_pos.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {C_pos.release(), C_crd.release(), C_val.release(), nnz};
}

// MergeSort or RadixSort of keys of type Key
template <bool Radix, typename Key>
using BlockSort = std::conditional_t<Radix, RadixSort<Key>, MergeSort<Key>>;

// The sort of the segments of a thread block for a SegmentSort, of columns
// of type Col
template <SegmentSort Sort, typename Col>
using SegmentsSort = std::tuple_element_t<
    static_cast<size_t>(Sort),
    std::tuple<SegmentRadixSort<Col>, SegmentFusedRadixSort<Col>,
               SegmentLookupRadixSort<Col>, SegmentMergeSort<Col>>>;

// The same, with OneRowRadixSort around it if OneRowRadix
template <SegmentSort Sort, bool OneRowRadix, typename Col>
using SegmentedSort =
    std::conditional_t<OneRowRadix,
                       OneRowRadixSort<SegmentsSort<Sort, Col>, Col>,
                       SegmentsSort<Sort, Col>>;

}  // namespace

template <bool NarrowKeys, bool Radix>
CSRMatrixOut spgemm_block_esc(const CSRMatrix& A, const CSRMatrix& B) {
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        return no_products(A.m);
    }
    // Product indices are int32_t
    if (n > INT32_MAX - BLOCK_PRODUCTS) {
        throw std::length_error("Failed to launch kernel, too many products");
    }
    // A key has the bits of an offset in a thread block and of a column.
    // The columns are below B.n, and without NarrowKeys only known to be
    // an int32_t.
    const int col_bits = index_bits(NarrowKeys ? B.n : INT32_MAX);
    const int key_bits = index_bits(BLOCK_PRODUCTS) + col_bits;
    if (NarrowKeys && fits_uint16(B.n)) {
        return block_esc<BlockSort<Radix, uint32_t>, uint16_t, NarrowKeys>(
            A, B, T.ptr, n, col_bits, key_bits);
    }
    if (key_bits <= 32) {
        return block_esc<BlockSort<Radix, uint32_t>, int32_t, NarrowKeys>(
            A, B, T.ptr, n, col_bits, key_bits);
    }
    return block_esc<BlockSort<Radix, uint64_t>, int32_t, NarrowKeys>(
        A, B, T.ptr, n, col_bits, key_bits);
}

template <SegmentSort Sort, bool OneRowRadix>
CSRMatrixOut spgemm_block_esc_segmented(const CSRMatrix& A,
                                        const CSRMatrix& B) {
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        return no_products(A.m);
    }
    // Product indices are int32_t
    if (n > INT32_MAX - BLOCK_PRODUCTS) {
        throw std::length_error("Failed to launch kernel, too many products");
    }
    const int col_bits = index_bits(B.n);
    if (fits_uint16(B.n)) {
        return block_esc<SegmentedSort<Sort, OneRowRadix, uint16_t>, uint16_t,
                         true>(A, B, T.ptr, n, col_bits, col_bits);
    }
    return block_esc<SegmentedSort<Sort, OneRowRadix, int32_t>, int32_t, true>(
        A, B, T.ptr, n, col_bits, col_bits);
}

template CSRMatrixOut spgemm_block_esc<true, true>(const CSRMatrix&,
                                                   const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc<false, true>(const CSRMatrix&,
                                                    const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc<true, false>(const CSRMatrix&,
                                                    const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc<false, false>(const CSRMatrix&,
                                                     const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc_segmented<SegmentSort::Radix, false>(
    const CSRMatrix&, const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc_segmented<SegmentSort::Radix, true>(
    const CSRMatrix&, const CSRMatrix&);
template CSRMatrixOut
spgemm_block_esc_segmented<SegmentSort::RadixFused, false>(const CSRMatrix&,
                                                           const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc_segmented<SegmentSort::RadixFused, true>(
    const CSRMatrix&, const CSRMatrix&);
template CSRMatrixOut
spgemm_block_esc_segmented<SegmentSort::RadixLookup, false>(const CSRMatrix&,
                                                            const CSRMatrix&);
template CSRMatrixOut
spgemm_block_esc_segmented<SegmentSort::RadixLookup, true>(const CSRMatrix&,
                                                           const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc_segmented<SegmentSort::Merge, false>(
    const CSRMatrix&, const CSRMatrix&);
template CSRMatrixOut spgemm_block_esc_segmented<SegmentSort::Merge, true>(
    const CSRMatrix&, const CSRMatrix&);
