#pragma once

#include <cstdint>
#include <cuda/std/algorithm>

// Entry e of crd (count entries) selects the segment
// [pos[crd[e]], pos[crd[e] + 1]). Fills T (count + 1 entries) with the offset
// of each selected segment in the concatenation of the selected segments.
// Returns the total length n, which is also T[count].
int32_t partition(const int32_t* pos, const int32_t* crd, int32_t count,
                  int32_t* T);

// The last of `count` sorted offsets that is at most t: the segment of
// element t of the concatenation
__device__ inline int32_t find_offset(const int32_t* offsets, int32_t count,
                                      int32_t t) {
    return cuda::std::upper_bound(offsets, offsets + count, t) - offsets - 1;
}

// The same, searched from offset `from`, which must be at most t. The steps
// grow with the distance to the result, not with count.
__device__ inline int32_t find_offset(const int32_t* offsets, int32_t count,
                                      int32_t from, int32_t t) {
    // Double the step until it is past the result
    int32_t step = 1;
    while (step < count - from && offsets[from + step] <= t) {
        step *= 2;
    }
    const int32_t end = step < count - from ? from + step : count;
    return find_offset(offsets + from + step / 2, end - from - step / 2, t) +
           from + step / 2;
}
