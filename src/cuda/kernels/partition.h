#pragma once

#include <cstdint>

// Entry e of crd (count entries) selects the segment
// [pos[crd[e]], pos[crd[e] + 1]). Fills T (count + 1 entries) with the offset
// of each selected segment in the concatenation of the selected segments.
// Returns the total length n, which is also T[count].
int32_t partition(const int32_t* pos, const int32_t* crd, int32_t count,
                  int32_t* T);
