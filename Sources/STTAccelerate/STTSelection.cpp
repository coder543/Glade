#include "STTAccelerate.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// Match the public PyTorch CPU top-k strategy used by the independent oracle
// (ATen/native/TopKImpl.h). A stable full sort chooses different copies of tied
// frames and can change their subsequent positional order in the speaker cache.
void stt_topk_indices(const float *values, int32_t count, int32_t k, int32_t *indices) {
    if (k <= 0 || k > count) return;
    using Entry = std::pair<float, int64_t>;
    std::vector<Entry> entries(count);
    for (int32_t i = 0; i < count; ++i) entries[i] = {values[i], i};
    auto compare = [](const Entry &a, const Entry &b) {
        return (std::isnan(a.first) && !std::isnan(b.first)) || a.first > b.first;
    };
    if (int64_t(k) * 64 <= count) {
        std::partial_sort(entries.begin(), entries.begin() + k, entries.end(), compare);
    } else {
        std::nth_element(entries.begin(), entries.begin() + k - 1, entries.end(), compare);
    }
    for (int32_t i = 0; i < k; ++i) indices[i] = int32_t(entries[i].second);
}
