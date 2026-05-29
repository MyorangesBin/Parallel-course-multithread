#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <pthread.h>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include "hnswlib/hnswlib/hnswlib.h"

// [核心数据] 保存结果与各类索引结构。
struct SearchResult {
    float recall;
    int64_t latency;
};

struct PQIndex {
    size_t m = 8;
    size_t subdim = 0;
    size_t ks = 16;
    std::vector<float> codebooks;
    std::vector<uint8_t> codes;
};

struct IVFIndex {
    size_t nlist = 0;
    std::vector<float> centroids;
    std::vector<uint32_t> assignments;
    std::vector<std::vector<uint32_t>> lists;
};

struct HNSWIndex {
    std::unique_ptr<hnswlib::InnerProductSpace> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> graph;
    size_t ef_search = 64;
};

template<typename T>
T* LoadData(const std::string& data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path, std::ios::in | std::ios::binary);
    if (!fin) {
        throw std::runtime_error("failed to open " + data_path);
    }
    fin.read(reinterpret_cast<char*>(&n), 4);
    fin.read(reinterpret_cast<char*>(&d), 4);
    T* data = new T[n * d];
    fin.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n * d * sizeof(T)));
    if (!fin) {
        delete[] data;
        throw std::runtime_error("failed to read " + data_path);
    }

    std::cerr << "load data " << data_path << "\n";
    std::cerr << "dimension: " << d << "  number:" << n
              << "  size_per_element:" << sizeof(T) << "\n";
    return data;
}

// [距离核函数] 优先使用 SIMD，不支持时退回标量实现。
static inline float dot_scalar(const float* a, const float* b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline float l2_scalar(const float* a, const float* b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

#if defined(__AVX2__)
static inline float hsum_avx(__m256 v) {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static inline float hsum_neon(float32x4_t v) {
    float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    pair = vpadd_f32(pair, pair);
    return vget_lane_f32(pair, 0);
}
#endif

static inline float dot_simd(const float* a, const float* b, size_t dim) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    float sum = hsum_avx(acc);
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = hsum_neon(acc);
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    return dot_scalar(a, b, dim);
#endif
}

static inline float l2_simd(const float* a, const float* b, size_t dim) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    float sum = hsum_avx(acc);
    for (; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float32x4_t diff = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc = vmlaq_f32(acc, diff, diff);
    }
    float sum = hsum_neon(acc);
    for (; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
#else
    return l2_scalar(a, b, dim);
#endif
}

// [Top-k 工具] 各线程维护局部堆，join 后统一合并。
static inline void keep_topk(std::priority_queue<std::pair<float, uint32_t>>& heap,
                             size_t k,
                             float distance,
                             uint32_t id) {
    if (heap.size() < k) {
        heap.emplace(distance, id);
    } else if (distance < heap.top().first) {
        heap.pop();
        heap.emplace(distance, id);
    }
}

static void merge_heap(std::priority_queue<std::pair<float, uint32_t>>& dst,
                       std::priority_queue<std::pair<float, uint32_t>>& src,
                       size_t k) {
    while (!src.empty()) {
        keep_topk(dst, k, src.top().first, src.top().second);
        src.pop();
    }
}

static int thread_count_for(size_t work_items, int requested) {
    if (work_items == 0) {
        return 0;
    }
    requested = std::max(1, requested);
    return static_cast<int>(std::min<size_t>(static_cast<size_t>(requested), work_items));
}

// [Flat 搜索] 按 base 行区间切分给多个线程扫描。
struct FlatTask {
    const float* base;
    const float* query;
    size_t vecdim;
    size_t begin;
    size_t end;
    size_t k;
    std::priority_queue<std::pair<float, uint32_t>> heap;
};

static void* flat_worker(void* arg) {
    FlatTask* task = static_cast<FlatTask*>(arg);
    for (size_t i = task->begin; i < task->end; ++i) {
        const float score = dot_simd(task->base + i * task->vecdim, task->query, task->vecdim);
        keep_topk(task->heap, task->k, 1.0f - score, static_cast<uint32_t>(i));
    }
    return nullptr;
}

std::priority_queue<std::pair<float, uint32_t>> flat_search_pthread(const float* base,
                                                                    const float* query,
                                                                    size_t base_number,
                                                                    size_t vecdim,
                                                                    size_t k,
                                                                    int num_threads) {
    k = std::min(k, base_number);
    const int workers = thread_count_for(base_number, num_threads);
    std::vector<pthread_t> handles(workers);
    std::vector<FlatTask> tasks(workers);

    for (int t = 0; t < workers; ++t) {
        const size_t begin = base_number * static_cast<size_t>(t) / workers;
        const size_t end = base_number * static_cast<size_t>(t + 1) / workers;
        tasks[t] = {base, query, vecdim, begin, end, k, {}};
        pthread_create(&handles[t], nullptr, flat_worker, &tasks[t]);
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
        merge_heap(result, tasks[t].heap, k);
    }
    return result;
}

// [IVF 建索引] 训练粗聚类中心并生成倒排表。
static size_t nearest_l2(const float* x, const float* centroids, size_t count, size_t dim) {
    size_t best = 0;
    float best_dis = std::numeric_limits<float>::max();
    for (size_t c = 0; c < count; ++c) {
        const float dis = l2_simd(x, centroids + c * dim, dim);
        if (dis < best_dis) {
            best_dis = dis;
            best = c;
        }
    }
    return best;
}

struct AssignFullTask {
    const float* base;
    const float* centroids;
    size_t vecdim;
    size_t centroid_count;
    size_t begin;
    size_t end;
    uint32_t* assignments;
};

static void* assign_full_worker(void* arg) {
    AssignFullTask* task = static_cast<AssignFullTask*>(arg);
    for (size_t i = task->begin; i < task->end; ++i) {
        task->assignments[i] = static_cast<uint32_t>(
            nearest_l2(task->base + i * task->vecdim, task->centroids, task->centroid_count, task->vecdim));
    }
    return nullptr;
}

static void assign_full_pthread(const float* base,
                                const float* centroids,
                                size_t base_number,
                                size_t vecdim,
                                size_t centroid_count,
                                int num_threads,
                                std::vector<uint32_t>& assignments) {
    assignments.assign(base_number, 0);
    const int workers = thread_count_for(base_number, num_threads);
    std::vector<pthread_t> handles(workers);
    std::vector<AssignFullTask> tasks(workers);
    for (int t = 0; t < workers; ++t) {
        const size_t begin = base_number * static_cast<size_t>(t) / workers;
        const size_t end = base_number * static_cast<size_t>(t + 1) / workers;
        tasks[t] = {base, centroids, vecdim, centroid_count, begin, end, assignments.data()};
        pthread_create(&handles[t], nullptr, assign_full_worker, &tasks[t]);
    }
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
    }
}

IVFIndex build_ivf_index(const float* base,
                         size_t base_number,
                         size_t vecdim,
                         size_t nlist,
                         int num_threads,
                         int iterations = 6) {
    if (base_number == 0 || vecdim == 0) {
        throw std::runtime_error("empty base data");
    }
    nlist = std::max<size_t>(1, std::min(nlist, base_number));
    IVFIndex index;
    index.nlist = nlist;
    index.centroids.assign(nlist * vecdim, 0.0f);
    index.assignments.assign(base_number, 0);
    index.lists.assign(nlist, {});

    for (size_t c = 0; c < nlist; ++c) {
        const float* sample = base + ((c * 9973) % base_number) * vecdim;
        std::copy(sample, sample + vecdim, index.centroids.data() + c * vecdim);
    }

    for (int iter = 0; iter < iterations; ++iter) {
        assign_full_pthread(base, index.centroids.data(), base_number, vecdim, nlist, num_threads, index.assignments);
        std::vector<float> next(nlist * vecdim, 0.0f);
        std::vector<size_t> counts(nlist, 0);
        for (size_t i = 0; i < base_number; ++i) {
            const size_t cid = index.assignments[i];
            ++counts[cid];
            const float* src = base + i * vecdim;
            float* dst = next.data() + cid * vecdim;
            for (size_t j = 0; j < vecdim; ++j) {
                dst[j] += src[j];
            }
        }
        for (size_t c = 0; c < nlist; ++c) {
            float* dst = next.data() + c * vecdim;
            if (counts[c] == 0) {
                const float* old = index.centroids.data() + c * vecdim;
                std::copy(old, old + vecdim, dst);
            } else {
                const float inv = 1.0f / static_cast<float>(counts[c]);
                for (size_t j = 0; j < vecdim; ++j) {
                    dst[j] *= inv;
                }
            }
        }
        index.centroids.swap(next);
    }

    assign_full_pthread(base, index.centroids.data(), base_number, vecdim, nlist, num_threads, index.assignments);
    for (size_t i = 0; i < base_number; ++i) {
        index.lists[index.assignments[i]].push_back(static_cast<uint32_t>(i));
    }
    return index;
}

// [IVF 搜索] 探测若干倒排桶，并行精确扫描候选向量。
static std::vector<uint32_t> select_ivf_candidates(const IVFIndex& ivf, const float* query, size_t vecdim, size_t nprobe) {
    nprobe = std::max<size_t>(1, std::min(nprobe, ivf.nlist));
    std::priority_queue<std::pair<float, uint32_t>> probes;
    for (size_t c = 0; c < ivf.nlist; ++c) {
        keep_topk(probes, nprobe, l2_simd(query, ivf.centroids.data() + c * vecdim, vecdim), static_cast<uint32_t>(c));
    }

    std::vector<uint32_t> candidates;
    while (!probes.empty()) {
        const uint32_t list_id = probes.top().second;
        probes.pop();
        const auto& list = ivf.lists[list_id];
        candidates.insert(candidates.end(), list.begin(), list.end());
    }
    return candidates;
}

struct IdFlatTask {
    const float* base;
    const float* query;
    const uint32_t* ids;
    size_t vecdim;
    size_t begin;
    size_t end;
    size_t k;
    std::priority_queue<std::pair<float, uint32_t>> heap;
};

static void* id_flat_worker(void* arg) {
    IdFlatTask* task = static_cast<IdFlatTask*>(arg);
    for (size_t pos = task->begin; pos < task->end; ++pos) {
        const uint32_t id = task->ids[pos];
        const float score = dot_simd(task->base + static_cast<size_t>(id) * task->vecdim, task->query, task->vecdim);
        keep_topk(task->heap, task->k, 1.0f - score, id);
    }
    return nullptr;
}

std::priority_queue<std::pair<float, uint32_t>> ivf_search_pthread(const float* base,
                                                                   const IVFIndex& ivf,
                                                                   const float* query,
                                                                   size_t base_number,
                                                                   size_t vecdim,
                                                                   size_t k,
                                                                   size_t nprobe,
                                                                   int num_threads) {
    (void)base_number;
    std::vector<uint32_t> candidates = select_ivf_candidates(ivf, query, vecdim, nprobe);
    k = std::min(k, candidates.size());
    const int workers = thread_count_for(candidates.size(), num_threads);
    std::vector<pthread_t> handles(workers);
    std::vector<IdFlatTask> tasks(workers);
    for (int t = 0; t < workers; ++t) {
        const size_t begin = candidates.size() * static_cast<size_t>(t) / workers;
        const size_t end = candidates.size() * static_cast<size_t>(t + 1) / workers;
        tasks[t] = {base, query, candidates.data(), vecdim, begin, end, k, {}};
        pthread_create(&handles[t], nullptr, id_flat_worker, &tasks[t]);
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
        merge_heap(result, tasks[t].heap, k);
    }
    return result;
}

// [PQ 建索引] 训练子空间码本并编码 base 向量。
struct AssignPQTask {
    const float* base;
    const float* centroids;
    size_t vecdim;
    size_t part;
    size_t subdim;
    size_t ks;
    size_t begin;
    size_t end;
    uint8_t* codes;
    size_t m;
};

static void* assign_pq_worker(void* arg) {
    AssignPQTask* task = static_cast<AssignPQTask*>(arg);
    const size_t offset = task->part * task->subdim;
    for (size_t i = task->begin; i < task->end; ++i) {
        const float* x = task->base + i * task->vecdim + offset;
        task->codes[i * task->m + task->part] = static_cast<uint8_t>(
            nearest_l2(x, task->centroids, task->ks, task->subdim));
    }
    return nullptr;
}

static void assign_pq_part_pthread(const float* base,
                                   const float* centroids,
                                   size_t base_number,
                                   size_t vecdim,
                                   size_t part,
                                   size_t subdim,
                                   size_t ks,
                                   size_t m,
                                   int num_threads,
                                   std::vector<uint8_t>& codes) {
    const int workers = thread_count_for(base_number, num_threads);
    std::vector<pthread_t> handles(workers);
    std::vector<AssignPQTask> tasks(workers);
    for (int t = 0; t < workers; ++t) {
        const size_t begin = base_number * static_cast<size_t>(t) / workers;
        const size_t end = base_number * static_cast<size_t>(t + 1) / workers;
        tasks[t] = {base, centroids, vecdim, part, subdim, ks, begin, end, codes.data(), m};
        pthread_create(&handles[t], nullptr, assign_pq_worker, &tasks[t]);
    }
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
    }
}

PQIndex build_pq_index(const float* base,
                       size_t base_number,
                       size_t vecdim,
                       size_t requested_m,
                       size_t requested_ks,
                       int num_threads,
                       int iterations = 4) {
    if (base_number == 0 || vecdim == 0) {
        throw std::runtime_error("empty base data");
    }
    PQIndex index;
    index.m = std::max<size_t>(1, requested_m);
    while (vecdim % index.m != 0 && index.m > 1) {
        --index.m;
    }
    index.subdim = vecdim / index.m;
    index.ks = std::max<size_t>(1, std::min(requested_ks, base_number));
    index.codebooks.assign(index.m * index.ks * index.subdim, 0.0f);
    index.codes.assign(base_number * index.m, 0);

    for (size_t part = 0; part < index.m; ++part) {
        float* cb = index.codebooks.data() + part * index.ks * index.subdim;
        const size_t offset = part * index.subdim;
        for (size_t c = 0; c < index.ks; ++c) {
            const float* sample = base + ((c * 9973) % base_number) * vecdim + offset;
            std::copy(sample, sample + index.subdim, cb + c * index.subdim);
        }

        for (int iter = 0; iter < iterations; ++iter) {
            assign_pq_part_pthread(base, cb, base_number, vecdim, part, index.subdim,
                                   index.ks, index.m, num_threads, index.codes);
            std::vector<float> next(index.ks * index.subdim, 0.0f);
            std::vector<size_t> counts(index.ks, 0);
            for (size_t i = 0; i < base_number; ++i) {
                const size_t cid = index.codes[i * index.m + part];
                ++counts[cid];
                const float* src = base + i * vecdim + offset;
                float* dst = next.data() + cid * index.subdim;
                for (size_t j = 0; j < index.subdim; ++j) {
                    dst[j] += src[j];
                }
            }
            for (size_t c = 0; c < index.ks; ++c) {
                float* dst = next.data() + c * index.subdim;
                if (counts[c] == 0) {
                    std::copy(cb + c * index.subdim, cb + (c + 1) * index.subdim, dst);
                } else {
                    const float inv = 1.0f / static_cast<float>(counts[c]);
                    for (size_t j = 0; j < index.subdim; ++j) {
                        dst[j] *= inv;
                    }
                }
            }
            std::copy(next.begin(), next.end(), cb);
        }
        assign_pq_part_pthread(base, cb, base_number, vecdim, part, index.subdim,
                               index.ks, index.m, num_threads, index.codes);
    }
    return index;
}

// [PQ 搜索] 构建 query LUT，扫描 PQ code，再对 top_p 精排。
static std::vector<float> build_pq_lut(const PQIndex& pq, const float* query) {
    std::vector<float> lut(pq.m * pq.ks, 0.0f);
    for (size_t part = 0; part < pq.m; ++part) {
        const float* cb = pq.codebooks.data() + part * pq.ks * pq.subdim;
        const float* qsub = query + part * pq.subdim;
        for (size_t c = 0; c < pq.ks; ++c) {
            lut[part * pq.ks + c] = dot_simd(qsub, cb + c * pq.subdim, pq.subdim);
        }
    }
    return lut;
}

struct PQScanTask {
    const PQIndex* pq;
    const float* lut;
    const uint32_t* candidate_ids;
    size_t begin;
    size_t end;
    size_t top_p;
    std::priority_queue<std::pair<float, uint32_t>> heap;
};

static void* pq_scan_worker(void* arg) {
    PQScanTask* task = static_cast<PQScanTask*>(arg);
    const PQIndex& pq = *task->pq;
    for (size_t pos = task->begin; pos < task->end; ++pos) {
        const uint32_t id = task->candidate_ids ? task->candidate_ids[pos] : static_cast<uint32_t>(pos);
        const uint8_t* code = pq.codes.data() + static_cast<size_t>(id) * pq.m;
        float approx = 0.0f;
        for (size_t part = 0; part < pq.m; ++part) {
            approx += task->lut[part * pq.ks + code[part]];
        }
        keep_topk(task->heap, task->top_p, 1.0f - approx, id);
    }
    return nullptr;
}

static std::priority_queue<std::pair<float, uint32_t>> exact_rerank(const float* base,
                                                                    const float* query,
                                                                    size_t vecdim,
                                                                    size_t k,
                                                                    std::priority_queue<std::pair<float, uint32_t>>& candidates) {
    std::priority_queue<std::pair<float, uint32_t>> result;
    while (!candidates.empty()) {
        const uint32_t id = candidates.top().second;
        candidates.pop();
        const float exact = dot_simd(base + static_cast<size_t>(id) * vecdim, query, vecdim);
        keep_topk(result, k, 1.0f - exact, id);
    }
    return result;
}

static std::priority_queue<std::pair<float, uint32_t>> pq_scan_and_rerank(const float* base,
                                                                          const PQIndex& pq,
                                                                          const float* query,
                                                                          const uint32_t* candidate_ids,
                                                                          size_t candidate_count,
                                                                          size_t vecdim,
                                                                          size_t k,
                                                                          size_t top_p,
                                                                          int num_threads) {
    top_p = std::max(k, std::min(top_p, candidate_count));
    std::vector<float> lut = build_pq_lut(pq, query);
    const int workers = thread_count_for(candidate_count, num_threads);
    std::vector<pthread_t> handles(workers);
    std::vector<PQScanTask> tasks(workers);
    for (int t = 0; t < workers; ++t) {
        const size_t begin = candidate_count * static_cast<size_t>(t) / workers;
        const size_t end = candidate_count * static_cast<size_t>(t + 1) / workers;
        tasks[t] = {&pq, lut.data(), candidate_ids, begin, end, top_p, {}};
        pthread_create(&handles[t], nullptr, pq_scan_worker, &tasks[t]);
    }

    std::priority_queue<std::pair<float, uint32_t>> candidates;
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
        merge_heap(candidates, tasks[t].heap, top_p);
    }
    return exact_rerank(base, query, vecdim, k, candidates);
}

std::priority_queue<std::pair<float, uint32_t>> pq_search_pthread(const float* base,
                                                                  const PQIndex& pq,
                                                                  const float* query,
                                                                  size_t base_number,
                                                                  size_t vecdim,
                                                                  size_t k,
                                                                  size_t top_p,
                                                                  int num_threads) {
    return pq_scan_and_rerank(base, pq, query, nullptr, base_number, vecdim, k, top_p, num_threads);
}

std::priority_queue<std::pair<float, uint32_t>> ivf_pq_search_pthread(const float* base,
                                                                      const IVFIndex& ivf,
                                                                      const PQIndex& pq,
                                                                      const float* query,
                                                                      size_t base_number,
                                                                      size_t vecdim,
                                                                      size_t k,
                                                                      size_t nprobe,
                                                                      size_t top_p,
                                                                      int num_threads) {
    (void)base_number;
    std::vector<uint32_t> candidates = select_ivf_candidates(ivf, query, vecdim, nprobe);
    return pq_scan_and_rerank(base, pq, query, candidates.data(), candidates.size(), vecdim, k, top_p, num_threads);
}

// [HNSW 建索引] 使用 hnswlib 建图，按区间并行 addPoint。
struct HNSWBuildTask {
    hnswlib::HierarchicalNSW<float>* graph;
    const float* base;
    size_t vecdim;
    size_t begin;
    size_t end;
};

static void* hnsw_build_worker(void* arg) {
    HNSWBuildTask* task = static_cast<HNSWBuildTask*>(arg);
    for (size_t i = task->begin; i < task->end; ++i) {
        task->graph->addPoint(task->base + i * task->vecdim, static_cast<hnswlib::labeltype>(i));
    }
    return nullptr;
}

HNSWIndex build_hnsw_index(const float* base,
                           size_t base_number,
                           size_t vecdim,
                           size_t m,
                           size_t ef_construction,
                           size_t ef_search,
                           int num_threads) {
    HNSWIndex index;
    index.space.reset(new hnswlib::InnerProductSpace(vecdim));
    index.graph.reset(new hnswlib::HierarchicalNSW<float>(
        index.space.get(), base_number, m, ef_construction));
    index.ef_search = std::max<size_t>(ef_search, 10);
    index.graph->setEf(index.ef_search);

    const int workers = thread_count_for(base_number, num_threads);
    std::vector<pthread_t> handles(workers);
    std::vector<HNSWBuildTask> tasks(workers);
    for (int t = 0; t < workers; ++t) {
        const size_t begin = base_number * static_cast<size_t>(t) / workers;
        const size_t end = base_number * static_cast<size_t>(t + 1) / workers;
        tasks[t] = {index.graph.get(), base, vecdim, begin, end};
        pthread_create(&handles[t], nullptr, hnsw_build_worker, &tasks[t]);
    }
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
    }
    return index;
}

// [HNSW 搜索] 多起点并行执行底层图搜索，然后合并结果。
static bool add_unique_entry(std::vector<hnswlib::tableint>& entries,
                             hnswlib::tableint id,
                             size_t count,
                             size_t target) {
    if (entries.size() >= target || id >= count) {
        return false;
    }
    if (std::find(entries.begin(), entries.end(), id) != entries.end()) {
        return false;
    }
    entries.push_back(id);
    return true;
}

static std::vector<hnswlib::tableint> select_hnsw_entry_points(const HNSWIndex& hnsw, int num_threads) {
    const size_t count = hnsw.graph->getCurrentElementCount();
    const size_t target = static_cast<size_t>(thread_count_for(count, num_threads));
    std::vector<hnswlib::tableint> entries;
    entries.reserve(target);
    if (count == 0 || target == 0) {
        return entries;
    }

    add_unique_entry(entries, hnsw.graph->enterpoint_node_, count, target);
    for (int level = hnsw.graph->maxlevel_; level > 0 && entries.size() < target; --level) {
        for (size_t id = 0; id < count && entries.size() < target; ++id) {
            if (hnsw.graph->element_levels_[id] >= level) {
                add_unique_entry(entries, static_cast<hnswlib::tableint>(id), count, target);
            }
        }
    }

    const size_t stride = std::max<size_t>(1, count / target);
    for (size_t id = 0; id < count && entries.size() < target; id += stride) {
        add_unique_entry(entries, static_cast<hnswlib::tableint>(id), count, target);
    }
    for (size_t id = 0; id < count && entries.size() < target; ++id) {
        add_unique_entry(entries, static_cast<hnswlib::tableint>(id), count, target);
    }
    return entries;
}

struct HNSWSearchTask {
    const HNSWIndex* hnsw;
    const float* query;
    hnswlib::tableint entry;
    size_t k;
    size_t ef;
    std::priority_queue<std::pair<float, uint32_t>> heap;
};

static void* hnsw_search_worker(void* arg) {
    HNSWSearchTask* task = static_cast<HNSWSearchTask*>(arg);
    auto candidates = task->hnsw->graph->searchBaseLayerST<true>(task->entry, task->query, task->ef);
    while (!candidates.empty()) {
        const auto item = candidates.top();
        candidates.pop();
        const auto label = task->hnsw->graph->getExternalLabel(item.second);
        keep_topk(task->heap, task->k, item.first, static_cast<uint32_t>(label));
    }
    return nullptr;
}

std::priority_queue<std::pair<float, uint32_t>> hnsw_search_pthread(const HNSWIndex& hnsw,
                                                                    const float* query,
                                                                    size_t k,
                                                                    int num_threads) {
    std::vector<hnswlib::tableint> entries = select_hnsw_entry_points(hnsw, num_threads);
    const int workers = static_cast<int>(entries.size());
    std::vector<pthread_t> handles(workers);
    std::vector<HNSWSearchTask> tasks(workers);
    const size_t ef_per_thread = std::max(k, hnsw.ef_search);
    for (int t = 0; t < workers; ++t) {
        tasks[t] = {&hnsw, query, entries[t], k, ef_per_thread, {}};
        pthread_create(&handles[t], nullptr, hnsw_search_worker, &tasks[t]);
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    std::set<uint32_t> seen;
    for (int t = 0; t < workers; ++t) {
        pthread_join(handles[t], nullptr);
        while (!tasks[t].heap.empty()) {
            const auto item = tasks[t].heap.top();
            tasks[t].heap.pop();
            if (seen.insert(item.second).second) {
                keep_topk(result, k, item.first, item.second);
            }
        }
    }
    return result;
}

// [评估] 将返回 id 与 ground truth 的 top-k 结果比较。
static float recall_at_k(std::priority_queue<std::pair<float, uint32_t>> result,
                         const int* gt,
                         size_t gt_stride,
                         size_t query_id,
                         size_t k) {
    std::set<uint32_t> truth;
    for (size_t j = 0; j < k; ++j) {
        truth.insert(static_cast<uint32_t>(gt[query_id * gt_stride + j]));
    }
    size_t hit = 0;
    while (!result.empty()) {
        if (truth.find(result.top().second) != truth.end()) {
            ++hit;
        }
        result.pop();
    }
    return static_cast<float>(hit) / static_cast<float>(k);
}

#ifndef ANN_PTHREAD_NO_MAIN
// [实验入口] 固定脚本接口：一次运行输出所有方法的对比表。
int main(int argc, char** argv) {
    try {
        (void)argc;
        (void)argv;
        size_t test_number = 0;
        size_t base_number = 0;
        size_t gt_dim = 0;
        size_t vecdim = 0;

        std::string data_path = "/anndata/";
        size_t top_p = 1024;
        int num_threads = 8;
        size_t nlist = 256;
        size_t nprobe = 16;
        size_t pq_m = 8;
        size_t pq_ks = 64;
        size_t hnsw_m = 16;
        size_t hnsw_ef_construction = 200;
        size_t hnsw_ef_search = 96;

        float* test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
        int* test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, gt_dim);
        float* base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
        test_number = std::min(test_number, static_cast<size_t>(2000));

        const size_t k = 10;

        PQIndex pq;
        IVFIndex ivf;
        HNSWIndex hnsw;
        pq = build_pq_index(base, base_number, vecdim, pq_m, pq_ks, num_threads);
        ivf = build_ivf_index(base, base_number, vecdim, nlist, num_threads);
        hnsw = build_hnsw_index(base, base_number, vecdim, hnsw_m,
                                hnsw_ef_construction, hnsw_ef_search, num_threads);

        std::vector<std::string> methods;
        methods.push_back("flat");
        methods.push_back("pq");
        methods.push_back("ivf");
        methods.push_back("ivf_pq");
        methods.push_back("hnsw");

        std::cout << "method average_recall average_latency_us\n";
        for (size_t mi = 0; mi < methods.size(); ++mi) {
            const std::string& method = methods[mi];
            std::vector<SearchResult> results(test_number);
            for (size_t i = 0; i < test_number; ++i) {
                const float* query = test_query + i * vecdim;
                auto begin = std::chrono::steady_clock::now();
                std::priority_queue<std::pair<float, uint32_t>> res;
                if (method == "flat") {
                    res = flat_search_pthread(base, query, base_number, vecdim, k, num_threads);
                } else if (method == "pq") {
                    res = pq_search_pthread(base, pq, query, base_number, vecdim, k, top_p, num_threads);
                } else if (method == "ivf") {
                    res = ivf_search_pthread(base, ivf, query, base_number, vecdim, k, nprobe, num_threads);
                } else if (method == "ivf_pq") {
                    res = ivf_pq_search_pthread(base, ivf, pq, query, base_number, vecdim, k,
                                                nprobe, top_p, num_threads);
                } else if (method == "hnsw") {
                    res = hnsw_search_pthread(hnsw, query, k, num_threads);
                } else {
                    throw std::runtime_error("unknown method: " + method + " (use flat|pq|ivf|ivf_pq|hnsw)");
                }
                auto end = std::chrono::steady_clock::now();
                const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
                results[i] = {recall_at_k(res, test_gt, gt_dim, i, k), us};
            }

            float avg_recall = 0.0f;
            double avg_latency = 0.0;
            for (size_t i = 0; i < results.size(); ++i) {
                avg_recall += results[i].recall;
                avg_latency += static_cast<double>(results[i].latency);
            }
            avg_recall /= static_cast<float>(test_number);
            avg_latency /= static_cast<double>(test_number);
            std::cout << method << " " << avg_recall << " " << avg_latency << "\n";
        }

        delete[] test_query;
        delete[] test_gt;
        delete[] base;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
#endif
