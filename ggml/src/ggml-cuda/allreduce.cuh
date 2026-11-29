#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// Pascal Monolithic Multi-GPU CUDA Graph AllReduce helpers:
// Allow an entire N-GPU decode/verify pass (all subgraphs + all AllReduces) to be
// captured into one cudaGraphExec_t per GPU using device-side epoch tokens and a
// dedicated 4-slot graph_arrival ring, cutting 256-516 host launches/tok down to N!
bool ggml_cuda_ar_pascal_graph_supported(const ggml_cuda_ar_pipeline * pipeline);
bool ggml_cuda_ar_pascal_graph_tensor_ok(const ggml_cuda_ar_pipeline * pipeline, const ggml_tensor * tensor);
void ggml_cuda_ar_pascal_graph_begin_rank(ggml_cuda_ar_pipeline * pipeline, int rank, cudaStream_t stream);
bool ggml_cuda_ar_pascal_graph_step_rank(
    ggml_cuda_ar_pipeline * pipeline,
    int                     rank,
    int                     step_idx,
    cudaStream_t            stream,
    ggml_tensor           * tensor);

