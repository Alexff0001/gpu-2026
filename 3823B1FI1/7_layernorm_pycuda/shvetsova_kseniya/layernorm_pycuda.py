import atexit
import time
import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


_KERNEL_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 256;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

}


// Cached LayerNorm: input row is stored in shared memory.
extern "C" __global__ void layernorm_cached_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    const size_t row_offset = static_cast<size_t>(row) * row_size;

    const float* row_in = input + row_offset;
    float* row_out = output + row_offset;

    extern __shared__ float smem[];

    float* warp_buf = smem;

    // Two arrays of NUM_WARPS elements:
    // warp sums and warp squared sums.
    // The row buffer starts AFTER both arrays.
    float* row_buf = smem + 2 * NUM_WARPS;

    const bool vec_ok =
        ((row_size & 3) == 0) &&
        is_aligned_16(row_in) &&
        is_aligned_16(row_out) &&
        is_aligned_16(gamma) &&
        is_aligned_16(beta) &&
        is_aligned_16(row_buf);

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Load and cache input.
    if (vec_ok) {
        const int vec_count = row_size >> 2;

        const auto* in_vec =
            reinterpret_cast<const float4*>(row_in);

        auto* buf_vec =
            reinterpret_cast<float4*>(row_buf);

        #pragma unroll 4
        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 v = in_vec[i];

            buf_vec[i] = v;

            sum += (v.x + v.y) + (v.z + v.w);

            sum_sq +=
                v.x * v.x +
                v.y * v.y +
                v.z * v.z +
                v.w * v.w;
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float v = __ldg(row_in + i);

            row_buf[i] = v;

            sum += v;
            sum_sq += v * v;
        }
    }

    // First-stage warp reductions.
    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    if (lane == 0) {
        warp_buf[warp_id] = sum;
        warp_buf[NUM_WARPS + warp_id] = sum_sq;
    }

    __syncthreads();

    // Second-stage block reductions.
    if (warp_id == 0) {
        float total_sum =
            (lane < NUM_WARPS) ? warp_buf[lane] : 0.0f;

        float total_sum_sq =
            (lane < NUM_WARPS)
                ? warp_buf[NUM_WARPS + lane]
                : 0.0f;

        total_sum = warp_reduce_sum(total_sum);
        total_sum_sq = warp_reduce_sum(total_sum_sq);

        if (lane == 0) {
            const float inv_n = 1.0f / static_cast<float>(row_size);

            const float mean = total_sum * inv_n;

            const float var = fmaxf(
                total_sum_sq * inv_n - mean * mean,
                0.0f
            );

            warp_buf[0] = mean;
            warp_buf[1] = rsqrtf(var + eps);
        }
    }

    __syncthreads();

    const float mean = warp_buf[0];
    const float inv_std = warp_buf[1];

    // Normalize and apply gamma/beta.
    if (vec_ok) {
        const int vec_count = row_size >> 2;

        const auto* buf_vec =
            reinterpret_cast<const float4*>(row_buf);

        const auto* g_vec =
            reinterpret_cast<const float4*>(gamma);

        const auto* b_vec =
            reinterpret_cast<const float4*>(beta);

        auto* out_vec =
            reinterpret_cast<float4*>(row_out);

        #pragma unroll 4
        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 x = buf_vec[i];
            float4 g = g_vec[i];
            float4 b = b_vec[i];

            float4 y;

            y.x = fmaf((x.x - mean) * inv_std, g.x, b.x);
            y.y = fmaf((x.y - mean) * inv_std, g.y, b.y);
            y.z = fmaf((x.z - mean) * inv_std, g.z, b.z);
            y.w = fmaf((x.w - mean) * inv_std, g.w, b.w);

            out_vec[i] = y;
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float x = row_buf[i];
            float g = __ldg(gamma + i);
            float b = __ldg(beta + i);

            row_out[i] = fmaf(
                (x - mean) * inv_std,
                g,
                b
            );
        }
    }
}


// LayerNorm without storing the complete row in shared memory.
// Uses two-pass moments calculation: E[x] and E[x^2].
extern "C" __global__ void layernorm_moments_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    const size_t row_offset = static_cast<size_t>(row) * row_size;

    const float* row_in = input + row_offset;
    float* row_out = output + row_offset;

    __shared__ float warp_sum[NUM_WARPS];
    __shared__ float warp_sum_sq[NUM_WARPS];

    __shared__ float shared_mean;
    __shared__ float shared_inv_std;

    const bool vec_ok =
        ((row_size & 3) == 0) &&
        is_aligned_16(row_in) &&
        is_aligned_16(row_out) &&
        is_aligned_16(gamma) &&
        is_aligned_16(beta);

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Calculate partial sums.
    if (vec_ok) {
        const int vec_count = row_size >> 2;

        const auto* in_vec =
            reinterpret_cast<const float4*>(row_in);

        #pragma unroll 4
        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 v = in_vec[i];

            sum += (v.x + v.y) + (v.z + v.w);

            sum_sq +=
                v.x * v.x +
                v.y * v.y +
                v.z * v.z +
                v.w * v.w;
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float v = __ldg(row_in + i);

            sum += v;
            sum_sq += v * v;
        }
    }

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    if (lane == 0) {
        warp_sum[warp_id] = sum;
        warp_sum_sq[warp_id] = sum_sq;
    }

    __syncthreads();

    // Reduce partial sums from all warps.
    if (warp_id == 0) {
        float s =
            (lane < NUM_WARPS) ? warp_sum[lane] : 0.0f;

        float sq =
            (lane < NUM_WARPS) ? warp_sum_sq[lane] : 0.0f;

        s = warp_reduce_sum(s);
        sq = warp_reduce_sum(sq);

        if (lane == 0) {
            const float inv_n =
                1.0f / static_cast<float>(row_size);

            const float mean = s * inv_n;

            const float var = fmaxf(
                sq * inv_n - mean * mean,
                0.0f
            );

            shared_mean = mean;
            shared_inv_std = rsqrtf(var + eps);
        }
    }

    __syncthreads();

    const float mean = shared_mean;
    const float inv_std = shared_inv_std;

    // Apply normalization.
    if (vec_ok) {
        const int vec_count = row_size >> 2;

        const auto* in_vec =
            reinterpret_cast<const float4*>(row_in);

        const auto* g_vec =
            reinterpret_cast<const float4*>(gamma);

        const auto* b_vec =
            reinterpret_cast<const float4*>(beta);

        auto* out_vec =
            reinterpret_cast<float4*>(row_out);

        #pragma unroll 4
        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 x = in_vec[i];
            float4 g = g_vec[i];
            float4 b = b_vec[i];

            float4 y;

            y.x = fmaf((x.x - mean) * inv_std, g.x, b.x);
            y.y = fmaf((x.y - mean) * inv_std, g.y, b.y);
            y.z = fmaf((x.z - mean) * inv_std, g.z, b.z);
            y.w = fmaf((x.w - mean) * inv_std, g.w, b.w);

            out_vec[i] = y;
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float x = __ldg(row_in + i);
            float g = __ldg(gamma + i);
            float b = __ldg(beta + i);

            row_out[i] = fmaf(
                (x - mean) * inv_std,
                g,
                b
            );
        }
    }
}
"""


_BLOCK_SIZE = 256
_NUM_WARPS = _BLOCK_SIZE // 32

# Two arrays for warp reductions + input row.
_WARP_BUF_BYTES = 2 * _NUM_WARPS * 4


class _LayerNormWorkspace:

    def __init__(self):
        self.module = SourceModule(
            _KERNEL_SOURCE,
            options=["-O3", "--use_fast_math"],
            no_extern_c=True,
        )

        self.cached_kernel = self.module.get_function(
            "layernorm_cached_kernel"
        )

        self.moments_kernel = self.module.get_function(
            "layernorm_moments_kernel"
        )

        self.stream = cuda.Stream()

        device = cuda.Device(0)

        try:
            self.max_smem_per_block = device.get_attribute(
                cuda.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
            )
        except Exception:
            self.max_smem_per_block = 0

        if not self.max_smem_per_block:
            self.max_smem_per_block = device.get_attribute(
                cuda.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK
            )

        self.configured_smem = 0

        self.d_input = None
        self.d_output = None
        self.d_gamma = None
        self.d_beta = None

        self.input_bytes = 0
        self.param_bytes = 0

        self.pinned_input = None
        self.pinned_output = None
        self.pinned_gamma = None
        self.pinned_beta = None

        self.pinned_bytes = 0
        self.pinned_param_bytes = 0

    def ensure_buffers(self, total_elems: int, row_size: int):

        data_bytes = total_elems * 4
        param_bytes = row_size * 4

        if data_bytes > self.input_bytes:
            self._free_data()

            self.d_input = cuda.mem_alloc(data_bytes)
            self.d_output = cuda.mem_alloc(data_bytes)

            self.input_bytes = data_bytes

        if param_bytes > self.param_bytes:
            self._free_params()

            self.d_gamma = cuda.mem_alloc(param_bytes)
            self.d_beta = cuda.mem_alloc(param_bytes)

            self.param_bytes = param_bytes

        if data_bytes > self.pinned_bytes:
            self._free_pinned()

            self.pinned_input = cuda.pagelocked_empty(
                total_elems,
                dtype=np.float32,
            )

            self.pinned_output = cuda.pagelocked_empty(
                total_elems,
                dtype=np.float32,
            )

            self.pinned_bytes = data_bytes

        if param_bytes > self.pinned_param_bytes:
            self._free_pinned_params()

            self.pinned_gamma = cuda.pagelocked_empty(
                row_size,
                dtype=np.float32,
            )

            self.pinned_beta = cuda.pagelocked_empty(
                row_size,
                dtype=np.float32,
            )

            self.pinned_param_bytes = param_bytes

    def configure_cached_smem(self, smem_bytes: int):

        if smem_bytes > self.configured_smem:

            self.cached_kernel.set_cache_config(
                cuda.func_cache.PREFER_SHARED
            )

            self.cached_kernel.set_attribute(
                cuda.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem_bytes,
            )

            self.configured_smem = smem_bytes

    def _free_data(self):

        if self.d_input is not None:
            self.d_input.free()
            self.d_input = None

        if self.d_output is not None:
            self.d_output.free()
            self.d_output = None

        self.input_bytes = 0

    def _free_params(self):

        if self.d_gamma is not None:
            self.d_gamma.free()
            self.d_gamma = None

        if self.d_beta is not None:
            self.d_beta.free()
            self.d_beta = None

        self.param_bytes = 0

    def _free_pinned(self):

        self.pinned_input = None
        self.pinned_output = None
        self.pinned_bytes = 0

    def _free_pinned_params(self):

        self.pinned_gamma = None
        self.pinned_beta = None
        self.pinned_param_bytes = 0

    def cleanup(self):

        try:
            self.stream.synchronize()
        except Exception:
            pass

        self._free_data()
        self._free_params()
        self._free_pinned()
        self._free_pinned_params()


_WORKSPACE = None


def _get_workspace() -> _LayerNormWorkspace:

    global _WORKSPACE

    if _WORKSPACE is None:
        _WORKSPACE = _LayerNormWorkspace()
        atexit.register(_WORKSPACE.cleanup)

    return _WORKSPACE


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray
        Flattened input matrix in row-major order.

    gamma : list or numpy.ndarray
        Scale parameter, length = row_size.

    beta : list or numpy.ndarray
        Shift parameter, length = row_size.

    row_size : int
        Number of features per row.

    eps : float
        Numerical stability constant.

    Returns
    -------
    numpy.ndarray
        Flattened normalized matrix.
    """

    if row_size <= 0:
        raise ValueError("row_size must be positive")

    if row_size & (row_size - 1):
        raise ValueError("row_size must be a power of 2")

    if eps <= 0:
        raise ValueError("eps must be positive")

    inp = np.ascontiguousarray(
        input,
        dtype=np.float32
    ).ravel()

    gam = np.ascontiguousarray(
        gamma,
        dtype=np.float32
    ).ravel()

    bet = np.ascontiguousarray(
        beta,
        dtype=np.float32
    ).ravel()

    if inp.size == 0 or inp.size % row_size != 0:
        raise ValueError(
            "input size must be non-empty and divisible by row_size"
        )

    if gam.size != row_size or bet.size != row_size:
        raise ValueError(
            "gamma and beta must have length equal to row_size"
        )

    row_count = inp.size // row_size
    total_elems = inp.size

    ws = _get_workspace()

    ws.ensure_buffers(total_elems, row_size)

    # Copy input and parameters into pinned memory.
    np.copyto(
        ws.pinned_input[:total_elems],
        inp
    )

    np.copyto(
        ws.pinned_gamma[:row_size],
        gam
    )

    np.copyto(
        ws.pinned_beta[:row_size],
        bet
    )

    # Asynchronous H2D copies.
    cuda.memcpy_htod_async(
        ws.d_input,
        ws.pinned_input[:total_elems],
        ws.stream
    )

    cuda.memcpy_htod_async(
        ws.d_gamma,
        ws.pinned_gamma[:row_size],
        ws.stream
    )

    cuda.memcpy_htod_async(
        ws.d_beta,
        ws.pinned_beta[:row_size],
        ws.stream
    )

    # Shared memory layout:
    # warp sums + warp squared sums + cached input row.
    row_buf_bytes = row_size * 4

    smem_bytes = _WARP_BUF_BYTES + row_buf_bytes

    if (
        row_size <= 8192
        and smem_bytes <= ws.max_smem_per_block // 2
    ):

        ws.configure_cached_smem(smem_bytes)

        ws.cached_kernel(
            ws.d_input,
            ws.d_gamma,
            ws.d_beta,
            ws.d_output,
            np.int32(row_size),
            np.float32(eps),
            block=(_BLOCK_SIZE, 1, 1),
            grid=(row_count, 1, 1),
            shared=smem_bytes,
            stream=ws.stream,
        )

    else:

        ws.moments_kernel(
            ws.d_input,
            ws.d_gamma,
            ws.d_beta,
            ws.d_output,
            np.int32(row_size),
            np.float32(eps),
            block=(_BLOCK_SIZE, 1, 1),
            grid=(row_count, 1, 1),
            stream=ws.stream,
        )

    # Asynchronous D2H copy.
    output = np.empty(
        total_elems,
        dtype=np.float32
    )

    cuda.memcpy_dtoh_async(
        ws.pinned_output[:total_elems],
        ws.d_output,
        ws.stream
    )

    ws.stream.synchronize()

    np.copyto(
        output,
        ws.pinned_output[:total_elems]
    )

    return output

