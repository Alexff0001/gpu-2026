import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_KERNEL_SOURCE = """
__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__global__ void layernorm_scalar(float* data,
                                 const float* gamma,
                                 const float* beta,
                                 int row_size,
                                 float eps) {
    __shared__ float smem[32];
    float* row = data + (unsigned long long)blockIdx.x * (unsigned long long)row_size;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        sum += row[i];
    }
    float mean = block_reduce_sum(sum, smem) / (float)row_size;

    float var_sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        float d = row[i] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) / (float)row_size + eps);

    for (int i = tid; i < row_size; i += blockDim.x) {
        row[i] = (row[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

__global__ void layernorm_vec4(float4* data,
                               const float4* gamma,
                               const float4* beta,
                               int row_size,
                               float eps) {
    __shared__ float smem[32];
    int row_size4 = row_size >> 2;
    float4* row = data + (unsigned long long)blockIdx.x * (unsigned long long)row_size4;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < row_size4; i += blockDim.x) {
        float4 v = row[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    float mean = block_reduce_sum(sum, smem) / (float)row_size;

    float var_sum = 0.0f;
    for (int i = tid; i < row_size4; i += blockDim.x) {
        float4 v = row[i];
        float dx = v.x - mean;
        float dy = v.y - mean;
        float dz = v.z - mean;
        float dw = v.w - mean;
        var_sum += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) / (float)row_size + eps);

    for (int i = tid; i < row_size4; i += blockDim.x) {
        float4 v = row[i];
        float4 g = gamma[i];
        float4 b = beta[i];
        v.x = (v.x - mean) * inv_std * g.x + b.x;
        v.y = (v.y - mean) * inv_std * g.y + b.y;
        v.z = (v.z - mean) * inv_std * g.z + b.z;
        v.w = (v.w - mean) * inv_std * g.w + b.w;
        row[i] = v;
    }
}
"""


class _DeviceWorkspace:
    def __init__(self):
        self.module = None
        self.fn_vec4 = None
        self.fn_scalar = None
        self.d_data = None
        self.data_bytes = 0
        self.d_gamma = None
        self.d_beta = None
        self.param_bytes = 0

    def ensure_kernels(self):
        if self.module is None:
            self.module = SourceModule(_KERNEL_SOURCE)
            self.fn_vec4 = self.module.get_function("layernorm_vec4")
            self.fn_scalar = self.module.get_function("layernorm_scalar")

    def get_buffers(self, data_nbytes, param_nbytes):
        if data_nbytes > self.data_bytes:
            if self.d_data is not None:
                self.d_data.free()
            self.d_data = cuda.mem_alloc(data_nbytes)
            self.data_bytes = data_nbytes
        if param_nbytes > self.param_bytes:
            if self.d_gamma is not None:
                self.d_gamma.free()
            if self.d_beta is not None:
                self.d_beta.free()
            self.d_gamma = cuda.mem_alloc(param_nbytes)
            self.d_beta = cuda.mem_alloc(param_nbytes)
            self.param_bytes = param_nbytes
        return self.d_data, self.d_gamma, self.d_beta


_workspace = _DeviceWorkspace()


def _select_block_size(work_items):
    if work_items >= 512:
        return 512
    if work_items >= 256:
        return 256
    if work_items >= 128:
        return 128
    if work_items >= 64:
        return 64
    return 32


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    x_arr = np.asarray(input, dtype=np.float32)
    orig_shape = x_arr.shape
    x = np.ascontiguousarray(x_arr.ravel(), dtype=np.float32)
    row_size = int(row_size)
    if x.size == 0 or row_size <= 0:
        return np.empty(orig_shape, dtype=np.float32)

    g = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32).ravel(), dtype=np.float32)
    b = np.ascontiguousarray(np.asarray(beta, dtype=np.float32).ravel(), dtype=np.float32)

    num_rows = int(x.size // row_size)
    _workspace.ensure_kernels()
    d_data, d_gamma, d_beta = _workspace.get_buffers(int(x.nbytes), int(g.nbytes))

    cuda.memcpy_htod(d_data, x)
    cuda.memcpy_htod(d_gamma, g)
    cuda.memcpy_htod(d_beta, b)

    if row_size >= 4 and (row_size % 4 == 0):
        block_size = _select_block_size(row_size >> 2)
        _workspace.fn_vec4(
            d_data,
            d_gamma,
            d_beta,
            np.int32(row_size),
            np.float32(eps),
            block=(block_size, 1, 1),
            grid=(num_rows, 1, 1),
        )
    else:
        block_size = _select_block_size(row_size)
        _workspace.fn_scalar(
            d_data,
            d_gamma,
            d_beta,
            np.int32(row_size),
            np.float32(eps),
            block=(block_size, 1, 1),
            grid=(num_rows, 1, 1),
        )

    out = np.empty_like(x)
    cuda.memcpy_dtoh(out, d_data)
    return out.reshape(orig_shape)
