import numpy as np
import math
from numba import cuda, float32

BLOCK_DIM = 256
WARP_SIZE = 32



@cuda.jit(device=True)
def warp_sum(val):
    """Inclusive butterfly reduction inside a single warp."""
    for off in (16, 8, 4, 2, 1):
        val += cuda.shfl_down_sync(0xffffffff, val, off)
    return val


@cuda.jit(device=True)
def block_sum(val, scratch):
    """Full-block sum: warp-level reduce -> leaders -> final warp reduce."""
    lane    = cuda.threadIdx.x & (WARP_SIZE - 1)
    warp_id = cuda.threadIdx.x >> 5
    n_warps = cuda.blockDim.x >> 5

    val = warp_sum(val)
    if lane == 0:
        scratch[warp_id] = val
    cuda.syncthreads()

    if warp_id == 0:
        v = scratch[lane] if lane < n_warps else float32(0.0)
        v = warp_sum(v)
        if lane == 0:
            scratch[0] = v
    cuda.syncthreads()
    return scratch[0]



@cuda.jit(cache=True)
def layernorm_gpu(data, scale, shift, feat_dim, epsilon):
    row = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    base = row * feat_dim
    scratch = cuda.shared.array(WARP_SIZE, float32)

    acc_sum = float32(0.0)
    for i in range(tid, feat_dim, cuda.blockDim.x):
        acc_sum += data[base + i]
    mu = block_sum(acc_sum, scratch) / float32(feat_dim)

    acc_var = float32(0.0)
    for i in range(tid, feat_dim, cuda.blockDim.x):
        diff = data[base + i] - mu
        acc_var += diff * diff
    sigma_sq = block_sum(acc_var, scratch) / float32(feat_dim)
    rstd = float32(1.0) / math.sqrt(sigma_sq + epsilon)

    for i in range(tid, feat_dim, cuda.blockDim.x):
        norm = (data[base + i] - mu) * rstd
        data[base + i] = norm * scale[i] + shift[i]


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    arr   = np.ascontiguousarray(input, dtype=np.float32)
    scale = np.ascontiguousarray(gamma,  dtype=np.float32)
    shift = np.ascontiguousarray(beta,   dtype=np.float32)

    if row_size <= 0 or arr.size % row_size != 0:
        raise ValueError("input length must be a positive multiple of row_size")
    if scale.size != row_size or shift.size != row_size:
        raise ValueError("gamma and beta must have length == row_size")

    num_rows = arr.size // row_size
    if num_rows == 0:
        return arr.copy()

    dev_arr   = cuda.to_device(arr)
    dev_scale = cuda.to_device(scale)
    dev_shift = cuda.to_device(shift)

    layernorm_gpu[num_rows, BLOCK_DIM](
        dev_arr, dev_scale, dev_shift, row_size, np.float32(eps)
    )

    return dev_arr.copy_to_host()
