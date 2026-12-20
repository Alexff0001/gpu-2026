# Content
- [How To](#how-to)
- [Configuration](#configuration)
- [Time Measurement](#time-measurement)
- [Tasks](#tasks)
- [Results](#results)

# How To
1. Create [github](https://github.com/) account (if not exists);
2. Make sure SSH clone & commit is working ([Connecting to GitHub with SSH](https://docs.github.com/en/authentication/connecting-to-github-with-ssh));
3. Fork this repo (just click **Fork** button on the top of the page, detailed instructions [here](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project))
4. Clone your forked repo into your local machine, use your user instead of `username`:
```sh
git clone git@github.com:username/gpu-2026.git
cd gpu-2026
```
5. Go to your group folder, e.g.:
```sh
cd 3823B1FI1
```
6. Go to needed task folder, e.g.:
```sh
cd 1_gelu_omp
```
7. Create new folder with your surname and name (**make sure it's the same for all tasks**), e.g.:
```sh
mkdir petrov_ivan
```
8. Copy your task source/header files (including main program) into this folder (use `copy` instead of `cp` on Windows), e.g.:
```sh
cd petrov_ivan
cp /home/usr/lab/*.cpp .
cp /home/usr/lab/*.h .
```
8. Push your sources to github repo, e.g.:
```sh
cd ..
git add .
git commit -m "1_gelu_omp task"
git push
```
9. Go to your repo in browser, click **Contribute** button on the top of page, then **Open pull request**. Provide meaningfull request title and description, then **Create pull request** (see details [here](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project)).
10. Go to Pull Requests [page](https://github.com/avgorshk/gpu-2025/pulls) in course repo, find your pull request and check if there are no any merge conflicts occur. If merge conflicts happen - resolve it following the instruction provided by github.

# Time Measurement
The following scheme is used to measure task execution time:
```cpp
int main() {
    // ...

    // Warming-up
    Task(input, size);

    // Performance Measuring
    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        Task(input, size);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration = end - start;
        time_list.push_back(duration.count());
    }
    double time = *std::min_element(time_list.begin(), time_list.end());

    // ...
}
```

# Configuration
- CPU: Intel Core i5 12600K (4 cores, 4 threads)
- RAM: 16 GB
- GPU: NVIDIA RTX 4060 (8 GB)
- OS:  Ubuntu 22.04.3 LTS
- Host Compiler: GCC 11.4.0 (C++17)
- CUDA: 13.3

# Tasks
## Task #1: OpenMP GELU Implementation
The **Gaussian Error Linear Unit (GELU)** is an activation function frequently used in Deep Neural Networks (DNNs) and can be thought of as a smoother ReLU.

To approximate GELU function, use the following formula:

GELU(x) =  $0.5x(1 + tanh(\sqrt{2 / \pi}(x + 0.044715 * x^3)))$

Implement the function with the following interface in C++:
```cpp
std::vector<float> GeluOMP(const std::vector<float>& input);
```
Size of result vector should be the same as for `input`. Use OpenMP technology to make your function parallel & fast.

Two files are expected to be uploaded:
- gelu_omp.h
```cpp
#ifndef __GELU_OMP_H
#define __GELU_OMP_H

#include <vector>

std::vector<float> GeluOMP(const std::vector<float>& input);

#endif // __GELU_OMP_H
```
- gelu_omp.cpp
```cpp
#include "gelu_omp.h"

std::vector<float> GeluOMP(const std::vector<float>& input) {
    // Place your implementation here
}
```
**Performance Hints:**
 - better formula to compute GELU, e.g. replace *tanh()* with *exp()*;
 - loop unrolling;
 - loop vectorization;
 - vector allocation and computations in different threads *(Windows only)*.

## Task #2: CUDA GELU Implementation
Implement the function with the following interface in CUDA C++ using the formula described above:
```cpp
std::vector<float> GeluCUDA(const std::vector<float>& input);
```
Size of result vector should be the same as for `input`. Use CUDA technology to make your function work on NVIDIA GPU. Try to make it fast.

Two files are expected to be uploaded:
- gelu_cuda.h
```cpp
#ifndef __GELU_CUDA_H
#define __GELU_CUDA_H

#include <vector>

std::vector<float> GeluCUDA(const std::vector<float>& input);

#endif // __GELU_CUDA_H
```
- gelu_cuda.cu
```cpp
#include "gelu_cuda.h"

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    // Place your implementation here
}
```
**Performance Hints:**
 - overlap host memory allocation and CUDA computations;
 - allocate and free device memory once;
 - use better formula to compute GELU, e.g. replace *tanh()* with *exp()*.

## Task #3: Naive Matrix Multiplication using CUDA
General matrix multiplication (GEMM) is a very basic and broadly used linear algebra operation applied in high performance computing (HPC), statistics, deep learning and other domains. There are a lot of GEMM algorithms with different mathematical complexity form $O(n^3)$ for naive and block approaches to $O(n^{2.371552})$ for the method descibed by Williams et al. in 2024 [[1](https://epubs.siam.org/doi/10.1137/1.9781611977912.134)]. But despite a variety of algorithms with low complexity, block matrix multiplication remains the most used implementation in practice since it fits to modern HW better.

To start learning matrix multiplication smoother, let us start with naive approach here. To compute matrix multiplication result C for matricies A and B, where C = A * B and the size for all matricies are $n*n$, one should use the following formula for each element of C (will consider only square matricies for simplicity):

$c_{ij}=\sum_{k=1}^na_{ik}b_{kj}$

In this task one should implement naive approach for matrix multiplication in CUDA trying to make it fast enough *(pay attention to global memory accesses in your code)*.

Each matrix must be stored in a linear array by rows, so that `a.size()==n*n`. Function takes two matricies and their size as inputs, and returns result matrix also stored by rows.

For simplicity, let's consider matrix size is always power of 2.

Two files are expected to be uploaded:
- naive_gemm_cuda.h:
```cpp
#ifndef __NAIVE_GEMM_CUDA_H
#define __NAIVE_GEMM_CUDA_H

#include <vector>

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n);

#endif // __NAIVE_GEMM_CUDA_H
```
- naive_gemm_cuda.cu:
```cpp
#include "naive_gemm_cuda.h"

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    // Place your implementation here
}
```
**Performance Hints:**
 - warp-friendly memory accesses;
 - multiple elements per warp processing;
 - loop unrolling and memory load vectorization;
 - block size selection;
 - overlap host memory allocation and CUDA computations.

## Task #4: Block Matrix Multiplication using CUDA
In real applications block-based approach for matrix multiplication can get multiple times faster execution comparing with naive version due to cache friendly approach. To prove this in practice, implement such a version in C++ using OpenMP.

In block version algorithm could be divided into three stages:
1. Split matricies into blocks (block size normally affects performance significantly so choose it consciously);
2. Multiply two blocks to get partial result;
3. Replay step 2 for all row/column blocks accumulating values into a single result block.

From math perspective, block matrix multiplication could be described by the following formula, where $C_{IJ}$, $A_{IK}$ and $B_{KJ}$ are sub-matricies with the size $block\_size*block\_size$:

$C_{IJ}=\sum_{k=1}^{block_count}A_{IK}B_{KJ}$

Each matrix must be stored in a linear array by rows, so that `a.size()==n*n`. Function takes two matricies and their size as inputs, and returns result matrix also stored by rows.

In CUDA C++ block-based approach looks similar. But to get better performance one should use CUDA shared memory to store each particular block while computations. With this consideration, algorithm will be the following:
1. A single CUDA block should compute a single block of result matrix C, a single CUDA thread - a single matrix C element;
2. For each A block in a row and B block in a column:
    1. Load A block into shared memory;
    2. Load B block into shared memory;
    3. Synchronize over all threads in block;
    4. Compute BlockA * BlockB and accumulate into C block in shared memory;
    5. Synchronize over all threads in block;
3. Dump block C from shared to global memory.

For simplicity, let's consider matrix size is always power of 2.

Two files are expected to be uploaded:
- block_gemm_cuda.h:
```cpp
#ifndef __BLOCK_GEMM_CUDA_H
#define __BLOCK_GEMM_CUDA_H

#include <vector>

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n);

#endif // __BLOCK_GEMM_CUDA_H
```
- block_gemm_cuda.cu:
```cpp
#include "block_gemm_cuda.h"

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    // Place your implementation here
}
```
**Performance Hints:**
 - shared memory usage to store matrix block;
 - warp-friendly memory accesses;
 - multiple elements per warp processing;
 - loop unrolling and memory load vectorization;
 - block size selection;
 - overlap host memory allocation and CUDA computations.

## Task #5: Matrix Multiplication using cuBLAS
The most performant way to multiply two matrices on particular hardware is to use vendor-provided library for this purpose. In CUDA it's [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html). Try to use cuBLAS API to implement general matrix multiplication in most performant way.

Each matrix must be stored in a linear array by rows, so that `a.size()==n*n`. Function takes two matricies and their size as inputs, and returns result matrix also stored by rows.

For simplicity, let's consider matrix size is always power of 2.

Note, that in cuBLAS API matrix is expected to be stored by columns, so additional transpose may be required.

Two files are expected to be uploaded:
- gemm_cublas.h:
```cpp
#ifndef __GEMM_CUBLAS_H
#define __GEMM_CUBLAS_H

#include <vector>

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n);

#endif // __GEMM_CUBLAS_H
```
- gemm_cublas.cu:
```cpp
#include "gemm_cublas.h"

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    // Place your implementation here
}
```
**Performance Hints:**
 - overlap host memory allocation and CUDA computations;
 - avoid redundant device memory allocation.

## Task #6: CUDA Softmax Implementation
The **softmax** function is a fundamental operation in machine learning, often used to convert a vector of raw scores into a probability distribution. For an input vector $x$ of length $N$, the softmax is defined element-wise as:

Softmax(x) = $e^{x_i}/(\sum_{j=1}^ne^{x_j})$ for $i=1,..,N$

When the input is a matrix, softmax is applied independently to each row.

To make the computation numerically stable in floating-point arithmetic, the following equivalent formula is used in practice:

Softmax(x) = $e^{(x_i-row\_max)}/(\sum_{j=1}^ne^{(x_j-row\_max)})$ for $i=1,..,N$

Here $row\_max$ is $max(x_i)$ for $i=1,..,N$, normally computed independently for each row in matrix.

Implement the function with the following interface in C++ using CUDA:
```cpp
std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count);
```
Note the following:
- the parameter input holds the matrix elements in row‑major order (all elements of row 0, then row 1, etc.);
- the number of rows is given by `row_count`;
- the number of columns (size of each row) can be derived as `row_size = input.size() / row_count` (it is guaranteed that `input.size()` is divisible by row_count);
- the function must compute softmax for each row independently and return a vector of the same size containing the row‑wise softmax results.

Use CUDA to parallelize the computation. The implementation should be efficient – consider using shared memory for per‑row reductions and exponentiations.

For simplicity, let's consider matrix sizes are always power of 2.

Two files are expected to be uploaded:
- softmax_cuda.h:
```cpp
#ifndef SOFTMAX_CUDA_H
#define SOFTMAX_CUDA_H

#include <vector>

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count);

#endif // SOFTMAX_CUDA_H
```
- softmax_cuda.cu:
```cpp
#include "softmax_cuda.h"

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    // Place your implementation here
}
```
**Performance Hints:**
 - overlap host memory allocation and CUDA computations;
 - use registers and/or shared memory to cache input values.

## Task #7: Layer Norm Implementation in PyCUDA
Layer Normalization (**LayerNorm**) is a widely used technique in deep learning that normalizes activations across the feature dimension for each sample independently. For an input vector x of length N (the features of one sample), LayerNorm is defined as:

$$x'_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}$$
$$y_i=\gamma_ix'_i+\beta_i$$

where:
- $\mu=1/N*\sum_{j=1}^Nx_j$ is the mean of the features;
- $\sigma^2=1/N*\sum_{j=1}^N(x_j-\mu)^2$ is the variance;
- $\epsilon$ is a small constant for numerical stability (e.g. $10^-5$);
- $\gamma$ and $\beta$ are learnable parameters (vectors of length N) that scale and shift the normalized output.

When the input is a matrix (batch of samples), LayerNorm is applied independently to each row.

To complete the task, one have to implement the following function in PyCUDA, the only file is expected to be upload:
- layernorm_pycuda.py
```py
import numpy as np

def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row‑major order. Its length must be divisible by row_size.
    gamma : list or numpy.ndarray of float
        Scale parameter, length = row_size.
    beta : list or numpy.ndarray of float
        Shift parameter, length = row_size.
    row_size : int
        Number of features per row (i.e., number of columns).
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened matrix of the same shape as input, containing the row‑wise
        normalized results.
    """
    # TODO: Implement using PyCUDA
    pass
```

For simplicity, let's consider `row_size` is power of 2. Target data type is float32.
One may use numba or C strings to write CUDA kernels.

## Task #8: OpenCL GELU Implementation
Implement GELU function with the following interface in OpenCL using the formula described in task #1:
```cpp
std::vector<float> GeluOCL(const std::vector<float>& input, int platform);
```
Size of result vector should be the same as for `input`. Use OpenCL technology to make your function work on NVIDIA GPU. Try to make it fast.

Use `CL_DEVICE_GPU` flag to choose GPU device. Use `platform` platform and `0` device. Store your OpenCL kernel in a string constant.

Two files are expected to be uploaded:
- gelu_ocl.h
```cpp
#ifndef __GELU_OCL_H
#define __GELU_OCL_H

#include <vector>

std::vector<float> GeluOCL(const std::vector<float>& input, int platform);

#endif // __GELU_OCL_H
```
- gelu_ocl.cpp
```cpp
#include "gelu_ocl.h"

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    // Place your implementation here
}
```
**Performance Hints:**
 - perform OpenCL boilerplate code once;
 - use better formula to compute GELU, e.g. replace *tanh()* with *exp()*;
 - overlap host memory allocation and GPU computations.

# Results
## 1_gelu_omp (134217728 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1PE2|klimov_mikhail|0.0629|20|
|3823B1PE3|salykina_alena|0.0636|22|
|3823B1PE1|makoveeva_sofia|0.0841|14|
|3823B1PE1|shilin_nikita|0.0864|6|
|3823B1PE1|sabirov_saveliy|0.1032|19|
|3823B1PE2|shakirova_esenia|0.1307|15|
|3823B1FI1|dorofeev_ivan|0.1488|4|
|**FAST**|**FAST**|**0.1741**|**-**|
|3823B1PE2|vlasova_arina|0.2130|21|
|3823B1PE3|rastvorov_kirill|0.2228|7|
|3823B1PE2|zyuzin_nikita|0.2249|9|
|3823B1PE2|akhmetov_daniil|0.2257|10|
|3823B1PE1|rusakova_aleksandra|0.2258|3|
|3823B1PE1|melnik_ivan|0.2259|11|
|3823B1PE1|tabalaev_anton|0.2269|13|
|3823B1PE3|shemetov_daniil|0.2273|15|
|3823B1PE4|remizov_kirill|0.2275|3|
|3823B1FI2|volkov_aleksei|0.2276|4|
|3823B1PE3|kopylov_danila|0.2284|20|
|3823B1PE1|perepelkin_iaroslav|0.2285|8|
|3823B1PE4|denisov_artem|0.2286|26|
|3823B1PE4|dilshodov_adkham|0.2292|2|
|3823B1PE4|klimovich_viktor|0.2293|20|
|3823B1FI2|ashihmin_daniil|0.2293|5|
|3823B1FI2|rozenberg_alexey|0.2303|3|
|3823B1FI1|shelenkova_mariya|0.2305|6|
|3823B1PE4|karpich_ivan|0.2313|11|
|3823B1PE1|gaivoronskiy_maxim|0.2322|21|
|3823B1PE4|terekhov_dmitriy|0.2329|8|
|3823B1PE3|tochilin_evgeniy|0.2331|23|
|3823B1PE2|yushkova_polina|0.2333|17|
|3823B1FI3|lifanov_kirill|0.2333|1|
|3823B1PE2|olesnitskiy_vladimir|0.2337|12|
|3823B1PE3|buzulukski_danila|0.2351|21|
|3823B1PE1|ivanova_polina|0.2358|12|
|3823B1PE3|bortsova_angelina|0.2359|3|
|3823B1PE2|viderman_aleksandra|0.2361|7|
|3823B1PE3|Kamalagin_artem|0.2364|19|
|3823B1PE1|otcheskov_semyon|0.2367|5|
|3823B1PE3|balchunayte_zlata|0.2377|8|
|3823B1PE1|tsibareva_ekaterina|0.2378|4|
|3823B1PE3|dergachev_arseniy|0.2386|1|
|3823B1PE4|nazyrov_anvar|0.2387|18|
|3823B1PE2|posternak_alexey|0.2390|13|
|3823B1PE3|nazarova_kseniya|0.2393|27|
|3823B1PE2|kolotukhin_alexander|0.2394|3|
|3823B1PE4|sinev_timur|0.2395|13|
|3823B1PE1|lazareva_ann|0.2397|15|
|3823B1PE4|muhammadkhon_isram|0.2403|12|
|3823B1FI1|shvetsova_kseniya|0.2406|5|
|3823B1FI1|zenin_anton|0.2408|1|
|3823B1FI2|sannikov_ivan|0.2410|2|
|3823B1PE1|kondrashova_victoria|0.2416|10|
|3823B1PE1|nalitov_denis|0.2429|18|
|3823B1PE4|kamaletdinov_ramzan|0.2430|17|
|3823B1PE4|solonin_vladislav|0.2432|22|
|3823B1FI2|kruglova_alena|0.2435|6|
|3823B1PE2|ovchinnikov_matvey|0.2446|11|
|3823B1PE4|vdovin_artem|0.2446|15|
|3823B1PE3|marin_lev|0.2457|4|
|3823B1FI2|smyshlaev_aleksandr|0.2489|7|
|3823B1PE4|peryashkin_vasily|0.2506|4|
|3823B1PE3|iskhakov_damir|0.2520|25|
|3823B1FI1|krykov_egor|0.2522|3|
|3823B1PE2|vasiliev_mikhail|0.2529|5|
|3823B1PE4|trofimov_nikita|0.2533|10|
|3823B1PE3|batkov_filipp|0.2535|2|
|3823B1PE4|krasavin_artem|0.2552|19|
|3823B1FI2|lobanov_dmitry|0.2558|8|
|3823B1PE3|smetanin_dmitriy|0.2559|13|
|3823B1PE2|sinev_artem|0.2567|1|
|3823B1FI1|kosolapov_vitaliy|0.2568|2|
|3823B1PE2|tsyplakov_kirill|0.2570|8|
|3823B1PE1|zhurin_ivan|0.2580|7|
|3823B1PE4|dergynov_sergey|0.2588|25|
|3823B1PE2|kotelnikova_anastasia|0.2591|6|
|3823B1PE1|likhanov_matvey|0.2596|23|
|3823B1PE4|artyushkina_yulia|0.2598|21|
|3823B1PE1|shkryleva_svetlana|0.2600|20|
|3823B1PE2|klimenko_vladislav|0.2611|2|
|3823B1PE1|golovanov_daniil|0.2612|9|
|3823B1PE2|alekseev_artemi|0.2626|18|
|3823B1PE1|redkina_alina|0.2634|2|
|3823B1PE2|zyazeva_svetlana|0.2651|16|
|3823B1PE2|romanov_rodion|0.2666|14|
|3823B1PE3|luchnikov_evgenii|0.2672|24|
|3823B1FI2|chyokotov_alexey|0.2675|1|
|3823B1PE1|kulikov_denis|0.2681|22|
|3823B1PE3|borunov_vladislav|0.2710|5|
|3823B1PE4|sokolov_kirill|0.2766|23|
|3823B1PE3|korolev_kuzma|0.2786|10|
|3823B1PE2|yakimov_ilya|0.3207|19|
|3823B1PE3|dorogin_vadim|0.4570|18|
|3823B1PE3|peterson_roman|0.4685|17|
|3823B1PE4|urin_oleg|0.4690|16|
|3823B1PE3|pankov_andrey|0.4701|16|
|3823B1PE2|zorin_danila_artemovich|0.4702|4|
|3823B1PE1|morozov_nikita|0.4711|1|
|3823B1PE3|afanasyev_alexandr|0.4714|9|
|3823B1PE2|badanov_alexandr|0.4745|22|
|3823B1PE3|cheremkhin_andrey|0.4771|26|
|3823B1PE4|baranov_andrey|0.4798|6|
|3823B1PE1|chernov_timur|0.4801|16|
|3823B1PE4|tsarkov_klim|0.4829|5|
|3823B1PE4|imanov_sabutay|0.4831|14|
|3823B1PE3|ermakov_alexei|0.4845|6|
|3823B1PE3|samoylenko_ilya|0.4863|14|
|3823B1PE1|popova_elizaveta|0.4898|17|
|3823B1PE4|zaharov_gleb|0.4929|1|
|3823B1PE4|romanov_michail|0.4937|7|
|3823B1PE4|safronov_maksim|0.4943|9|
|3823B1PE3|shkenev_ilya|0.5046|11|
|3823B1PE3|paramonov_leonid|0.5106|12|
|3823B1PE4|kaur_alexander|0.5111|24|
|**REF**|**REF**|**0.5440**|**-**|

## 2_gelu_cuda (134217728 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1PE2|klimov_mikhail|0.0925|20|
|3823B1PE3|salykina_alena|0.0932|22|
|3823B1PE1|makoveeva_sofia|0.1241|16|
|3823B1PE1|sabirov_saveliy|0.1413|18|
|3823B1FI1|dorofeev_ivan|0.1596|3|
|3823B1PE3|ermakov_alexei|0.1793|5|
|3823B1PE4|karpich_ivan|0.1973|11|
|3823B1PE2|ovchinnikov_matvey|0.2001|12|
|3823B1PE2|vasiliev_mikhail|0.2001|5|
|3823B1PE3|kopylov_danila|0.2004|20|
|3823B1PE4|remizov_kirill|0.2018|3|
|3823B1PE3|borunov_vladislav|0.2026|6|
|3823B1PE1|morozov_nikita|0.2030|21|
|3823B1PE1|likhanov_matvey|0.2041|23|
|3823B1PE4|dilshodov_adkham|0.2056|2|
|3823B1FI2|volkov_aleksei|0.2063|4|
|3823B1PE2|zyuzin_nikita|0.2065|9|
|**FAST**|**FAST**|**0.2067**|**-**|
|3823B1PE2|viderman_aleksandra|0.2078|6|
|3823B1PE4|peryashkin_vasily|0.2078|4|
|3823B1PE1|gaivoronskiy_maxim|0.2097|20|
|3823B1FI1|zenin_anton|0.2104|1|
|3823B1PE4|romanov_michail|0.2108|7|
|3823B1PE1|shilin_nikita|0.2111|5|
|3823B1PE2|yakimov_ilya|0.2119|19|
|3823B1PE3|dergachev_arseniy|0.2192|1|
|3823B1PE4|denisov_artem|0.2351|26|
|3823B1PE1|shkryleva_svetlana|0.2377|19|
|3823B1PE3|rastvorov_kirill|0.2380|7|
|3823B1PE2|akhmetov_daniil|0.2381|10|
|3823B1PE2|posternak_alexey|0.2384|13|
|3823B1PE2|shakirova_esenia|0.2389|15|
|3823B1PE1|redkina_alina|0.2390|1|
|3823B1PE2|kotelnikova_anastasia|0.2399|4|
|3823B1FI1|shelenkova_mariya|0.2404|6|
|3823B1PE2|sinev_artem|0.2406|1|
|3823B1FI2|ashihmin_daniil|0.2419|5|
|3823B1PE1|perepelkin_iaroslav|0.2427|7|
|3823B1PE4|sokolov_kirill|0.2433|24|
|3823B1PE2|kolotukhin_alexander|0.2435|7|
|3823B1PE3|shemetov_daniil|0.2436|15|
|3823B1PE1|rusakova_aleksandra|0.2437|3|
|3823B1PE1|kulikov_denis|0.2437|22|
|3823B1PE1|melnik_ivan|0.2444|10|
|3823B1PE4|vdovin_artem|0.2447|15|
|3823B1PE3|iskhakov_damir|0.2449|24|
|3823B1FI1|krykov_egor|0.2449|2|
|3823B1PE3|marin_lev|0.2451|4|
|3823B1PE3|buzulukski_danila|0.2454|21|
|3823B1FI2|smyshlaev_aleksandr|0.2457|7|
|3823B1PE1|golovanov_daniil|0.2462|8|
|3823B1PE1|nalitov_denis|0.2470|17|
|3823B1PE2|alekseev_artemi|0.2473|18|
|3823B1PE3|shkenev_ilya|0.2480|11|
|3823B1PE3|tochilin_evgeniy|0.2489|23|
|3823B1PE1|popova_elizaveta|0.2490|15|
|3823B1PE3|bortsova_angelina|0.2491|3|
|3823B1PE1|kondrashova_victoria|0.2491|9|
|3823B1PE1|otcheskov_semyon|0.2500|4|
|3823B1PE4|krasavin_artem|0.2501|20|
|3823B1PE4|imanov_sabutay|0.2506|14|
|3823B1PE2|olesnitskiy_vladimir|0.2508|11|
|3823B1PE1|lazareva_ann|0.2511|13|
|3823B1PE4|kamaletdinov_ramzan|0.2515|18|
|3823B1FI2|kruglova_alena|0.2522|6|
|3823B1PE1|chernov_timur|0.2524|14|
|3823B1PE1|tabalaev_anton|0.2534|12|
|3823B1PE4|nazyrov_anvar|0.2537|19|
|3823B1FI2|rozenberg_alexey|0.2537|1|
|3823B1PE3|pankov_andrey|0.2542|16|
|3823B1PE4|safronov_maksim|0.2545|9|
|3823B1PE4|solonin_vladislav|0.2550|22|
|3823B1PE3|korolev_kuzma|0.2556|10|
|3823B1FI2|sannikov_ivan|0.2562|3|
|3823B1PE3|dorogin_vadim|0.2575|18|
|3823B1PE4|zaharov_gleb|0.2575|1|
|3823B1PE3|nazarova_kseniya|0.2581|28|
|3823B1PE3|peterson_roman|0.2606|17|
|3823B1PE3|samoylenko_ilya|0.2607|14|
|3823B1PE4|terekhov_dmitriy|0.2626|8|
|3823B1PE2|yushkova_polina|0.2640|17|
|3823B1PE4|baranov_andrey|0.2641|6|
|3823B1PE3|Kamalagin_artem|0.2642|19|
|3823B1PE3|smetanin_dmitriy|0.2643|13|
|3823B1PE2|zyazeva_svetlana|0.2650|16|
|3823B1PE3|cheremkhin_andrey|0.2657|26|
|3823B1PE4|urin_oleg|0.2659|16|
|3823B1PE3|luchnikov_evgenii|0.2662|27|
|3823B1PE4|klimovich_viktor|0.2670|21|
|3823B1FI2|lobanov_dmitry|0.2676|8|
|3823B1PE2|zorin_danila_artemovich|0.2690|2|
|3823B1PE4|dergynov_sergey|0.2692|25|
|3823B1FI3|lifanov_kirill|0.2693|1|
|3823B1PE2|vlasova_arina|0.2706|21|
|3823B1PE4|muhammadkhon_isram|0.2706|12|
|3823B1FI2|chyokotov_alexey|0.2710|2|
|**REF**|**REF**|**0.2717**|**-**|
|3823B1PE2|tsyplakov_kirill|0.2721|8|
|3823B1PE3|afanasyev_alexandr|0.2722|9|
|3823B1PE4|sinev_timur|0.2739|13|
|3823B1PE2|klimenko_vladislav|0.2741|3|
|3823B1PE4|tsarkov_klim|0.2744|5|
|3823B1PE2|badanov_alexandr|0.2747|22|
|3823B1FI1|kosolapov_vitaliy|0.2749|4|
|3823B1PE3|batkov_filipp|0.2750|2|
|3823B1PE4|kaur_alexander|0.2772|17|
|3823B1PE3|paramonov_leonid|0.2787|12|
|3823B1PE1|tsibareva_ekaterina|0.2788|2|
|3823B1PE1|ivanova_polina|0.2793|11|
|3823B1PE3|balchunayte_zlata|0.2797|8|
|3823B1PE4|artyushkina_yulia|0.2797|23|
|3823B1PE4|trofimov_nikita|0.2801|10|
|3823B1PE3|luchnikov_evgeniy|0.2874|25|
|3823B1PE2|romanov_rodion|0.2900|14|
|3823B1FI1|shvetsova_kseniya|0.3059|5|
|3823B1PE1|zhurin_ivan|0.3955|6|

## 3_naive_gemm_cuda (4096 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1FI1|dorofeev_ivan|0.0268|2|
|3823B1PE1|makoveeva_sofia|0.0305|16|
|3823B1PE1|sabirov_saveliy|0.0305|18|
|3823B1PE2|klimov_mikhail|0.0309|20|
|3823B1PE3|ermakov_alexei|0.0364|5|
|3823B1PE4|dilshodov_adkham|0.0380|1|
|3823B1PE2|viderman_aleksandra|0.0393|5|
|3823B1PE1|melnik_ivan|0.0407|14|
|3823B1PE4|karpich_ivan|0.0415|12|
|3823B1PE3|rastvorov_kirill|0.0420|6|
|3823B1FI2|ashihmin_daniil|0.0420|5|
|3823B1PE1|gaivoronskiy_maxim|0.0421|20|
|3823B1PE2|ovchinnikov_matvey|0.0427|14|
|3823B1PE1|kulikov_denis|0.0429|22|
|3823B1PE3|kopylov_danila|0.0436|21|
|3823B1PE1|morozov_nikita|0.0437|21|
|3823B1FI2|volkov_aleksei|0.0440|4|
|3823B1PE4|remizov_kirill|0.0444|4|
|3823B1FI1|krykov_egor|0.0453|3|
|3823B1PE3|salykina_alena|0.0467|22|
|3823B1PE3|dergachev_arseniy|0.0479|1|
|3823B1PE3|borunov_vladislav|0.0483|7|
|3823B1PE1|shilin_nikita|0.0487|4|
|3823B1FI2|sannikov_ivan|0.0489|3|
|3823B1FI2|rozenberg_alexey|0.0507|1|
|3823B1PE2|kolotukhin_alexander|0.0509|8|
|3823B1PE2|shakirova_esenia|0.0555|15|
|3823B1PE3|shemetov_daniil|0.0576|15|
|3823B1PE2|posternak_alexey|0.0597|12|
|3823B1PE4|sokolov_kirill|0.0597|24|
|3823B1PE3|batkov_filipp|0.0619|4|
|3823B1PE3|marin_lev|0.0636|2|
|3823B1PE2|sinev_artem|0.0653|6|
|3823B1PE1|otcheskov_semyon|0.0664|3|
|3823B1PE1|likhanov_matvey|0.0676|23|
|3823B1PE3|iskhakov_damir|0.0682|24|
|3823B1PE1|tabalaev_anton|0.0685|11|
|3823B1PE2|akhmetov_daniil|0.0688|10|
|3823B1PE1|perepelkin_iaroslav|0.0692|5|
|3823B1FI1|shvetsova_kseniya|0.0700|5|
|3823B1PE3|luchnikov_evgenii|0.0700|27|
|3823B1PE1|nalitov_denis|0.0703|17|
|3823B1PE1|redkina_alina|0.0712|1|
|3823B1PE3|buzulukski_danila|0.0721|20|
|**FAST**|**FAST**|**0.0732**|**-**|
|3823B1PE1|ivanova_polina|0.0742|8|
|3823B1PE2|zyazeva_svetlana|0.0748|16|
|3823B1PE4|muhammadkhon_isram|0.0748|13|
|3823B1PE2|vasiliev_mikhail|0.0750|4|
|3823B1PE2|zyuzin_nikita|0.0753|9|
|3823B1PE4|krasavin_artem|0.0764|20|
|3823B1PE3|;uchninkov_evgeniy|0.0778|25|
|3823B1PE1|kondrashova_victoria|0.0783|9|
|3823B1PE2|tsyplakov_kirill|0.0791|7|
|3823B1PE1|popova_elizaveta|0.0802|15|
|3823B1FI1|kosolapov_vitaliy|0.0917|4|
|3823B1PE1|rusakova_aleksandra|0.0927|2|
|3823B1PE3|bortsova_angelina|0.0972|3|
|3823B1PE1|lazareva_ann|0.1024|12|
|3823B1PE3|shkenev_ilya|0.1084|11|
|3823B1PE4|dergynov_sergey|0.1084|25|
|3823B1FI2|kruglova_alena|0.1096|6|
|3823B1PE4|trofimov_nikita|0.1098|11|
|3823B1PE2|olesnitskiy_vladimir|0.1111|11|
|3823B1PE2|klimenko_vladislav|0.1138|1|
|3823B1PE2|alekseev_artemi|0.1142|18|
|3823B1PE3|tochilin_evgeniy|0.1167|23|
|3823B1PE2|yushkova_polina|0.1200|17|
|3823B1FI1|zenin_anton|0.1349|1|
|3823B1PE4|peryashkin_vasily|0.1430|5|
|3823B1FI3|lifanov_kirill|0.1437|1|
|3823B1PE2|kotelnikova_anastasia|0.1479|3|
|3823B1PE3|nazarova_kseniya|0.1610|28|
|3823B1FI2|smyshlaev_aleksandr|0.1646|7|
|3823B1PE2|yakimov_ilya|0.1658|19|
|3823B1PE3|pankov_andrey|0.1663|16|
|3823B1PE3|dorogin_vadim|0.1690|18|
|3823B1PE4|denisov_artem|0.1694|26|
|3823B1PE3|Kamalagin_artem|0.1707|19|
|3823B1PE3|samoylenko_ilya|0.1745|14|
|3823B1PE1|shkryleva_svetlana|0.1766|19|
|3823B1PE3|peterson_roman|0.1766|17|
|3823B1PE3|afanasyev_alexandr|0.1774|9|
|3823B1PE4|baranov_andrey|0.1791|6|
|3823B1PE4|tsarkov_klim|0.1795|7|
|3823B1PE2|romanov_rodion|0.1799|13|
|3823B1PE1|golovanov_daniil|0.1801|10|
|3823B1PE2|badanov_alexandr|0.1817|22|
|3823B1PE4|klimovich_viktor|0.1817|21|
|3823B1PE4|safronov_maksim|0.1821|10|
|3823B1PE4|vdovin_artem|0.1823|16|
|3823B1PE3|korolev_kuzma|0.1828|10|
|3823B1PE4|kamaletdinov_ramzan|0.1836|18|
|3823B1PE4|nazyrov_anvar|0.1848|19|
|3823B1PE3|smetanin_dmitriy|0.1870|13|
|3823B1PE4|imanov_sabutay|0.1872|15|
|3823B1PE4|terekhov_dmitriy|0.1875|9|
|3823B1PE4|solonin_vladislav|0.1877|22|
|3823B1PE4|romanov_michail|0.1879|8|
|3823B1PE4|urin_oleg|0.1886|2|
|3823B1PE4|zaharov_gleb|0.1887|3|
|3823B1PE4|kaur_alexander|0.1909|17|
|3823B1PE1|zhurin_ivan|0.1910|6|
|3823B1FI2|chyokotov_alexey|0.1913|2|
|3823B1PE3|cheremkhin_andrey|0.1925|26|
|3823B1PE3|balchunayte_zlata|0.1940|8|
|3823B1PE1|chernov_timur|0.1967|13|
|3823B1PE2|vlasova_arina|0.1975|21|
|3823B1PE1|tsibareva_ekaterina|0.2035|7|
|3823B1FI2|lobanov_dmitry|0.2071|8|
|3823B1PE2|zorin_danila_artemovich|0.2092|2|
|3823B1PE4|artyushkina_yulia|0.2094|23|
|3823B1PE3|paramonov_leonid|0.2709|12|
|3823B1PE4|sinev_timur|0.2852|14|
|**REF**|**REF**|**0.5864**|**-**|
|3823B1FI1|shelenkova_mariya|BUILD FAILED|-|

## 4_block_gemm_cuda (4096 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1FI1|dorofeev_ivan|0.0259|2|
|3823B1PE2|ovchinnikov_matvey|0.0266|14|
|3823B1PE2|klimov_mikhail|0.0271|20|
|3823B1PE3|salykina_alena|0.0335|22|
|3823B1PE3|kopylov_danila|0.0338|21|
|3823B1PE3|rastvorov_kirill|0.0365|6|
|3823B1PE3|ermakov_alexei|0.0373|5|
|3823B1PE4|artyushkina_yulia|0.0374|23|
|3823B1PE1|lazareva_ann|0.0377|12|
|3823B1PE3|borunov_vladislav|0.0381|9|
|3823B1PE1|shilin_nikita|0.0383|3|
|3823B1PE2|viderman_aleksandra|0.0386|5|
|3823B1PE4|karpich_ivan|0.0395|11|
|3823B1FI2|volkov_aleksei|0.0395|6|
|3823B1PE1|gaivoronskiy_maxim|0.0398|19|
|3823B1PE2|kolotukhin_alexander|0.0399|11|
|3823B1PE3|iskhakov_damir|0.0399|24|
|3823B1PE4|remizov_kirill|0.0415|2|
|3823B1PE4|dilshodov_adkham|0.0417|1|
|3823B1PE1|morozov_nikita|0.0434|21|
|3823B1PE3|dergachev_arseniy|0.0443|1|
|3823B1PE3|marin_lev|0.0457|2|
|3823B1FI1|shvetsova_kseniya|0.0480|5|
|3823B1PE1|melnik_ivan|0.0489|14|
|3823B1PE1|sabirov_saveliy|0.0497|17|
|3823B1PE4|sokolov_kirill|0.0511|24|
|3823B1PE1|kulikov_denis|0.0551|22|
|3823B1PE3|shemetov_daniil|0.0553|15|
|3823B1FI2|kruglova_alena|0.0574|5|
|3823B1PE2|akhmetov_daniil|0.0591|9|
|3823B1PE3|bortsova_angelina|0.0591|3|
|3823B1FI1|zenin_anton|0.0593|1|
|3823B1PE2|zyazeva_svetlana|0.0595|15|
|3823B1PE1|perepelkin_iaroslav|0.0599|5|
|3823B1PE1|tabalaev_anton|0.0599|11|
|3823B1PE2|vasiliev_mikhail|0.0608|4|
|3823B1PE4|dergynov_sergey|0.0609|25|
|3823B1FI1|krykov_egor|0.0611|3|
|3823B1PE1|otcheskov_semyon|0.0611|4|
|3823B1PE4|denisov_artem|0.0619|26|
|3823B1PE1|redkina_alina|0.0631|1|
|3823B1PE4|zaharov_gleb|0.0658|4|
|3823B1PE4|muhammadkhon_isram|0.0668|13|
|3823B1PE1|ivanova_polina|0.0674|9|
|3823B1PE2|posternak_alexey|0.0688|13|
|3823B1PE2|olesnitskiy_vladimir|0.0698|10|
|**FAST**|**FAST**|**0.0701**|**-**|
|3823B1PE4|peryashkin_vasily|0.0724|5|
|3823B1PE1|tsibareva_ekaterina|0.0775|8|
|3823B1PE1|popova_elizaveta|0.0792|15|
|3823B1PE2|yushkova_polina|0.0807|16|
|3823B1PE2|sinev_artem|0.0815|6|
|3823B1PE2|klimenko_vladislav|0.0842|1|
|3823B1PE3|buzulukski_danila|0.1087|20|
|3823B1PE3|luchnikov_evgenii|0.1104|27|
|3823B1FI1|shelenkova_mariya|0.1229|6|
|3823B1FI2|smyshlaev_aleksandr|0.1252|7|
|3823B1PE4|krasavin_artem|0.1267|20|
|3823B1PE4|imanov_sabutay|0.1278|15|
|3823B1PE3|smetanin_dmitriy|0.1324|13|
|3823B1PE4|romanov_michail|0.1328|7|
|3823B1PE4|urin_oleg|0.1329|3|
|3823B1PE2|yakimov_ilya|0.1332|19|
|3823B1PE1|nalitov_denis|0.1335|16|
|3823B1PE3|pankov_andrey|0.1340|16|
|3823B1PE4|kamaletdinov_ramzan|0.1344|18|
|3823B1PE3|korolev_kuzma|0.1347|10|
|3823B1PE4|klimovich_viktor|0.1356|21|
|3823B1PE3|Kamalagin_artem|0.1358|19|
|3823B1PE4|safronov_maksim|0.1360|9|
|3823B1PE3|samoylenko_ilya|0.1364|14|
|3823B1PE3|dorogin_vadim|0.1382|18|
|3823B1PE1|zhurin_ivan|0.1384|7|
|3823B1PE3|afanasyev_alexandr|0.1389|7|
|3823B1PE2|tsyplakov_kirill|0.1391|7|
|3823B1PE3|nazarova_kseniya|0.1392|26|
|3823B1PE4|baranov_andrey|0.1418|12|
|3823B1PE4|terekhov_dmitriy|0.1423|8|
|3823B1PE4|vdovin_artem|0.1426|16|
|3823B1FI2|ashihmin_daniil|0.1433|4|
|3823B1PE3|peterson_roman|0.1434|17|
|3823B1PE2|shakirova_esenia|0.1435|18|
|3823B1PE3|balchunayte_zlata|0.1435|8|
|3823B1PE2|zyuzin_nikita|0.1439|8|
|3823B1PE3|batkov_filipp|0.1440|4|
|3823B1PE4|tsarkov_klim|0.1449|6|
|3823B1PE3|shkenev_ilya|0.1451|12|
|3823B1PE2|romanov_rodion|0.1455|12|
|3823B1PE3|tochilin_evgeniy|0.1459|23|
|3823B1PE2|zorin_danila_artemovich|0.1461|2|
|3823B1PE2|kotelnikova_anastasia|0.1464|3|
|3823B1PE2|badanov_alexandr|0.1490|22|
|3823B1PE2|alekseev_artemi|0.1498|17|
|3823B1PE4|kaur_alexander|0.1501|17|
|3823B1PE3|cheremkhin_andrey|0.1503|25|
|3823B1FI3|lifanov_kirill|0.1515|1|
|3823B1PE3|paramonov_leonid|0.1522|11|
|3823B1FI2|chyokotov_alexey|0.1528|1|
|3823B1PE1|golovanov_daniil|0.1536|6|
|3823B1PE1|kondrashova_victoria|0.1542|10|
|3823B1PE4|nazyrov_anvar|0.1555|19|
|3823B1PE4|trofimov_nikita|0.1559|10|
|3823B1PE4|solonin_vladislav|0.1564|22|
|3823B1PE4|sinev_timur|0.1588|14|
|3823B1PE1|shkryleva_svetlana|0.1593|18|
|3823B1FI1|kosolapov_vitaliy|0.1595|4|
|3823B1PE2|vlasova_arina|0.1601|21|
|3823B1FI2|lobanov_dmitry|0.1645|8|
|3823B1FI2|sannikov_ivan|0.1650|2|
|3823B1PE1|makoveeva_sofia|0.1730|20|
|3823B1PE1|rusakova_aleksandra|0.1805|2|
|3823B1FI2|rozenberg_alexey|0.1888|3|
|3823B1PE1|likhanov_matvey|0.1947|23|
|3823B1PE1|chernov_timur|0.2108|13|
|**REF**|**REF**|**0.3076**|**-**|
|3823B1PE3|;uchninkov_evgeniy|TEST FAILED|-|

## 5_gemm_cublas (4096 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1FI1|dorofeev_ivan|0.0261|2|
|3823B1PE1|sabirov_saveliy|0.0261|17|
|3823B1PE3|ermakov_alexei|0.0269|4|
|3823B1PE2|ovchinnikov_matvey|0.0270|13|
|3823B1PE3|salykina_alena|0.0323|22|
|3823B1PE3|kopylov_danila|0.0329|20|
|3823B1PE4|karpich_ivan|0.0339|9|
|3823B1FI1|zenin_anton|0.0340|1|
|3823B1FI2|volkov_aleksei|0.0343|6|
|3823B1PE2|viderman_aleksandra|0.0344|6|
|3823B1PE4|artyushkina_yulia|0.0344|22|
|3823B1PE1|gaivoronskiy_maxim|0.0345|19|
|3823B1PE1|kulikov_denis|0.0347|21|
|3823B1PE3|marin_lev|0.0348|2|
|3823B1PE1|perepelkin_iaroslav|0.0349|3|
|3823B1PE4|denisov_artem|0.0349|26|
|3823B1PE4|kamaletdinov_ramzan|0.0353|17|
|3823B1FI2|ashihmin_daniil|0.0353|3|
|3823B1PE1|tabalaev_anton|0.0354|12|
|3823B1PE4|romanov_michail|0.0354|5|
|3823B1PE3|shkenev_ilya|0.0355|12|
|3823B1PE2|posternak_alexey|0.0355|11|
|3823B1PE3|shemetov_daniil|0.0356|15|
|3823B1PE3|bortsova_angelina|0.0356|3|
|3823B1PE3|iskhakov_damir|0.0357|24|
|3823B1PE4|dilshodov_adkham|0.0358|1|
|3823B1FI2|rozenberg_alexey|0.0358|1|
|3823B1PE1|redkina_alina|0.0359|1|
|3823B1PE1|melnik_ivan|0.0359|15|
|3823B1PE1|makoveeva_sofia|0.0359|22|
|3823B1PE3|buzulukski_danila|0.0359|21|
|3823B1PE2|vasiliev_mikhail|0.0359|4|
|3823B1PE1|nalitov_denis|0.0360|16|
|3823B1PE3|rastvorov_kirill|0.0360|5|
|3823B1PE4|remizov_kirill|0.0360|6|
|3823B1PE3|tochilin_evgeniy|0.0361|23|
|3823B1FI2|smyshlaev_aleksandr|0.0361|7|
|3823B1PE2|yakimov_ilya|0.0362|18|
|3823B1PE1|likhanov_matvey|0.0363|23|
|3823B1PE1|otcheskov_semyon|0.0363|4|
|3823B1PE3|dergachev_arseniy|0.0363|1|
|3823B1PE2|akhmetov_daniil|0.0364|8|
|3823B1PE2|zyazeva_svetlana|0.0366|15|
|3823B1FI2|sannikov_ivan|0.0366|2|
|3823B1PE3|korolev_kuzma|0.0367|9|
|3823B1FI1|shelenkova_mariya|0.0368|6|
|3823B1PE4|imanov_sabutay|0.0368|13|
|3823B1PE3|;uchninkov_evgeniy|0.0369|25|
|3823B1PE4|safronov_maksim|0.0369|15|
|3823B1PE1|rusakova_aleksandra|0.0370|2|
|3823B1PE3|batkov_filipp|0.0370|8|
|3823B1PE3|luchnikov_evgenii|0.0372|26|
|3823B1PE2|alekseev_artemi|0.0373|16|
|3823B1PE2|olesnitskiy_vladimir|0.0374|9|
|3823B1PE4|sokolov_kirill|0.0375|23|
|3823B1PE4|muhammadkhon_isram|0.0377|11|
|3823B1PE2|klimov_mikhail|0.0379|20|
|3823B1FI1|krykov_egor|0.0382|3|
|3823B1PE2|zyuzin_nikita|0.0386|7|
|3823B1FI1|shvetsova_kseniya|0.0387|5|
|3823B1PE3|borunov_vladislav|0.0387|11|
|3823B1PE1|ivanova_polina|0.0399|7|
|3823B1PE3|nazarova_kseniya|0.0403|28|
|3823B1PE3|Kamalagin_artem|0.0407|19|
|3823B1PE2|kolotukhin_alexander|0.0408|10|
|3823B1PE4|krasavin_artem|0.0408|19|
|3823B1PE3|cheremkhin_andrey|0.0409|27|
|3823B1PE4|zaharov_gleb|0.0412|2|
|3823B1PE4|terekhov_dmitriy|0.0412|8|
|3823B1PE4|peryashkin_vasily|0.0413|3|
|3823B1PE4|urin_oleg|0.0413|7|
|**FAST**|**FAST**|**0.0417**|**-**|
|3823B1PE3|dorogin_vadim|0.0422|18|
|3823B1PE4|dergynov_sergey|0.0422|24|
|3823B1FI2|kruglova_alena|0.0422|5|
|3823B1PE1|morozov_nikita|0.0425|20|
|3823B1PE1|zhurin_ivan|0.0430|13|
|3823B1PE3|smetanin_dmitriy|0.0433|13|
|3823B1PE3|samoylenko_ilya|0.0434|14|
|3823B1PE3|pankov_andrey|0.0443|16|
|3823B1PE2|yushkova_polina|0.0449|19|
|3823B1PE4|kaur_alexander|0.0449|25|
|3823B1PE2|zorin_danila_artemovich|0.0498|2|
|3823B1PE3|balchunayte_zlata|0.0501|7|
|3823B1PE1|shilin_nikita|0.0503|6|
|3823B1PE2|badanov_alexandr|0.0503|22|
|3823B1PE2|romanov_rodion|0.0503|12|
|3823B1PE2|kotelnikova_anastasia|0.0505|3|
|3823B1PE1|popova_elizaveta|0.0506|14|
|3823B1PE1|golovanov_daniil|0.0506|5|
|3823B1FI1|kosolapov_vitaliy|0.0508|4|
|3823B1FI2|chyokotov_alexey|0.0508|4|
|3823B1PE2|tsyplakov_kirill|0.0511|14|
|3823B1PE4|vdovin_artem|0.0516|16|
|3823B1FI3|lifanov_kirill|0.0517|1|
|3823B1PE1|shkryleva_svetlana|0.0528|18|
|3823B1PE4|nazyrov_anvar|0.0536|18|
|3823B1PE1|chernov_timur|0.0538|11|
|3823B1PE1|tsibareva_ekaterina|0.0539|9|
|3823B1PE4|klimovich_viktor|0.0551|20|
|3823B1PE2|sinev_artem|0.0557|5|
|3823B1FI2|lobanov_dmitry|0.0560|8|
|3823B1PE3|peterson_roman|0.0561|17|
|3823B1PE4|trofimov_nikita|0.0562|14|
|3823B1PE2|klimenko_vladislav|0.0563|1|
|3823B1PE4|solonin_vladislav|0.0563|21|
|3823B1PE1|kondrashova_victoria|0.0567|8|
|3823B1PE2|shakirova_esenia|0.0569|17|
|3823B1PE4|sinev_timur|0.0572|12|
|3823B1PE4|baranov_andrey|0.0572|10|
|3823B1PE3|paramonov_leonid|0.0575|10|
|3823B1PE4|tsarkov_klim|0.0583|4|
|3823B1PE2|vlasova_arina|0.0589|21|
|**REF**|**REF**|**0.0591**|**-**|
|3823B1PE1|lazareva_ann|0.0600|10|
|3823B1PE3|afanasyev_alexandr|0.7127|6|

## 6_softmax_cuda (8192x16384 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1PE2|klimov_mikhail|0.0921|20|
|3823B1PE3|salykina_alena|0.0928|22|
|3823B1PE2|ovchinnikov_matvey|0.1138|15|
|3823B1PE1|sabirov_saveliy|0.1316|17|
|3823B1FI1|dorofeev_ivan|0.1687|1|
|3823B1PE3|ermakov_alexei|0.1948|4|
|3823B1PE2|akhmetov_daniil|0.1990|8|
|3823B1FI1|krykov_egor|0.2009|3|
|3823B1PE3|rastvorov_kirill|0.2011|5|
|3823B1PE2|yakimov_ilya|0.2037|18|
|3823B1FI2|volkov_aleksei|0.2056|6|
|3823B1PE1|morozov_nikita|0.2061|20|
|3823B1PE3|kopylov_danila|0.2072|20|
|3823B1FI1|zenin_anton|0.2073|2|
|3823B1PE1|gaivoronskiy_maxim|0.2086|19|
|3823B1PE2|zyuzin_nikita|0.2090|7|
|3823B1PE1|melnik_ivan|0.2090|15|
|3823B1PE4|karpich_ivan|0.2092|9|
|3823B1PE4|artyushkina_yulia|0.2095|23|
|3823B1PE2|viderman_aleksandra|0.2107|6|
|3823B1PE1|kulikov_denis|0.2111|21|
|3823B1PE4|dergynov_sergey|0.2119|25|
|3823B1PE4|peryashkin_vasily|0.2125|3|
|**FAST**|**FAST**|**0.2142**|**-**|
|3823B1PE1|otcheskov_semyon|0.2187|4|
|3823B1PE2|kolotukhin_alexander|0.2319|10|
|3823B1PE1|tabalaev_anton|0.2350|11|
|3823B1PE1|perepelkin_iaroslav|0.2351|3|
|3823B1PE3|borunov_vladislav|0.2365|13|
|3823B1PE2|sinev_artem|0.2370|5|
|3823B1PE2|alekseev_artemi|0.2376|16|
|3823B1PE3|buzulukski_danila|0.2383|21|
|3823B1PE2|badanov_alexandr|0.2395|22|
|3823B1PE3|bortsova_angelina|0.2396|2|
|3823B1PE4|safronov_maksim|0.2399|15|
|3823B1PE1|makoveeva_sofia|0.2402|22|
|3823B1FI2|ashihmin_daniil|0.2413|2|
|3823B1PE2|tsyplakov_kirill|0.2418|13|
|3823B1PE3|shemetov_daniil|0.2420|14|
|3823B1PE2|vasiliev_mikhail|0.2422|4|
|3823B1FI1|shelenkova_mariya|0.2424|4|
|3823B1PE3|balchunayte_zlata|0.2428|16|
|3823B1PE1|redkina_alina|0.2432|1|
|3823B1PE4|romanov_michail|0.2432|5|
|3823B1PE3|marin_lev|0.2435|3|
|3823B1PE1|shkryleva_svetlana|0.2440|18|
|3823B1PE1|rusakova_aleksandra|0.2446|2|
|3823B1FI2|smyshlaev_aleksandr|0.2449|7|
|3823B1PE3|korolev_kuzma|0.2466|8|
|3823B1PE3|dergachev_arseniy|0.2466|1|
|3823B1PE1|shilin_nikita|0.2473|6|
|3823B1PE1|ivanova_polina|0.2474|7|
|3823B1PE1|likhanov_matvey|0.2476|23|
|3823B1PE4|dilshodov_adkham|0.2476|1|
|3823B1PE4|kamaletdinov_ramzan|0.2482|18|
|3823B1PE2|yushkova_polina|0.2485|19|
|3823B1PE1|chernov_timur|0.2486|10|
|3823B1PE1|lazareva_ann|0.2489|9|
|3823B1PE3|shkenev_ilya|0.2491|11|
|3823B1FI1|shvetsova_kseniya|0.2492|6|
|3823B1PE2|posternak_alexey|0.2497|11|
|3823B1PE3|tochilin_evgeniy|0.2499|23|
|3823B1PE1|nalitov_denis|0.2500|16|
|3823B1FI2|kruglova_alena|0.2501|5|
|3823B1PE3|luchnikov_evgenii|0.2505|24|
|3823B1PE4|remizov_kirill|0.2508|6|
|3823B1PE4|nazyrov_anvar|0.2510|19|
|3823B1PE4|denisov_artem|0.2512|26|
|3823B1FI3|lifanov_kirill|0.2513|1|
|3823B1PE3|Kamalagin_artem|0.2515|19|
|3823B1PE3|iskhakov_damir|0.2518|27|
|3823B1PE3|paramonov_leonid|0.2523|9|
|3823B1PE4|vdovin_artem|0.2523|17|
|3823B1PE3|pankov_andrey|0.2548|15|
|3823B1PE3|nazarova_kseniya|0.2550|26|
|3823B1PE3|samoylenko_ilya|0.2563|12|
|3823B1PE4|terekhov_dmitriy|0.2563|7|
|3823B1PE3|cheremkhin_andrey|0.2576|25|
|3823B1PE4|sokolov_kirill|0.2587|24|
|3823B1PE4|krasavin_artem|0.2588|20|
|3823B1PE2|shakirova_esenia|0.2591|17|
|3823B1PE1|zhurin_ivan|0.2596|14|
|3823B1PE4|solonin_vladislav|0.2613|22|
|3823B1PE4|imanov_sabutay|0.2616|13|
|3823B1PE3|dorogin_vadim|0.2629|18|
|3823B1FI2|chyokotov_alexey|0.2635|4|
|3823B1PE4|muhammadkhon_isram|0.2637|11|
|3823B1PE3|batkov_filipp|0.2647|7|
|3823B1PE3|smetanin_dmitriy|0.2647|10|
|3823B1PE4|klimovich_viktor|0.2651|21|
|3823B1PE4|zaharov_gleb|0.2655|2|
|3823B1PE3|peterson_roman|0.2658|17|
|3823B1PE2|zyazeva_svetlana|0.2666|14|
|3823B1PE4|baranov_andrey|0.2670|10|
|3823B1FI2|rozenberg_alexey|0.2672|1|
|3823B1PE2|klimenko_vladislav|0.2685|1|
|3823B1PE4|sinev_timur|0.2695|12|
|**REF**|**REF**|**0.2707**|**-**|
|3823B1PE4|urin_oleg|0.2716|8|
|3823B1PE2|kotelnikova_anastasia|0.2728|3|
|3823B1PE1|kondrashova_victoria|0.2731|8|
|3823B1PE4|trofimov_nikita|0.2744|14|
|3823B1PE2|zorin_danila_artemovich|0.2745|2|
|3823B1FI1|kosolapov_vitaliy|0.2748|5|
|3823B1PE4|tsarkov_klim|0.2753|4|
|3823B1PE1|popova_elizaveta|0.2759|13|
|3823B1PE2|romanov_rodion|0.2768|12|
|3823B1PE2|vlasova_arina|0.2802|21|
|3823B1PE1|tsibareva_ekaterina|0.2809|12|
|3823B1PE4|kaur_alexander|0.2812|16|
|3823B1PE1|golovanov_daniil|0.2818|5|
|3823B1PE2|olesnitskiy_vladimir|0.2886|9|
|3823B1PE3|afanasyev_alexandr|0.2893|6|
|3823B1FI2|sannikov_ivan|0.3070|3|

## 7_layernorm_pycuda (8192x16384 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1PE1|otcheskov_semyon|0.0460|3|
|3823B1PE2|ovchinnikov_matvey|0.0920|14|
|**FAST**|**FAST**|**0.0930**|**-**|
|3823B1PE1|morozov_nikita|0.0980|20|
|3823B1PE2|klimov_mikhail|0.0980|19|
|3823B1PE3|salykina_alena|0.0980|22|
|3823B1PE2|kolotukhin_alexander|0.1000|10|
|3823B1PE3|borunov_vladislav|0.1050|17|
|3823B1PE3|kopylov_danila|0.1060|20|
|3823B1FI2|ashihmin_daniil|0.1330|2|
|3823B1PE3|buzulukski_danila|0.1350|21|
|3823B1FI1|shelenkova_mariya|0.1360|5|
|3823B1PE2|vasiliev_mikhail|0.1370|5|
|3823B1PE4|peryashkin_vasily|0.1370|3|
|3823B1PE4|dergynov_sergey|0.1370|25|
|3823B1FI2|volkov_aleksei|0.1380|6|
|3823B1PE1|makoveeva_sofia|0.1390|22|
|3823B1FI3|lifanov_kirill|0.1390|1|
|3823B1PE2|zyazeva_svetlana|0.1400|13|
|3823B1PE4|artyushkina_yulia|0.1400|22|
|3823B1PE4|sokolov_kirill|0.1410|23|
|3823B1PE1|perepelkin_iaroslav|0.1420|4|
|3823B1PE1|ivanova_polina|0.1420|7|
|3823B1PE3|iskhakov_damir|0.1420|24|
|3823B1PE4|dilshodov_adkham|0.1440|1|
|3823B1PE1|tabalaev_anton|0.1450|14|
|3823B1PE2|posternak_alexey|0.1450|11|
|3823B1PE2|yakimov_ilya|0.1450|17|
|3823B1PE3|shemetov_daniil|0.1450|13|
|3823B1FI1|dorofeev_ivan|0.1450|1|
|3823B1PE1|rusakova_aleksandra|0.1460|2|
|3823B1PE1|popova_elizaveta|0.1460|13|
|3823B1PE1|likhanov_matvey|0.1460|23|
|3823B1PE2|yushkova_polina|0.1460|18|
|3823B1PE4|muhammadkhon_isram|0.1460|11|
|3823B1PE4|remizov_kirill|0.1460|13|
|3823B1PE2|akhmetov_daniil|0.1470|8|
|3823B1PE1|nalitov_denis|0.1480|16|
|3823B1PE2|viderman_aleksandra|0.1480|6|
|3823B1PE1|gaivoronskiy_maxim|0.1490|19|
|3823B1PE1|kulikov_denis|0.1490|21|
|3823B1PE3|paramonov_leonid|0.1490|9|
|3823B1PE3|shkenev_ilya|0.1490|11|
|3823B1PE4|karpich_ivan|0.1490|5|
|3823B1PE1|chernov_timur|0.1500|10|
|3823B1PE1|sabirov_saveliy|0.1500|17|
|3823B1PE3|tochilin_evgeniy|0.1500|23|
|3823B1FI2|kruglova_alena|0.1500|5|
|3823B1PE4|solonin_vladislav|0.1500|21|
|3823B1PE1|redkina_alina|0.1510|1|
|3823B1PE2|alekseev_artemi|0.1510|15|
|3823B1PE3|rastvorov_kirill|0.1510|5|
|3823B1FI1|zenin_anton|0.1510|2|
|3823B1PE4|klimovich_viktor|0.1510|20|
|3823B1PE1|shilin_nikita|0.1520|5|
|3823B1PE2|kotelnikova_anastasia|0.1520|3|
|3823B1PE3|korolev_kuzma|0.1520|8|
|3823B1PE3|dergachev_arseniy|0.1540|1|
|3823B1PE3|nazarova_kseniya|0.1540|26|
|3823B1PE1|melnik_ivan|0.1560|15|
|3823B1PE4|safronov_maksim|0.1560|12|
|3823B1PE3|bortsova_angelina|0.1570|2|
|3823B1PE3|peterson_roman|0.1570|16|
|3823B1PE3|marin_lev|0.1580|3|
|3823B1PE4|krasavin_artem|0.1590|19|
|3823B1PE4|zaharov_gleb|0.1610|24|
|3823B1PE1|golovanov_daniil|0.1640|8|
|3823B1PE2|shakirova_esenia|0.1640|16|
|3823B1PE4|denisov_artem|0.1650|26|
|3823B1PE3|balchunayte_zlata|0.1660|15|
|3823B1PE3|smetanin_dmitriy|0.1670|10|
|3823B1PE4|imanov_sabutay|0.1670|9|
|3823B1FI2|chyokotov_alexey|0.1680|4|
|3823B1PE3|ermakov_alexei|0.1690|4|
|3823B1FI1|kosolapov_vitaliy|0.1690|4|
|3823B1PE4|nazyrov_anvar|0.1690|18|
|3823B1FI2|smyshlaev_aleksandr|0.1720|7|
|3823B1PE4|kaur_alexander|0.1720|15|
|3823B1PE2|klimenko_vladislav|0.1730|1|
|3823B1PE2|zorin_danila_artemovich|0.1740|2|
|3823B1PE2|zyuzin_nikita|0.1740|7|
|**REF**|**REF**|**0.1740**|**-**|
|3823B1PE3|dorogin_vadim|0.1750|18|
|3823B1PE4|tsarkov_klim|0.1750|2|
|3823B1PE2|olesnitskiy_vladimir|0.1760|9|
|3823B1PE2|romanov_rodion|0.1760|12|
|3823B1PE1|zhurin_ivan|0.1780|12|
|3823B1PE3|batkov_filipp|0.1780|6|
|3823B1PE3|pankov_andrey|0.1780|14|
|3823B1PE4|trofimov_nikita|0.1780|14|
|3823B1PE4|sinev_timur|0.1800|8|
|3823B1PE1|tsibareva_ekaterina|0.1810|11|
|3823B1PE4|vdovin_artem|0.1820|17|
|3823B1PE4|urin_oleg|0.1840|7|
|3823B1FI1|krykov_egor|0.1870|3|
|3823B1PE3|Kamalagin_artem|0.1880|19|
|3823B1FI2|rozenberg_alexey|0.1910|1|
|3823B1PE4|kamaletdinov_ramzan|0.1910|16|
|3823B1PE2|sinev_artem|0.1980|4|
|3823B1FI1|shvetsova_kseniya|0.2000|6|
|3823B1PE3|samoylenko_ilya|0.2040|12|
|3823B1PE1|lazareva_ann|0.2180|9|
|3823B1PE4|romanov_michail|0.2190|6|
|3823B1PE2|vlasova_arina|0.2250|20|
|3823B1PE3|afanasyev_alexandr|0.2430|7|
|3823B1PE1|kondrashova_victoria|0.2490|6|
|3823B1PE4|baranov_andrey|0.2880|10|
|3823B1PE3|cheremkhin_andrey|0.3180|25|
|3823B1PE4|terekhov_dmitriy|0.3640|4|
|3823B1PE1|shkryleva_svetlana|0.4370|18|
|3823B1FI2|sannikov_ivan|0.4570|3|
|3823B1PE2|tsyplakov_kirill|RUN FAILED|-|
|3823B1PE2|badanov_alexandr|RUN FAILED|-|
|3823B1PE3|luchnikov_evgenii|RUN FAILED|-|

## 8_gelu_ocl (134217728 elements)
|Group|Name|Result|Rank|
|-----|----|------|----|
|3823B1PE2|klimov_mikhail|0.1106|20|
|3823B1PE3|salykina_alena|0.1143|24|
|3823B1PE2|ovchinnikov_matvey|0.1249|15|
|3823B1FI1|shelenkova_mariya|0.1444|5|
|3823B1PE3|borunov_vladislav|0.1485|22|
|3823B1PE1|sabirov_saveliy|0.1535|17|
|3823B1PE2|viderman_aleksandra|0.1932|5|
|3823B1FI1|dorofeev_ivan|0.1984|2|
|3823B1PE2|akhmetov_daniil|0.1986|7|
|3823B1PE3|ermakov_alexei|0.2011|4|
|3823B1PE2|zyuzin_nikita|0.2012|6|
|3823B1PE3|kopylov_danila|0.2029|19|
|3823B1PE1|kulikov_denis|0.2033|21|
|**FAST**|**FAST**|**0.2036**|**-**|
|3823B1PE4|muhammadkhon_isram|0.2042|10|
|3823B1FI1|krykov_egor|0.2045|3|
|3823B1FI1|zenin_anton|0.2050|1|
|3823B1PE2|yakimov_ilya|0.2063|18|
|3823B1PE3|rastvorov_kirill|0.2091|5|
|3823B1PE4|karpich_ivan|0.2102|5|
|3823B1FI2|volkov_aleksei|0.2106|5|
|3823B1PE4|sokolov_kirill|0.2331|25|
|3823B1FI2|sannikov_ivan|0.2337|2|
|3823B1PE1|likhanov_matvey|0.2345|22|
|3823B1PE3|balchunayte_zlata|0.2367|15|
|3823B1PE4|peryashkin_vasily|0.2377|3|
|3823B1PE1|tabalaev_anton|0.2381|14|
|3823B1PE3|dergachev_arseniy|0.2382|1|
|3823B1PE1|rusakova_aleksandra|0.2386|2|
|3823B1FI3|lifanov_kirill|0.2386|1|
|3823B1PE2|posternak_alexey|0.2392|13|
|3823B1FI1|shvetsova_kseniya|0.2393|6|
|3823B1PE1|shkryleva_svetlana|0.2396|18|
|3823B1PE2|zyazeva_svetlana|0.2397|14|
|3823B1PE3|samoylenko_ilya|0.2398|12|
|3823B1PE4|dilshodov_adkham|0.2399|1|
|3823B1PE4|safronov_maksim|0.2408|11|
|3823B1PE2|vasiliev_mikhail|0.2410|4|
|3823B1PE4|remizov_kirill|0.2412|12|
|3823B1PE3|korolev_kuzma|0.2414|8|
|3823B1PE1|zhurin_ivan|0.2416|11|
|3823B1PE2|badanov_alexandr|0.2418|22|
|3823B1PE3|tochilin_evgeniy|0.2419|21|
|3823B1FI2|ashihmin_daniil|0.2420|3|
|3823B1FI1|kosolapov_vitaliy|0.2426|4|
|3823B1PE4|vdovin_artem|0.2427|15|
|3823B1PE1|melnik_ivan|0.2435|15|
|3823B1PE1|gaivoronskiy_maxim|0.2438|19|
|3823B1PE1|otcheskov_semyon|0.2442|3|
|3823B1PE4|urin_oleg|0.2444|13|
|3823B1PE4|imanov_sabutay|0.2448|8|
|3823B1PE2|olesnitskiy_vladimir|0.2454|8|
|3823B1PE3|marin_lev|0.2457|3|
|3823B1PE2|kolotukhin_alexander|0.2461|9|
|3823B1PE3|shkenev_ilya|0.2461|11|
|3823B1PE4|zaharov_gleb|0.2465|23|
|3823B1PE2|klimenko_vladislav|0.2468|1|
|3823B1PE1|tsibareva_ekaterina|0.2472|12|
|3823B1PE1|perepelkin_iaroslav|0.2472|4|
|3823B1PE1|nalitov_denis|0.2476|16|
|3823B1PE4|dergynov_sergey|0.2476|24|
|3823B1PE3|buzulukski_danila|0.2480|20|
|3823B1PE1|popova_elizaveta|0.2481|13|
|3823B1PE3|shemetov_daniil|0.2483|13|
|3823B1PE1|ivanova_polina|0.2485|7|
|3823B1PE4|krasavin_artem|0.2485|17|
|3823B1PE4|trofimov_nikita|0.2487|18|
|3823B1PE4|nazyrov_anvar|0.2491|16|
|3823B1PE2|alekseev_artemi|0.2494|16|
|3823B1PE3|cheremkhin_andrey|0.2497|26|
|3823B1PE1|redkina_alina|0.2500|1|
|3823B1PE4|romanov_michail|0.2502|6|
|3823B1PE1|lazareva_ann|0.2509|8|
|3823B1PE2|kotelnikova_anastasia|0.2514|2|
|3823B1PE4|kamaletdinov_ramzan|0.2516|14|
|3823B1FI2|smyshlaev_aleksandr|0.2516|7|
|3823B1PE3|luchnikov_evgenii|0.2518|25|
|3823B1PE2|yushkova_polina|0.2524|19|
|3823B1PE3|iskhakov_damir|0.2524|23|
|3823B1PE1|chernov_timur|0.2530|10|
|3823B1PE1|golovanov_daniil|0.2535|5|
|3823B1PE2|sinev_artem|0.2536|12|
|3823B1PE3|batkov_filipp|0.2548|7|
|3823B1PE3|dorogin_vadim|0.2551|17|
|3823B1PE3|bortsova_angelina|0.2561|2|
|3823B1FI2|kruglova_alena|0.2567|6|
|3823B1PE3|Kamalagin_artem|0.2569|18|
|3823B1PE1|shilin_nikita|0.2573|9|
|3823B1PE2|romanov_rodion|0.2599|10|
|3823B1FI2|rozenberg_alexey|0.2637|1|
|3823B1PE2|vlasova_arina|0.2693|21|
|3823B1PE4|terekhov_dmitriy|0.2737|4|
|3823B1PE4|tsarkov_klim|0.2764|2|
|3823B1PE1|morozov_nikita|0.2832|20|
|3823B1PE3|peterson_roman|0.2892|16|
|3823B1PE4|baranov_andrey|0.2979|9|
|**REF**|**REF**|**0.3289**|**-**|
|3823B1PE3|smetanin_dmitriy|0.4101|10|
|3823B1PE4|solonin_vladislav|0.4316|20|
|3823B1PE1|kondrashova_victoria|0.4422|6|
|3823B1PE2|tsyplakov_kirill|0.4435|11|
|3823B1PE3|paramonov_leonid|0.4445|9|
|3823B1PE3|pankov_andrey|0.4485|14|
|3823B1PE3|nazarova_kseniya|0.4487|27|
|3823B1PE4|klimovich_viktor|0.4490|19|
|3823B1PE4|kaur_alexander|0.4491|22|
|3823B1PE3|afanasyev_alexandr|0.4589|6|
|3823B1PE2|zorin_danila_artemovich|0.4599|3|
|3823B1PE4|sinev_timur|0.4601|7|
|3823B1PE2|shakirova_esenia|0.4606|17|
|3823B1FI2|chyokotov_alexey|0.4624|4|
|3823B1PE4|artyushkina_yulia|0.4662|21|
|3823B1PE1|makoveeva_sofia|TEST FAILED|-|
|3823B1PE4|denisov_artem|TEST FAILED|-|

# Tasks Done
## 3823B1FI1
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1FI1|dorofeev_ivan|**8/8**|**501**|
|3823B1FI1|kosolapov_vitaliy|**8/8**|**454**|
|3823B1FI1|krykov_egor|**8/8**|**476**|
|3823B1FI1|shelenkova_mariya|7/8|405|
|3823B1FI1|shvetsova_kseniya|**8/8**|**450**|
|3823B1FI1|zenin_anton|**8/8**|**492**|

Passed: 5

## 3823B1FI2
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1FI2|ashihmin_daniil|**8/8**|**482**|
|3823B1FI2|chyokotov_alexey|**8/8**|**455**|
|3823B1FI2|kruglova_alena|**8/8**|**450**|
|3823B1FI2|lobanov_dmitry|5/8|254|
|3823B1FI2|rozenberg_alexey|**8/8**|**475**|
|3823B1FI2|sannikov_ivan|**8/8**|**467**|
|3823B1FI2|smyshlaev_aleksandr|**8/8**|**438**|
|3823B1FI2|volkov_aleksei|**8/8**|**477**|

Passed: 7

## 3823B1FI3
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1FI3|lifanov_kirill|**8/8**|**512**|

Passed: 1

## 3823B1PE1
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1PE1|chernov_timur|**8/8**|**278**|
|3823B1PE1|gaivoronskiy_maxim|**8/8**|**327**|
|3823B1PE1|golovanov_daniil|**8/8**|**326**|
|3823B1PE1|ivanova_polina|**8/8**|**356**|
|3823B1PE1|kondrashova_victoria|**8/8**|**314**|
|3823B1PE1|kulikov_denis|**8/8**|**291**|
|3823B1PE1|lazareva_ann|**8/8**|**313**|
|3823B1PE1|likhanov_matvey|**8/8**|**257**|
|3823B1PE1|makoveeva_sofia|7/8|287|
|3823B1PE1|melnik_ivan|**8/8**|**358**|
|3823B1PE1|morozov_nikita|**8/8**|**311**|
|3823B1PE1|nalitov_denis|**8/8**|**291**|
|3823B1PE1|otcheskov_semyon|**8/8**|**425**|
|3823B1PE1|perepelkin_iaroslav|**8/8**|**426**|
|3823B1PE1|popova_elizaveta|**8/8**|**285**|
|3823B1PE1|redkina_alina|**8/8**|**421**|
|3823B1PE1|rusakova_aleksandra|**8/8**|**422**|
|3823B1PE1|sabirov_saveliy|**8/8**|**358**|
|3823B1PE1|shilin_nikita|**8/8**|**402**|
|3823B1PE1|shkryleva_svetlana|**8/8**|**259**|
|3823B1PE1|tabalaev_anton|**8/8**|**363**|
|3823B1PE1|tsibareva_ekaterina|**8/8**|**321**|
|3823B1PE1|zhurin_ivan|**8/8**|**317**|

Passed: 22

## 3823B1PE2
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1PE2|akhmetov_daniil|**8/8**|**411**|
|3823B1PE2|alekseev_artemi|**8/8**|**286**|
|3823B1PE2|badanov_alexandr|7/8|190|
|3823B1PE2|klimenko_vladislav|**8/8**|**391**|
|3823B1PE2|klimov_mikhail|**8/8**|**350**|
|3823B1PE2|kolotukhin_alexander|**8/8**|**396**|
|3823B1PE2|kotelnikova_anastasia|**8/8**|**378**|
|3823B1PE2|olesnitskiy_vladimir|**8/8**|**347**|
|3823B1PE2|ovchinnikov_matvey|**8/8**|**397**|
|3823B1PE2|posternak_alexey|**8/8**|**370**|
|3823B1PE2|romanov_rodion|**8/8**|**280**|
|3823B1PE2|shakirova_esenia|**8/8**|**296**|
|3823B1PE2|sinev_artem|**8/8**|**383**|
|3823B1PE2|tsyplakov_kirill|7/8|286|
|3823B1PE2|vasiliev_mikhail|**8/8**|**432**|
|3823B1PE2|viderman_aleksandra|**8/8**|**443**|
|3823B1PE2|vlasova_arina|**8/8**|**215**|
|3823B1PE2|yakimov_ilya|**8/8**|**302**|
|3823B1PE2|yushkova_polina|**8/8**|**289**|
|3823B1PE2|zorin_danila_artemovich|**8/8**|**362**|
|3823B1PE2|zyazeva_svetlana|**8/8**|**324**|
|3823B1PE2|zyuzin_nikita|**8/8**|**394**|

Passed: 20

## 3823B1PE3
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1PE3|;uchninkov_evgeniy|2/8|55|
|3823B1PE3|Kamalagin_artem|**8/8**|**234**|
|3823B1PE3|afanasyev_alexandr|**8/8**|**274**|
|3823B1PE3|balchunayte_zlata|**8/8**|**301**|
|3823B1PE3|batkov_filipp|**8/8**|**340**|
|3823B1PE3|bortsova_angelina|**8/8**|**415**|
|3823B1PE3|borunov_vladislav|**8/8**|**380**|
|3823B1PE3|buzulukski_danila|**8/8**|**292**|
|3823B1PE3|cheremkhin_andrey|**8/8**|**142**|
|3823B1PE3|dergachev_arseniy|**8/8**|**450**|
|3823B1PE3|dorogin_vadim|**8/8**|**230**|
|3823B1PE3|ermakov_alexei|**8/8**|**435**|
|3823B1PE3|iskhakov_damir|**8/8**|**249**|
|3823B1PE3|kopylov_danila|**8/8**|**341**|
|3823B1PE3|korolev_kuzma|**8/8**|**339**|
|3823B1PE3|luchnikov_evgenii|7/8|173|
|3823B1PE3|luchnikov_evgeniy|1/8|13|
|3823B1PE3|marin_lev|**8/8**|**426**|
|3823B1PE3|nazarova_kseniya|**8/8**|**170**|
|3823B1PE3|pankov_andrey|**8/8**|**248**|
|3823B1PE3|paramonov_leonid|**8/8**|**260**|
|3823B1PE3|peterson_roman|**8/8**|**224**|
|3823B1PE3|rastvorov_kirill|**8/8**|**441**|
|3823B1PE3|salykina_alena|**8/8**|**338**|
|3823B1PE3|samoylenko_ilya|**8/8**|**264**|
|3823B1PE3|shemetov_daniil|**8/8**|**353**|
|3823B1PE3|shkenev_ilya|**8/8**|**324**|
|3823B1PE3|smetanin_dmitriy|**8/8**|**271**|
|3823B1PE3|tochilin_evgeniy|**8/8**|**244**|

Passed: 26

## 3823B1PE4
|Group|Name|Passed|Score|
|-----|----|------|-----|
|3823B1PE4|artyushkina_yulia|**8/8**|**250**|
|3823B1PE4|baranov_andrey|**8/8**|**302**|
|3823B1PE4|denisov_artem|7/8|227|
|3823B1PE4|dergynov_sergey|**8/8**|**247**|
|3823B1PE4|dilshodov_adkham|**8/8**|**484**|
|3823B1PE4|imanov_sabutay|**8/8**|**315**|
|3823B1PE4|kamaletdinov_ramzan|**8/8**|**288**|
|3823B1PE4|karpich_ivan|**8/8**|**433**|
|3823B1PE4|kaur_alexander|**8/8**|**195**|
|3823B1PE4|klimovich_viktor|**8/8**|**241**|
|3823B1PE4|krasavin_artem|**8/8**|**281**|
|3823B1PE4|muhammadkhon_isram|**8/8**|**355**|
|3823B1PE4|nazyrov_anvar|**8/8**|**262**|
|3823B1PE4|peryashkin_vasily|**8/8**|**438**|
|3823B1PE4|remizov_kirill|**8/8**|**440**|
|3823B1PE4|romanov_michail|**8/8**|**363**|
|3823B1PE4|safronov_maksim|**8/8**|**338**|
|3823B1PE4|sinev_timur|**8/8**|**263**|
|3823B1PE4|sokolov_kirill|**8/8**|**273**|
|3823B1PE4|solonin_vladislav|**8/8**|**217**|
|3823B1PE4|terekhov_dmitriy|**8/8**|**341**|
|3823B1PE4|trofimov_nikita|**8/8**|**276**|
|3823B1PE4|tsarkov_klim|**8/8**|**328**|
|3823B1PE4|urin_oleg|**8/8**|**313**|
|3823B1PE4|vdovin_artem|**8/8**|**286**|
|3823B1PE4|zaharov_gleb|**8/8**|**342**|

Passed: 25

**Total Passed: 106**

---
*Maximum Score: 512 (64 per task)*
