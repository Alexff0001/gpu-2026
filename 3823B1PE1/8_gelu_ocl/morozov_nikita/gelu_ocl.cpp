#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

static constexpr char GELU_KERNEL[] = R"CLC(
__kernel void GeluKernel(__global float* data, const ulong count)
{
    const float SQRT_2_DIV_PI = 0.7978845608028654f;
    const float GELU_CONST = 0.044715f;
    const size_t first = get_global_id(0) * 4;

    if (first + 3 < count)
    {
        const float4 num = vload4(0, data + first);
        const float4 gelu_tanh = tanh(SQRT_2_DIV_PI * (num + GELU_CONST * num * num * num));
        vstore4((0.5f * num) * (1.0f + gelu_tanh), 0, data + first);
    }
    else
    {
        for (size_t i = first; i < count; ++i)
        {
            const float num = data[i];
            const float gelu_tanh = tanh(SQRT_2_DIV_PI * (num + GELU_CONST * num * num * num));
            data[i] = (0.5f * num) * (1.0f + gelu_tanh);
        }
    }
}
)CLC";

static void CheckOpenCL(cl_int status)
{
    if (status != CL_SUCCESS)
    {
        throw std::runtime_error("OpenCL error " + std::to_string(status));
    }
}

namespace
{
constexpr std::size_t CHUNK_SIZE = 4 * 1024 * 1024; // 16 MiB per buffer
constexpr int QUEUE_COUNT = 3;

struct Slot
{
    cl_command_queue queue = nullptr;
    cl_mem data = nullptr;
    float* host = nullptr;
    std::size_t capacity = 0;

    ~Slot()
    {
        if (queue)
        {
            if (host)
            {
                clEnqueueUnmapMemObject(queue, data, host, 0, nullptr, nullptr);
            }
            clFinish(queue);
            clReleaseCommandQueue(queue);
        }
        if (data)
        {
            clReleaseMemObject(data);
        }
    }
};

struct GeluWorkspace
{
    int platform = -1;
    cl_context context = nullptr;
    Slot slots[QUEUE_COUNT];
    cl_device_id device = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;

    ~GeluWorkspace()
    {
        if (kernel)
        {
            clReleaseKernel(kernel);
        }
        if (program)
        {
            clReleaseProgram(program);
        }
        if (context)
        {
            clReleaseContext(context);
        }
    }

    void Init(int platform_index)
    {
        cl_uint platform_count = 0;
        CheckOpenCL(clGetPlatformIDs(0, nullptr, &platform_count));
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_count)
        {
            throw std::out_of_range("OpenCL platform index is out of range");
        }

        std::vector<cl_platform_id> platforms(platform_count);
        CheckOpenCL(clGetPlatformIDs(platform_count, platforms.data(), nullptr));

        CheckOpenCL(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));

        cl_int status = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        CheckOpenCL(status);
        const char* source = GELU_KERNEL;
        program = clCreateProgramWithSource(context, 1, &source, nullptr, &status);
        CheckOpenCL(status);
        CheckOpenCL(clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr));
        kernel = clCreateKernel(program, "GeluKernel", &status);
        CheckOpenCL(status);

        platform = platform_index;
    }

    void InitSlot(Slot& slot, std::size_t bytes)
    {
        cl_int status = CL_SUCCESS;
        if (!slot.queue)
        {
            slot.queue = clCreateCommandQueue(context, device, 0, &status);
            CheckOpenCL(status);
        }
        if (bytes > slot.capacity)
        {
            cl_mem data = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
            CheckOpenCL(status);
            if (slot.data)
            {
                clReleaseMemObject(slot.data);
            }
            slot.data = data;
            slot.capacity = bytes;
        }
    }
};

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform)
{
    if (input.empty())
    {
        return {};
    }

    static thread_local std::unique_ptr<GeluWorkspace> workspace;
    if (!workspace || workspace->platform != platform)
    {
        auto next = std::make_unique<GeluWorkspace>();
        next->Init(platform);
        workspace = std::move(next);
    }

    std::vector<float> res;
    res.reserve(input.size());
    const std::size_t parts = (input.size() + CHUNK_SIZE - 1) / CHUNK_SIZE;
    try
    {
        // A mapped result is ready once its queue finishes. Unmap before reusing it.
        for (std::size_t i = 0; i < parts + QUEUE_COUNT; ++i)
        {
            Slot& slot = workspace->slots[i % QUEUE_COUNT];
            if (i >= QUEUE_COUNT)
            {
                CheckOpenCL(clFinish(slot.queue));
                const std::size_t size = std::min(CHUNK_SIZE, input.size() - res.size());
                res.insert(res.end(), slot.host, slot.host + size);
                CheckOpenCL(clEnqueueUnmapMemObject(slot.queue, slot.data, slot.host, 0, nullptr, nullptr));
                slot.host = nullptr;
            }
            if (i < parts)
            {
                const std::size_t start = i * CHUNK_SIZE;
                const cl_ulong count = std::min(CHUNK_SIZE, input.size() - start);
                const std::size_t bytes = count * sizeof(float);
                const std::size_t work_items = (count + 3) / 4;

                workspace->InitSlot(slot, bytes);
                CheckOpenCL(clSetKernelArg(workspace->kernel, 0, sizeof(cl_mem), &slot.data));
                CheckOpenCL(clSetKernelArg(workspace->kernel, 1, sizeof(count), &count));
                CheckOpenCL(clEnqueueWriteBuffer(slot.queue, slot.data, CL_FALSE, 0, bytes,
                                                 input.data() + start, 0, nullptr, nullptr));
                CheckOpenCL(clEnqueueNDRangeKernel(slot.queue, workspace->kernel, 1, nullptr,
                                                   &work_items, nullptr, 0, nullptr, nullptr));
                cl_int status = CL_SUCCESS;
                slot.host = static_cast<float*>(clEnqueueMapBuffer(slot.queue, slot.data, CL_FALSE,
                                                 CL_MAP_READ, 0, bytes, 0, nullptr, nullptr, &status));
                CheckOpenCL(status);
                CheckOpenCL(clFlush(slot.queue));
            }
        }
    }
    catch (...)
    {
        // Finish outstanding non-blocking writes while input is still alive.
        workspace.reset();
        throw;
    }

    return res;
}
