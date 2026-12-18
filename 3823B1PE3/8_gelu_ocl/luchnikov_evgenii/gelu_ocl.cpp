#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstddef>
#include <vector>

namespace {

const char* kIskhodnikYadra = R"CLC(
__kernel void gelu_vektor4(__global float4* dannye, const ulong chislo_vektorov) {
    const ulong indeks = get_global_id(0);
    if (indeks < chislo_vektorov) {
        const float4 x = dannye[indeks];
        // GELU через сигмоиду: 0.5*x*(1+tanh(z)) = x / (1 + exp(-2z))
        // где z = sqrt(2/pi)*(x + 0.044715*x^3)
        // -2z = -1.5957691216 * x * (1 + 0.044715*x*x)
        const float4 argument = -1.5957691216f * x * (1.0f + 0.044715f * x * x);
        dannye[indeks] = x / (1.0f + exp(argument));
    }
}

__kernel void gelu_hvost(__global float* dannye, const ulong nachalo, const ulong vsego) {
    const ulong indeks = nachalo + get_global_id(0);
    if (indeks < vsego) {
        const float x = dannye[indeks];
        const float argument = -1.5957691216f * x * (1.0f + 0.044715f * x * x);
        dannye[indeks] = x / (1.0f + exp(argument));
    }
}
)CLC";

class KontekstOCL {
public:
    int tekushchaya_platforma = -1;
    cl_context kontekst = nullptr;
    cl_command_queue ochered = nullptr;
    cl_program programma = nullptr;
    cl_kernel yadro_vektor4 = nullptr;
    cl_kernel yadro_hvost = nullptr;
    cl_mem bufer = nullptr;
    std::size_t emkost_bayt = 0;

    bool Inicializirovat(int nomer_platformy) {
        if (kontekst != nullptr && tekushchaya_platforma == nomer_platformy) {
            return true;
        }
        Osvobodit();

        cl_uint chislo_platform = 0;
        if (clGetPlatformIDs(0, nullptr, &chislo_platform) != CL_SUCCESS ||
            chislo_platform == 0 ||
            nomer_platformy < 0 ||
            static_cast<cl_uint>(nomer_platformy) >= chislo_platform) {
            return false;
        }

        std::vector<cl_platform_id> platformy(chislo_platform);
        clGetPlatformIDs(chislo_platform, platformy.data(), nullptr);
        cl_platform_id vybrannaya_platforma = platformy[nomer_platformy];

        cl_uint chislo_ustroystv = 0;
        cl_device_type tip_ustroystva = CL_DEVICE_TYPE_GPU;
        if (clGetDeviceIDs(vybrannaya_platforma, tip_ustroystva, 0, nullptr, &chislo_ustroystv) != CL_SUCCESS ||
            chislo_ustroystv == 0) {
            tip_ustroystva = CL_DEVICE_TYPE_ALL;
            if (clGetDeviceIDs(vybrannaya_platforma, tip_ustroystva, 0, nullptr, &chislo_ustroystv) != CL_SUCCESS ||
                chislo_ustroystv == 0) {
                return false;
            }
        }

        std::vector<cl_device_id> ustroystva(chislo_ustroystv);
        clGetDeviceIDs(vybrannaya_platforma, tip_ustroystva, chislo_ustroystv, ustroystva.data(), nullptr);
        cl_device_id ustroystvo = ustroystva[0];

        cl_int oshibka = CL_SUCCESS;
        kontekst = clCreateContext(nullptr, 1, &ustroystvo, nullptr, nullptr, &oshibka);
        if (oshibka != CL_SUCCESS) {
            return false;
        }

        ochered = clCreateCommandQueue(kontekst, ustroystvo, 0, &oshibka);
        if (oshibka != CL_SUCCESS) {
            Osvobodit();
            return false;
        }

        programma = clCreateProgramWithSource(kontekst, 1, &kIskhodnikYadra, nullptr, &oshibka);
        if (oshibka != CL_SUCCESS) {
            Osvobodit();
            return false;
        }

        if (clBuildProgram(programma, 1, &ustroystvo, nullptr, nullptr, nullptr) != CL_SUCCESS) {
            Osvobodit();
            return false;
        }

        yadro_vektor4 = clCreateKernel(programma, "gelu_vektor4", &oshibka);
        yadro_hvost = clCreateKernel(programma, "gelu_hvost", &oshibka);
        if (oshibka != CL_SUCCESS) {
            Osvobodit();
            return false;
        }

        tekushchaya_platforma = nomer_platformy;
        return true;
    }

    cl_mem PoluchitBufer(std::size_t trebuetsya_bayt) {
        if (trebuetsya_bayt > emkost_bayt) {
            if (bufer != nullptr) {
                clReleaseMemObject(bufer);
            }
            cl_int oshibka = CL_SUCCESS;
            bufer = clCreateBuffer(kontekst, CL_MEM_READ_WRITE, trebuetsya_bayt, nullptr, &oshibka);
            emkost_bayt = (oshibka == CL_SUCCESS) ? trebuetsya_bayt : 0;
        }
        return bufer;
    }

    void Osvobodit() {
        if (bufer != nullptr) {
            clReleaseMemObject(bufer);
            bufer = nullptr;
            emkost_bayt = 0;
        }
        if (yadro_vektor4 != nullptr) {
            clReleaseKernel(yadro_vektor4);
            yadro_vektor4 = nullptr;
        }
        if (yadro_hvost != nullptr) {
            clReleaseKernel(yadro_hvost);
            yadro_hvost = nullptr;
        }
        if (programma != nullptr) {
            clReleaseProgram(programma);
            programma = nullptr;
        }
        if (ochered != nullptr) {
            clReleaseCommandQueue(ochered);
            ochered = nullptr;
        }
        if (kontekst != nullptr) {
            clReleaseContext(kontekst);
            kontekst = nullptr;
        }
        tekushchaya_platforma = -1;
    }

    ~KontekstOCL() {
        Osvobodit();
    }
};

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const std::size_t razmer = input.size();
    if (razmer == 0) {
        return {};
    }

    static KontekstOCL kontekst;
    if (!kontekst.Inicializirovat(platform)) {
        return {};
    }

    const std::size_t razmer_bayt = razmer * sizeof(float);
    cl_mem dannye_ustroystvo = kontekst.PoluchitBufer(razmer_bayt);

    clEnqueueWriteBuffer(kontekst.ochered, dannye_ustroystvo, CL_FALSE, 0,
                         razmer_bayt, input.data(), 0, nullptr, nullptr);

    const cl_ulong chislo_vektorov = static_cast<cl_ulong>(razmer / 4);
    if (chislo_vektorov > 0) {
        clSetKernelArg(kontekst.yadro_vektor4, 0, sizeof(cl_mem), &dannye_ustroystvo);
        clSetKernelArg(kontekst.yadro_vektor4, 1, sizeof(cl_ulong), &chislo_vektorov);

        const std::size_t lokalnyy_razmer = 256;
        const std::size_t globalnyy_razmer =
            ((static_cast<std::size_t>(chislo_vektorov) + lokalnyy_razmer - 1) / lokalnyy_razmer) * lokalnyy_razmer;
        clEnqueueNDRangeKernel(kontekst.ochered, kontekst.yadro_vektor4, 1, nullptr,
                               &globalnyy_razmer, &lokalnyy_razmer, 0, nullptr, nullptr);
    }

    const cl_ulong nachalo_hvosta = chislo_vektorov * 4;
    if (nachalo_hvosta < razmer) {
        const cl_ulong vsego = static_cast<cl_ulong>(razmer);
        clSetKernelArg(kontekst.yadro_hvost, 0, sizeof(cl_mem), &dannye_ustroystvo);
        clSetKernelArg(kontekst.yadro_hvost, 1, sizeof(cl_ulong), &nachalo_hvosta);
        clSetKernelArg(kontekst.yadro_hvost, 2, sizeof(cl_ulong), &vsego);

        const std::size_t chislo_hvosta = static_cast<std::size_t>(vsego - nachalo_hvosta);
        clEnqueueNDRangeKernel(kontekst.ochered, kontekst.yadro_hvost, 1, nullptr,
                               &chislo_hvosta, nullptr, 0, nullptr, nullptr);
    }

    std::vector<float> rezultat(razmer);

    clEnqueueReadBuffer(kontekst.ochered, dannye_ustroystvo, CL_TRUE, 0,
                        razmer_bayt, rezultat.data(), 0, nullptr, nullptr);

    return rezultat;
}