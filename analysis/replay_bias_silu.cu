// Optional ONNX Runtime CUDA operators for the release's pose and ball models.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <cuda_fp16.h>
#include <limits>
#include <new>

namespace {
#include "replay_pose_inputs.cuh"

__global__ void bias_silu(const half2* x, const half* bias, half2* out,
                          int pairs_per_plane, int channels) {
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= pairs_per_plane) return;
    const int i = blockIdx.y * pairs_per_plane + offset;
    const half2 v = __hadd2(x[i], __half2half2(bias[blockIdx.y % channels]));

    // Match the CUDA QuickGelu(alpha=1) rounding at each step, including
    // the subtraction for negative inputs. A float sigmoid changes scores.
    const half2 one = __float2half2_rn(1);
    const half2 p = h2rcp(__hadd2(one, h2exp(__hneg2(__habs2(v)))));
    const half2 q = __hsub2(one, p);
    const half zero = __float2half(0);
    out[i] = __hmul2(v, __halves2half2(v.x >= zero ? p.x : q.x, v.y >= zero ? p.y : q.y));
}

struct Kernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x = ctx.GetInput(0), bias = ctx.GetInput(1);
            auto info = x.GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            if (shape.size() != 4 || !info.GetElementCount() ||
                info.GetElementCount() > std::numeric_limits<int>::max() ||
                (shape[2] * shape[3]) % 2 || shape[0] * shape[1] > 65535 ||
                bias.GetTensorTypeAndShapeInfo().GetShape() !=
                    std::vector<int64_t>{1, shape[1], 1, 1}) {
                return Ort::Status("Expected even NCHW planes and channel biases",
                                   ORT_INVALID_ARGUMENT).release();
            }
            auto y = ctx.GetOutput(0, shape);
            auto stream = static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
            const int pairs = shape[2] * shape[3] / 2;
            const dim3 grid((pairs + 255) / 256, shape[0] * shape[1]);
            bias_silu<<<grid, 256, 0, stream>>>(
                static_cast<const half2*>(x.GetTensorRawData()),
                static_cast<const half*>(bias.GetTensorRawData()),
                static_cast<half2*>(y.GetTensorMutableRawData()), pairs, shape[1]);
            auto err = cudaGetLastError();
            if (err != cudaSuccess) return Ort::Status(cudaGetErrorString(err), ORT_FAIL).release();
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::Status(e.what(), ORT_FAIL).release();
        }
    }
};

struct BiasSilu : Ort::CustomOpBase<BiasSilu, Kernel, true> {
    const char* GetName() const { return "BiasSilu"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 2; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; }
    OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo*, void** out) const {
        *out = new (std::nothrow) Kernel;
        if (!*out) return Ort::Status("Cannot allocate pose kernel", ORT_FAIL).release();
        return nullptr;
    }
};

// Each block owns 256 pixels of one output tick. All planes tile exactly.
constexpr int plane = 288 * 512;
static_assert(plane % 256 == 0);

__device__ float normalize(unsigned char value) {
    return __fdiv_rn(float(value) - 114.f, 60.f);
}

__device__ float motion(float b, float g, float r) {
    // Match the reduction order used by cuDNN, including a one-tick tail.
    if (gridDim.y == 1) return __fdiv_rn((b + g) + r, 3.f);
    return ((b + r) + g) * (1.f / 3.f);
}

__global__ void ball_inputs(const unsigned char* x, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tick = blockIdx.y;
    const int p = ((tick + 1) * plane + i) * 3;
    float* out = output + tick * 6 * plane + i;
    float prev[3], next[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float now = normalize(x[p + k]);
        out[k * plane] = now;
        prev[k] = fabsf(now - normalize(x[p + k - 3 * plane]));
        next[k] = fabsf(now - normalize(x[p + k + 3 * plane]));
    }
    const float a = motion(prev[0], prev[1], prev[2]);
    const float b = motion(next[0], next[1], next[2]);
    out[3 * plane] = a;
    out[4 * plane] = b;
    out[5 * plane] = fminf(a, b);
}

struct BallKernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x = ctx.GetInput(0);
            auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4 || shape[0] < 3 || shape[0] > 14 ||
                shape[1] != 288 || shape[2] != 512 || shape[3] != 3) {
                return Ort::Status("Expected 3 to 14 ball frames", ORT_INVALID_ARGUMENT).release();
            }
            const int n = shape[0] - 2;
            auto y = ctx.GetOutput(0, std::vector<int64_t>{n, 6, 288, 512});
            auto stream = static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
            const dim3 grid(plane / 256, n);
            ball_inputs<<<grid, 256, 0, stream>>>(
                x.GetTensorData<unsigned char>(), y.GetTensorMutableData<float>());
            auto err = cudaGetLastError();
            if (err != cudaSuccess) return Ort::Status(cudaGetErrorString(err), ORT_FAIL).release();
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::Status(e.what(), ORT_FAIL).release();
        }
    }
};

struct BallInputs : Ort::CustomOpBase<BallInputs, BallKernel, true> {
    const char* GetName() const { return "BallInputs"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 1; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo*, void** out) const {
        *out = new (std::nothrow) BallKernel;
        if (!*out) return Ort::Status("Cannot allocate ball kernel", ORT_FAIL).release();
        return nullptr;
    }
};
}  // namespace

#ifdef _WIN32
#define REPLAY_EXPORT __declspec(dllexport)
#else
#define REPLAY_EXPORT __attribute__((visibility("default")))
#endif

extern "C" REPLAY_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(
        OrtSessionOptions* opts, const OrtApiBase* base) {
    const auto* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "Rebuild with matching ORT headers");
    try {
        // The domain must outlive every session that uses it.
        static auto domain = [api]() {
            Ort::InitApi(api);
            static BiasSilu op;
            static BallInputs ball;
            static PoseInputs pose;
            Ort::CustomOpDomain dom("volleycut");
            dom.Add(&op);
            dom.Add(&ball);
            dom.Add(&pose);
            return dom;
        }();
        Ort::UnownedSessionOptions(opts).Add(domain)
            .AddConfigEntry("volleycut.ball_inputs", "1")
            .AddConfigEntry("volleycut.pose_inputs", "1");
        return nullptr;
    } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
    }
}
