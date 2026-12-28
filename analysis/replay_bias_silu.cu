// Optional ONNX Runtime CUDA operator for the release's FP16 pose models.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <cuda_fp16.h>
#include <limits>
#include <new>

namespace {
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
        // Both pose sessions use this domain, which must outlive them.
        static auto domain = [api]() {
            Ort::InitApi(api);
            static BiasSilu op;
            Ort::CustomOpDomain dom("volleycut");
            dom.Add(&op);
            return dom;
        }();
        Ort::UnownedSessionOptions(opts).Add(domain);
        return nullptr;
    } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
    }
}
