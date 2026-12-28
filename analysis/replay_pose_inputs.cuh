// Fixed 960x540 BGR proxy -> two padded NCHW half-precision pose inputs.
// Included inside the custom operator library's anonymous namespace.
template<int Scale>
__device__ void pose_weights(int pixel, int& first, int& weight) {
    // OpenCV maps output centers to (pixel + 0.5) * 3 / Scale - 0.5,
    // then rounds both linear interpolation weights to 11 fractional bits.
    static_assert(Scale == 4 || Scale == 5);
    constexpr int denom = Scale == 4 ? 8 : 5;
    const int numerator = (Scale == 4 ? 6 : 3) * pixel - 1;
    first = pixel == 0 ? -1 : numerator / denom;
    weight = ((numerator - first * denom) * 2048 + denom / 2) / denom;
}

template<int Scale>
__global__ void pose_inputs(const unsigned char* input, half* output) {
    constexpr bool wide = Scale == 4;
    constexpr int height = wide ? 480 : 448, width = wide ? 1280 : 960;
    constexpr int pad = wide ? 0 : 14;
    constexpr int top = wide ? 180 : 170, left = wide ? 0 : 192;
    constexpr int rows = wide ? 360 : 252, cols = wide ? 960 : 576;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    const int dest = (blockIdx.z * 3 * height + y) * width + x;
    if (y < pad || y >= height - pad) {
        for (int k = 0; k < 3; ++k) output[dest + k * height * width] = __float2half_rn(114.f / 255);
        return;
    }
    int i, j, a, b;
    pose_weights<Scale>(x, i, a);
    pose_weights<Scale>(y - pad, j, b);
    const int lo = 3 * (max(i, 0) + left), hi = 3 * (min(i + 1, cols - 1) + left);
    const unsigned char* frame = input + blockIdx.z * 540 * 960 * 3;
    const unsigned char* r = frame + (top + max(j, 0)) * 960 * 3;
    const unsigned char* s = frame + (top + min(j + 1, rows - 1)) * 960 * 3;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        // Preserve the truncation points in INTER_LINEAR's uint8 vertical pass.
        const int v = (r[lo+k] * (2048-a) + r[hi+k] * a) >> 4;
        const int u = (s[lo+k] * (2048-a) + s[hi+k] * a) >> 4;
        const int pixel = (((v * (2048-b)) >> 16) + ((u * b) >> 16) + 2) >> 2;
        output[dest + (2-k) * height * width] = __float2half_rn(pixel * (1.f / 255));
    }
}

struct PoseInputKernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x = ctx.GetInput(0);
            auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4 || shape[0] < 1 || shape[0] > 12 ||
                shape[1] != 540 || shape[2] != 960 || shape[3] != 3) {
                return Ort::Status("Expected 1 to 12 BGR proxies", ORT_INVALID_ARGUMENT).release();
            }
            const int n = shape[0];
            auto wide = ctx.GetOutput(0, std::vector<int64_t>{n, 3, 480, 1280});
            auto center = ctx.GetOutput(1, std::vector<int64_t>{n, 3, 448, 960});
            auto stream = static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
            auto pixels = x.GetTensorData<unsigned char>();
            pose_inputs<4><<<dim3(1280 / 128, 480, n), 128, 0, stream>>>(
                pixels, static_cast<half*>(wide.GetTensorMutableRawData()));
            auto err = cudaGetLastError();
            if (err != cudaSuccess) return Ort::Status(cudaGetErrorString(err), ORT_FAIL).release();
            pose_inputs<5><<<dim3(960 / 64, 448, n), 64, 0, stream>>>(
                pixels, static_cast<half*>(center.GetTensorMutableRawData()));
            err = cudaGetLastError();
            if (err != cudaSuccess) return Ort::Status(cudaGetErrorString(err), ORT_FAIL).release();
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::Status(e.what(), ORT_FAIL).release();
        }
    }
};

struct PoseInputs : Ort::CustomOpBase<PoseInputs, PoseInputKernel, true> {
    const char* GetName() const { return "PoseInputs"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 1; }
    size_t GetOutputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; }
    OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo*, void** out) const {
        *out = new (std::nothrow) PoseInputKernel;
        if (!*out) return Ort::Status("Cannot allocate pose input kernel", ORT_FAIL).release();
        return nullptr;
    }
};
