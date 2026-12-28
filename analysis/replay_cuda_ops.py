"""Optional checked pose and ball kernels for an explicitly supplied CUDA library."""

from collections import Counter

import numpy as np


def checked_options(library):
    """Compare all half encodings and several biases against the installed CUDA EP."""
    import onnxruntime as ort
    from onnx import TensorProto, helper

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.register_custom_ops_library(str(library))
    biases = np.array([-0., -.25, .03125, .625], np.float16).reshape(1, 4, 1, 1)
    bits = np.arange(65536, dtype=np.uint16).view(np.float16)
    values = np.tile(bits, (1, 4, 1)).reshape(1, 4, 128, 512)

    def tensor(name, shape=values.shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)

    graph = helper.make_graph([
        helper.make_node("Add", ["x", "bias"], ["y"]),
        helper.make_node("Sigmoid", ["y"], ["sigmoid"]),
        helper.make_node("Mul", ["y", "sigmoid"], ["expected"]),
        helper.make_node("BiasSilu", ["x", "bias"], ["actual"], domain="volleycut"),
    ], "check", [tensor("x"), tensor("bias", biases.shape)], [tensor("expected"), tensor("actual")])
    model = helper.make_model(graph, ir_version=9, opset_imports=[
        helper.make_opsetid("", 17), helper.make_opsetid("volleycut", 1)
    ])
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CUDAExecutionProvider"])
    expected, actual = session.run(None, {"x": values, "bias": biases})
    if expected.tobytes() != actual.tobytes():
        raise RuntimeError("CUDA BiasSilu differs from this runtime. Omit --cuda-ops.")
    return options


def _shapes(model, names):
    """Ask ORT to fold the release's channel slices before hiding the activations."""
    import onnx
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    # Only inspect static metadata. No CPU inference or serialized optimized model.
    outputs = model.graph.output
    start = len(outputs)
    try:
        outputs.extend(onnx.helper.make_empty_tensor_value_info(name) for name in names)
        probe = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        return probe.get_outputs()[start:]
    finally:
        del outputs[start:]


def fuse_bias_silu(model):
    """Replace only private broadcast bias -> sigmoid -> multiply chains."""
    from onnx import TensorProto, helper

    graph = model.graph
    uses = Counter(x for n in graph.node for x in n.input)
    uses.update(v.name for v in graph.output)
    biases = {v.name: v.dims[1] for v in graph.initializer
              if v.data_type == TensorProto.FLOAT16 and len(v.dims) == 4
              and v.dims[0] == v.dims[2] == v.dims[3] == 1}
    matches = {}
    for i in range(len(graph.node) - 2):
        add, sig, mul = graph.node[i:i+3]
        if (add.domain or sig.domain or mul.domain
                or (add.op_type, sig.op_type, mul.op_type) != ("Add", "Sigmoid", "Mul")
                or add.input[1] not in biases):
            continue
        y, s = add.output[0], sig.output[0]
        if (list(sig.input) == [y] and list(mul.input) == [y, s]
                and uses[y] == 2 and uses[s] == 1):
            matches[i] = helper.make_node("BiasSilu", add.input, mul.output, domain="volleycut")
    if not matches:
        raise ValueError("No compatible CUDA pose activations")
    shapes = _shapes(model, [node.output[0] for node in matches.values()])
    for node, info in zip(matches.values(), shapes, strict=True):
        shape = info.shape
        if (info.type != "tensor(float16)" or len(shape) != 4
                or not all(isinstance(n, int) and n > 0 for n in shape)
                or shape[1] != biases[node.input[1]] or shape[2] * shape[3] % 2):
            raise ValueError("Expected fixed FP16 pose planes with paired pixels")
        graph.value_info.append(helper.make_tensor_value_info(info.name, TensorProto.FLOAT16, shape))
    nodes = [matches.get(i, n) for i, n in enumerate(graph.node)
             if i - 1 not in matches and i - 2 not in matches]
    del graph.node[:]
    graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("volleycut", 1))


def _ball_stem(graph):
    """Recognize the exact six-plane input to the first ball convolution."""
    from onnx import TensorProto, helper, numpy_helper

    # The shared frame slices have already replaced the triplet gathers.
    prefix = []
    values = {t.name: t for t in graph.initializer}
    for node in graph.node:
        if node.domain or len(node.output) != 1:
            raise ValueError("Unexpected ball input operation")
        prefix.append(node)
        if node.op_type == "Constant":
            values[node.output[0]] = node.attribute[0].t
        if node.op_type == "Concat":
            break
    steps = iter(n for n in prefix if n.op_type != "Constant")
    intermediates = set()

    def take(op, *inputs, **attrs):
        node = next(steps, None)
        if (node is None or node.op_type != op or len(node.input) != len(inputs)
                or {a.name: helper.get_attribute_value(a) for a in node.attribute} != attrs):
            raise ValueError(f"Expected {op} in ball input chain")
        for name, expected in zip(node.input, inputs, strict=True):
            if isinstance(expected, str):
                if name != expected:
                    raise ValueError(f"Unexpected {op} input in ball model")
            elif name not in values or numpy_helper.to_array(values[name]).item() != expected:
                raise ValueError(f"Unexpected {op} constant in ball model")
        intermediates.add(node.output[0])
        return node.output[0]

    def motion(current, neighbor):
        diff = take("Sub", current, neighbor)
        return take("ReduceMean", take("Abs", diff), axes=[1], keepdims=1)

    planes = take("Transpose", graph.input[0].name, perm=[0, 3, 1, 2])
    pixels = take("Cast", planes, to=TensorProto.FLOAT)
    normalized = take("Div", take("Sub", pixels, 114), 60)
    current = take("Slice", normalized, 1, -1)
    previous = take("Slice", normalized, 0, -2)
    following = take("Slice", normalized, 2, np.iinfo(np.int64).max)
    a, b = motion(current, previous), motion(current, following)
    out = take("Concat", current, a, b, take("Min", a, b), axis=1)
    used = {name for node in graph.node[len(prefix):] for name in node.input}
    used.update(output.name for output in graph.output)
    if used.intersection(intermediates - {out}):
        raise ValueError("Shared intermediate in ball input chain")
    return prefix, used


def _check_ball(model, prefix, options):
    """Check all batch lengths against the installed provider, on the GPU."""
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper

    graph = model.graph
    src, = graph.input
    names = {x for n in prefix for x in n.input}
    nodes = [n for n in prefix if n.output[0] in names or n is prefix[-1]]
    nodes.append(helper.make_node("BallInputs", [src.name], ["fused"], domain="volleycut"))
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["ticks", 6, 288, 512])
               for name in (prefix[-1].output[0], "fused")]
    probe = helper.make_graph(nodes, "check_ball", [src], outputs,
                              initializer=[v for v in graph.initializer if v.name in names])
    check = helper.make_model(probe, ir_version=model.ir_version, opset_imports=model.opset_import)
    session = ort.InferenceSession(check.SerializeToString(), options, providers=["CUDAExecutionProvider"])
    frames = np.random.default_rng(24).integers(256, size=(14, 288, 512, 3), dtype=np.uint8)
    buffers = torch.empty((2, 12, 6, 288, 512), device="cuda", dtype=torch.float32)
    for ticks in range(1, 13):
        io = session.io_binding()
        io.bind_cpu_input(src.name, frames[:ticks+2])
        for output, buf in zip(outputs, buffers, strict=True):
            io.bind_output(output.name, "cuda", 0, np.float32, tuple(buf[:ticks].shape), buf.data_ptr())
        session.run_with_iobinding(io)
        expected, actual = buffers[:, :ticks].view(torch.int32)
        if not torch.equal(expected, actual):
            raise RuntimeError("CUDA BallInputs differs from this runtime. Omit --cuda-ops.")


def _available(options, name):
    """Older builds of the optional library register fewer operators."""
    try:
        return options.get_session_config_entry("volleycut." + name) == "1"
    except RuntimeError:  # Unknown key.
        return False


def pose_preparer(options, wide, center):
    """Bind both crop outputs directly to the pose networks' existing inputs."""
    if not _available(options, "pose_inputs"):
        return None

    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper

    from .contact_pose import preprocess_dual

    # ORT writes directly to these data pointers without tensor stride information.
    batch = len(wide)
    for buf, size in ((wide, (480, 1280)), (center, (448, 960))):
        if (buf.device != torch.device("cuda:0") or buf.dtype != torch.float16
                or not buf.is_contiguous() or buf.shape != (batch, 3, *size) or not 1 <= batch <= 12):
            raise ValueError("Invalid CUDA pose input buffer")
    src = helper.make_tensor_value_info("frames", TensorProto.UINT8, ["n", 540, 960, 3])
    targets = {"wide": wide, "center": center}
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, ["n", *buf.shape[1:]])
               for name, buf in targets.items()]
    node = helper.make_node("PoseInputs", [src.name], list(targets), domain="volleycut")
    model = helper.make_model(helper.make_graph([node], "pose_inputs", [src], outputs),
                              ir_version=9, opset_imports=[helper.make_opsetid("volleycut", 1)])
    stream = torch.cuda.current_stream()
    provider = ("CUDAExecutionProvider", {"user_compute_stream": str(stream.cuda_stream)})
    session = ort.InferenceSession(model.SerializeToString(), options, providers=[provider])

    # OpenCV implementations can use different rounding. Check both the
    # interpolated pixels and the center padding before touching model inputs.
    frame = np.random.default_rng(25).integers(256, size=(540, 960, 3), dtype=np.uint8)
    actual = session.run(None, {src.name: frame[None]})
    for a, b in zip(actual, preprocess_dual(frame, np.float16), strict=True):
        if a.shape != b.shape or a.tobytes() != b.tobytes():
            raise RuntimeError("CUDA PoseInputs differs from OpenCV. Omit --cuda-ops.")

    raw = torch.empty((batch, 540, 960, 3), dtype=torch.uint8, device=wide.device)
    bindings = {}

    def prepare(frames):
        n = len(frames)
        if not 1 <= n <= batch or frames.shape[1:] != raw.shape[1:] or frames.dtype != raw.dtype:
            raise ValueError("Expected a batch of BGR replay frames")
        if n not in bindings:
            io = session.io_binding()
            io.bind_input(src.name, "cuda", 0, np.uint8, tuple(raw[:n].shape), raw.data_ptr())
            for name, buf in targets.items():
                io.bind_output(name, "cuda", 0, np.float16, tuple(buf[:n].shape), buf.data_ptr())
            bindings[n] = io
        raw[:n].copy_(frames, non_blocking=True)
        session.run_with_iobinding(bindings[n])

    return prepare


def fuse_ball_inputs(blob, options):
    """Keep older pose-only libraries usable, and never fuse an unchecked stem."""
    import onnx

    if not _available(options, "ball_inputs"):
        return blob
    model = onnx.load_from_string(blob)
    graph = model.graph
    prefix, used = _ball_stem(graph)
    model.opset_import.append(onnx.helper.make_opsetid("volleycut", 1))
    _check_ball(model, prefix, options)
    # Some exported constants also serve the peak decoder.
    shared = [n for n in prefix if n.op_type == "Constant" and n.output[0] in used]
    out, = prefix[-1].output
    fused = onnx.helper.make_node("BallInputs", [graph.input[0].name], [out], domain="volleycut")
    del graph.node[:len(prefix)]
    for i, node in enumerate([*shared, fused]):
        graph.node.insert(i, node)
    graph.value_info.append(onnx.helper.make_tensor_value_info(
        out, onnx.TensorProto.FLOAT, ["ticks", 6, 288, 512]))
    for tensor in list(graph.initializer):
        if tensor.name not in used:
            graph.initializer.remove(tensor)
    return model.SerializeToString()
