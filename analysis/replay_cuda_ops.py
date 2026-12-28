"""Optional exact FP16 pose activation for an explicitly supplied CUDA library."""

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
