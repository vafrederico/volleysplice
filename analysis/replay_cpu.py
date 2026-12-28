"""Avoid round trips through planar storage between two blocked CPU convolutions."""

from collections import Counter
from itertools import cycle
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from threading import local

from .contact_pose import _cpu_options


def _compact(graph):
    """Keep a pointwise activation in the same channel order as both neighbors."""
    producer = {y: index for index, node in enumerate(graph.node) for y in node.output}
    uses = Counter(x for node in graph.node for x in node.input)
    uses.update(output.name for output in graph.output)
    remove = set()

    def reorder(node, kind):
        return (node is not None and node.domain == "com.microsoft.nchwc"
                and node.op_type == kind and len(node.input) == len(node.output) == 1
                and not any(a.name == "channels_last" and a.i for a in node.attribute))

    for index, pack in enumerate(graph.node):
        if not reorder(pack, "ReorderInput") or uses[pack.input[0]] != 1:
            continue
        if pack.input[0] not in producer:
            continue
        act = graph.node[producer[pack.input[0]]]
        if (act.domain != "com.microsoft" or act.op_type != "QuickGelu"
                or len(act.input) != 1 or uses[act.input[0]] != 1 or act.input[0] not in producer):
            continue
        unpack_index = producer[act.input[0]]
        unpack = graph.node[unpack_index]
        if not reorder(unpack, "ReorderOutput"):
            continue
        # A partial block could have nonzero padding that the original
        # unpack/pack would clear. Only pass complete x86 blocks (8 or 16).
        channels = next((a.i for a in unpack.attribute if a.name == "channels"), 0)
        if channels <= 0 or channels % 16:
            continue
        remove.update((unpack_index, index))
        act.input[0] = unpack.input[0]
        act.output[0] = pack.output[0]
    if remove:
        retained = [n for i, n in enumerate(graph.node) if i not in remove]
        del graph.node[:]
        graph.node.extend(retained)
    return len(remove) // 2


class _WorkerSessions(local):
    """Bind each frame worker to one session for its lifetime."""

    def __init__(self, sessions):
        # threading.local runs this initializer once in each calling thread.
        # The reader only inspects the metadata before starting the pool.
        session = next(sessions)
        self.get_inputs = session.get_inputs
        self.get_outputs = session.get_outputs
        self.run = session.run


def pose_model(path, threads, *, workers=1):
    """Build on the consuming host. Never distribute an ORT hardware-specific graph."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return path
    try:
        import onnx
    except ModuleNotFoundError:
        return path
    import onnxruntime as ort

    options = _cpu_options(threads)
    providers = ["CPUExecutionProvider"]
    with TemporaryDirectory() as directory:
        optimized = Path(directory) / "local.onnx"
        options.optimized_model_filepath = str(optimized)
        original = ort.InferenceSession(str(path), options, providers=providers)
        model = onnx.load(optimized)
    if not _compact(model.graph):
        return original
    # A single multi-threaded session shares one helper pool between all
    # frame workers. Give busy workers independent pools, with a fixed cap
    # on duplicated weights and a single session for the single-threaded far view.
    copies = min(5, workers) if threads > 1 else 1
    options = _cpu_options(threads, spin=copies > 1)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    blob = model.SerializeToString()
    sessions = [ort.InferenceSession(blob, options, providers=providers) for _ in range(copies)]
    return sessions[0] if copies == 1 else _WorkerSessions(cycle(sessions))
