"""Batched pose and ball observations for the Rally Replay CUDA release."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from . import contact_pose as pose
from .contact_tracking_predict import _area_resize, _samples, _store_detections, _store_gray, _visual_arrays


# The release uses this batch size, FP16 pose and torch.topk. Even changing
# how equal scores are ordered can change the roster assignment.
BATCH = 12


def _separate_bias(graph):
    """Use CUDA's broadcast Add in place of cuDNN's generic tensor addition."""
    import onnx

    constants = {t.name: t for t in graph.initializer}
    uses = Counter(x for n in graph.node for x in n.input)
    uses.update(v.name for v in (*graph.input, *graph.output))
    nodes = []
    for node in graph.node:
        nodes.append(node)
        if node.domain or node.op_type != "Conv" or len(node.input) != 3:
            continue
        # Only reshape private, static biases of the release's 2-D FP16
        # convolutions. The convolution still rounds to half before adding.
        weight, bias = (constants.get(x) for x in node.input[1:])
        if (weight is None or len(weight.dims) != 4 or bias is None
                or bias.data_type != onnx.TensorProto.FLOAT16
                or list(bias.dims) != [weight.dims[0]] or uses[bias.name] != 1):
            continue
        bias.dims[:] = [1, weight.dims[0], 1, 1]
        del node.input[2]
        output, = node.output
        node.output[0] = output + "_before_bias"
        nodes.append(onnx.helper.make_node("Add", [node.output[0], bias.name], [output]))
    del graph.node[:]
    graph.node.extend(nodes)


def _batched_pose(path, size, *, fused=False):
    """Specialize the release's static batch-one graph in memory."""
    import onnx

    model = onnx.load(path)
    graph = model.graph
    source, = graph.input
    result, = graph.output
    for value, expected in ((source, (1, 3, *size)), (result, pose._output_shape(size))):
        spec = value.type.tensor_type
        if (spec.elem_type != onnx.TensorProto.FLOAT16 or
                tuple(d.dim_value for d in spec.shape.dim) != expected):
            raise ValueError("Expected release FP16 pose shapes")
        spec.shape.dim[0].dim_value = BATCH
    del graph.value_info[:]
    constants = {node.output[0]: node for node in graph.node if node.op_type == "Constant"}
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        constant = constants.get(node.input[1])
        if constant is None:
            raise ValueError("Expected a constant pose reshape")
        tensor = constant.attribute[0].t
        shape = onnx.numpy_helper.to_array(tensor).copy()
        if shape.ndim != 1 or not shape.size or shape[0] not in (1, BATCH):
            raise ValueError("Unexpected pose batch dimension")
        shape[0] = BATCH
        tensor.CopyFrom(onnx.numpy_helper.from_array(shape))
    _separate_bias(graph)
    if fused:
        from .replay_cuda_ops import fuse_bias_silu

        fuse_bias_silu(model)
    return model.SerializeToString()


def _ball_frames(model):
    """Normalize N+2 frames once and slice three overlapping views of N."""
    import onnx

    graph = model.graph
    source, = graph.input
    dims = source.type.tensor_type.shape.dim
    if [d.dim_value for d in dims[1:]] != [3, 288, 512, 3]:
        raise ValueError("Expected release ball triplets")
    # The input stem is Transpose -> Cast -> Sub -> Div. Only the three
    # frame selectors may consume its output. Preserve the original order
    # of the two color differences and each three-channel mean.
    consumers = {}
    constants = {}
    for node in graph.node:
        for x in node.input:
            consumers.setdefault(x, []).append(node)
        if node.op_type == "Constant":
            constants[node.output[0]] = node
    value = source.name
    for op in ("Transpose", "Cast", "Sub", "Div"):
        step, = consumers[value]
        if step.op_type != op or step.input[0] != value:
            raise ValueError("Unexpected ball normalization")
        if op == "Transpose":
            perm, = step.attribute
            if list(perm.ints) != [0, 1, 4, 2, 3]:
                raise ValueError("Unexpected ball frame order")
            perm.ints[:] = [0, 3, 1, 2]
        value, = step.output
    if len(consumers[value]) != 3:
        raise ValueError("Expected three ball frame selectors")
    unused = set()
    for node in consumers[value]:
        axis, = node.attribute
        if node.op_type != "Gather" or axis.name != "axis" or axis.i != 1:
            raise ValueError("Expected a ball triplet Gather")
        index = node.input[1]
        offset = int(onnx.numpy_helper.to_array(constants[index].attribute[0].t).item())
        if offset not in (0, 1, 2):
            raise ValueError("Unexpected ball frame offset")
        if len(consumers[index]) == 1:
            unused.add(index)
        # Dynamic ends keep the final short batch at its real length.
        end = offset - 2 if offset < 2 else np.iinfo(np.int64).max
        del node.attribute[:]
        node.op_type = "Slice"
        del node.input[1:]
        for suffix, bound in (("_start", offset), ("_end", end)):
            name = node.output[0] + suffix
            graph.initializer.append(onnx.numpy_helper.from_array(np.array([bound], np.int64), name))
            node.input.append(name)
    for index in unused:
        graph.node.remove(constants[index])
    del dims[1]
    dims[0].dim_param = "frames"
    del graph.value_info[:]
    return model.SerializeToString()


def _normalize_pose(images, target):
    """Write BGR bytes to the RGB interior of the pre-padded FP16 input."""
    import torch

    offset = (target.shape[2] - images.shape[1]) // 2
    for channel in range(3):
        plane = target[:len(images), 2-channel, offset:offset + images.shape[1]]
        torch.div(images[..., channel], 255, out=plane)


class _Model:
    """Bind reusable input and output buffers on the same stream as PyTorch."""

    def __init__(self, model, output, *, size=None, options=None):
        import onnxruntime as ort
        import torch

        config = options if options is not None else ort.SessionOptions()
        config.intra_op_num_threads = config.inter_op_num_threads = 1
        provider = ("CUDAExecutionProvider", {
            "cudnn_conv_algo_search": "HEURISTIC",
            "user_compute_stream": str(torch.cuda.current_stream().cuda_stream),
            # Only pose keeps identical shapes and bound addresses throughout.
            # The ball model runs a variable-size last batch with host inputs.
            "enable_cuda_graph": "1" if size is not None else "0",
        })
        if size is None:
            import onnx
            source = _ball_frames(onnx.load(model))
            if options is not None:
                from .replay_cuda_ops import fuse_ball_inputs

                source = fuse_ball_inputs(source, options)
        else:
            source = _batched_pose(model, size, fused=options is not None)
        # Keep explicit pose bias additions when using standard operators.
        disabled = {"ConvAddFusion"} if size is not None else set()
        self.session = ort.InferenceSession(source, config, providers=[provider],
                                            disabled_optimizers=disabled)
        if self.session.get_providers()[0] != provider[0]:
            raise RuntimeError("Replay CUDA requires the ONNX Runtime CUDA provider")
        self.session.disable_fallback()
        self.io = self.session.io_binding()
        inp, = self.session.get_inputs()
        out = next(o for o in self.session.get_outputs() if o.name == output)
        if size is None:
            if (inp.shape[1:] != [288, 512, 3] or inp.type != "tensor(uint8)"
                    or out.shape[1:] != [12, 3] or out.type != "tensor(float)"):
                raise ValueError("Expected release ball triplets and peaks")
            src, dst = np.uint8, np.float32
            x_dtype, y_dtype = torch.uint8, torch.float32
        else:
            src = dst = np.float16
            x_dtype = y_dtype = torch.float16
        frames = BATCH + 2 if size is None else BATCH
        self.x = torch.empty((frames, *inp.shape[1:]), device="cuda", dtype=x_dtype)
        if size is not None:
            # The two center-view borders stay constant across all batches.
            self.x.fill_(114 / 255)
        self.y = torch.empty((BATCH, *out.shape[1:]), device="cuda", dtype=y_dtype)
        self.io.bind_input(inp.name, "cuda", 0, src, tuple(self.x.shape), self.x.data_ptr())
        self.io.bind_output(out.name, "cuda", 0, dst, tuple(self.y.shape), self.y.data_ptr())

    def run(self):
        self.session.run_with_iobinding(self.io)

    def candidates(self, images):
        _normalize_pose(images.cuda(non_blocking=True), self.x)
        return self.top(len(images))

    def top(self, n):
        import torch

        self.run()
        top = torch.topk(self.y[:n, 4], 180, dim=1).indices
        return torch.gather(self.y[:n].transpose(1, 2), 1, top[:, :, None].expand(-1, -1, 56))


def _batches(samples):
    """Include both neighbors of every ball frame, duplicating only at EOF and start."""
    first = next(samples)
    previous = first
    while first is not None:
        images = [first, *islice(samples, BATCH - 1)]
        first = next(samples, None)
        yield previous, images, images[-1] if first is None else first
        previous = images[-1]


def sixes_frames(video, ticks, step):
    """Reproduce the release's sixteen independent chunks for the far pass.

    OpenCV can report the requested position but return the following
    frame. The main pose, ball and grayscale streams stay sequential.
    """
    bounds = np.linspace(0, ticks, 17, dtype=int)
    for start, stop in zip(bounds, bounds[1:]):
        if start == stop:
            continue
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            frame = step * int(start)
            if frame and (not cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                          or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame):
                raise ValueError(f"Could not seek to sixes frame {frame}")
            for tick in range(start, stop):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Early end of sixes video at tick {tick} after seeking")
                for _ in range(step - 1):
                    cap.grab()
                yield image
        finally:
            cap.release()


def _resize(image, wide, center, ball, gray):
    if center is None:
        # One pinned copy of the original frame feeds both CUDA crops.
        wide[:] = image
    else:
        cv2.resize(image[180:], (1280, 480), dst=wide)
        cv2.resize(image[170:422, 192:768], (960, 420), dst=center)
    _area_resize(image, ball)
    _store_gray(image, gray)


def _prepare(batch, buffers, pool, gray):
    previous, images, following = batch
    wide, center, ball = (None if v is None else v.numpy() for v in buffers)
    tasks = [pool.submit(_resize, im, wide[i], None if center is None else center[i], ball[i + 1], gray[i])
             for i, im in enumerate(images)]
    for im, i in ((previous, 0), (following, len(images) + 1)):
        _area_resize(im, ball[i])
    for task in tasks:
        task.result()
    return images


def _post(arrays, marks, start, images, rows, far):
    for i, image in enumerate(images):
        det, points = pose._merge(
            pose._decode_view(rows[0, i], pose._WIDE, pose._WIDE_SIZE, False),
            pose._decode_view(rows[1, i], pose._CENTER, pose._CENTER_SIZE, False),
        )
        if far is not None:
            det, points = far(image, det, points)
        _store_detections(arrays, marks, start + i, image, det, points)


def _warm_pose(wide, center):
    """Let the two independent sessions select their convolution plans together."""
    import onnxruntime as ort

    def warm(model):
        # Run once on the already initialized padding pixels. Both sessions
        # use the same CUDA stream. Keep graph capture on the inference thread
        # after these calls finish, and discard both sets of warmup outputs.
        options = ort.RunOptions()
        options.add_run_config_entry("gpu_graph_id", "-1")
        model.session.run_with_iobinding(model.io, options)

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(warm, wide)
        warm(center)
        pending.result()


class ReplayCuda:
    def __init__(self, root, *, cuda_ops=None):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.cuda_ops = None if cuda_ops is None else Path(cuda_ops).resolve(strict=True)
        options = None
        if cuda_ops is not None:
            from .replay_cuda_ops import checked_options

            options = checked_options(self.cuda_ops)
        self.stream = torch.cuda.Stream()
        with torch.cuda.stream(self.stream):
            self.wide = _Model(root / "wide.onnx", "output0", size=pose._WIDE_SIZE,
                               options=options)
            self.center = _Model(root / "center.onnx", "output0", size=pose._CENTER_SIZE,
                                 options=options)
            self.ball = _Model(root / "ball.onnx", "peaks", options=options)
            _warm_pose(self.wide, self.center)
            self.prepare_pose = None
            if options is not None:
                from .replay_cuda_ops import pose_preparer

                self.prepare_pose = pose_preparer(options, self.wide.x, self.center.x)

        # The reader fills one set while the GPU consumes the other.
        views = (((BATCH, 540, 960, 3), None) if self.prepare_pose is not None else
                 ((BATCH, 480, 1280, 3), (BATCH, 420, 960, 3)))
        shapes = (*views, (BATCH + 2, 288, 512, 3))
        self.buffers = [[torch.empty(s, dtype=torch.uint8, pin_memory=True) if s else None for s in shapes]
                        for _ in range(2)]

    def _infer(self, inputs, n, times):
        import torch

        wide, center, ball = inputs
        begin = perf_counter()
        if self.prepare_pose is None:
            a = self.wide.candidates(wide[:n])
            mid = perf_counter()
            b = self.center.candidates(center[:n])
        else:
            self.prepare_pose(wide[:n])
            a = self.wide.top(n)
            mid = perf_counter()
            b = self.center.top(n)
        end = perf_counter()
        if n == BATCH:
            self.ball.x.copy_(ball, non_blocking=True)
            self.ball.run()
            peaks = self.ball.y.cpu().numpy()
        else:
            # The release runs the dynamic ball graph with a short final batch.
            # Padding it can select a different convolution and change scores.
            peaks, = self.ball.session.run(["peaks"], {"images": ball[:n+2].numpy()})
        times["wide"] = times.get("wide", 0.) + mid - begin
        times["center"] = times.get("center", 0.) + end - mid
        times["ball"] = times.get("ball", 0.) + perf_counter() - end
        return torch.stack((a, b)).cpu().numpy().astype(np.float32), peaks

    def visual(self, cap, count, step, times, *, marks=None, far=None, far_frames=None,
               workers=4, features=None):
        import torch

        ticks = (count + step - 1) // step
        arrays = _visual_arrays(ticks)
        peaks = np.empty((ticks, 12, 3), np.float32)
        batches = _batches(_samples(cap, count, step))
        post_workers = workers if far else 1
        with (ThreadPoolExecutor(1) as decoder, ThreadPoolExecutor(4) as resize,
              ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(post_workers) as post,
              torch.cuda.stream(self.stream)):
            # One lookahead batch lets the codec work while the previous
            # frames are resized. Only the decoder ever advances the iterator.
            batch = decoder.submit(next, batches)

            def read(buffers, start):
                nonlocal batch
                current = batch.result()
                batch = decoder.submit(next, batches, None)
                # Motion needs only the source frame. Resize once, directly
                # into this batch's output slice while other frames run.
                return _prepare(current, buffers, resize, arrays[2][start:start+BATCH])

            pending = []
            ready = reader.submit(read, self.buffers[0], 0)
            for j, start in enumerate(range(0, ticks, BATCH)):
                images = ready.result()
                if start + BATCH < ticks:
                    ready = reader.submit(read, self.buffers[(j + 1) % 2], start + BATCH)
                before = perf_counter()
                rows, peaks[start:start+BATCH] = self._infer(self.buffers[j % 2], len(images), times)
                times["cuda"] = times.get("cuda", 0.) + perf_counter() - before
                if far_frames is not None:
                    images = [next(far_frames) for _ in images]
                task = post.submit(_post, arrays, marks, start, images, rows, far)
                pending.append((start + len(images), task))
                if len(pending) >= 2 * post_workers:
                    end, done = pending.pop(0)
                    done.result()
                    if features is not None:
                        features.submit(arrays, end)
            for _, task in pending:
                task.result()
            if features is not None:
                features.submit(arrays, ticks)
        return arrays, peaks
