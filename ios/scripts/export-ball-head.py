"""Regenerate or verify the iOS ball graph after moving the pixel operations to C++."""
import argparse
import hashlib
from pathlib import Path

import onnx

from joint_assets import BALL_HASH, BALL_HEAD


def export(source):
    if hashlib.sha256(source).hexdigest() != BALL_HASH:
        raise ValueError('The canonical detector changed. Review its preprocessing before exporting.')
    model = onnx.load_from_string(source)
    graph = model.graph
    first = next(i for i, node in enumerate(graph.node) if node.op_type == 'Conv')
    if first != 20 or graph.node[first].input[0] != '/Concat_output_0':
        raise ValueError('Unexpected first convolution')
    graph.node[first].input[0] = 'features'
    # The peak decoder shares an integer constant with the preprocessing prefix.
    used = {name for node in graph.node[first:] for name in node.input}
    for i in reversed(range(first)):
        if graph.node[i].output[0] not in used:
            del graph.node[i]
    graph.input[0].CopyFrom(onnx.helper.make_tensor_value_info(
        'features', onnx.TensorProto.FLOAT, ['batch', 6, 288, 512]))
    onnx.checker.check_model(model)
    result = model.SerializeToString()
    if hashlib.sha256(result).hexdigest() != BALL_HEAD['sha256'] or len(result) != BALL_HEAD['sizeBytes']:
        raise ValueError('Unexpected exported ball graph')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Write the pinned graph after verification')
    root = Path(__file__).resolve().parents[1]
    data = export((root.parent / 'models/serving-side/joint-v1/ball.onnx').read_bytes())
    target = root / 'Models' / BALL_HEAD['name']
    if parser.parse_args().write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    elif target.read_bytes() != data:
        raise ValueError('Packaged ball graph is stale')
    print('Verified the source detector and iOS ball graph')
