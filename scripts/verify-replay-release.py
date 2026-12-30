"""Check the public browser package against the selected Replay ledger release."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import os

import onnx


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models/replay-v1"


def verify_batch(name, weights, model):
    graph = model.graph
    batch = json.loads((ROOT / "prod/src/lib/on-device/replay-batch.json").read_text())
    patched = bytearray(weights)
    for offset in batch[name]:
        if patched[offset] != 1:
            raise ValueError("Unexpected pose dimension")
        patched[offset] = batch["size"]
    for value in [*graph.input, *graph.output]:
        value.type.tensor_type.shape.dim[0].dim_value = batch["size"]
    constants = {node.output[0]: node.attribute[0].t for node in graph.node if node.op_type == "Constant"}
    for node in graph.node:
        if node.op_type == "Reshape" and node.input[1] in constants:
            shape = constants[node.input[1]]
            dims = onnx.numpy_helper.to_array(shape).copy()
            if dims[0] == 1:
                dims[0] = batch["size"]
                shape.raw_data = dims.tobytes()
    if patched != model.SerializeToString():
        raise ValueError("Browser patch differs from ONNX batch specialization")


def verify():
    path = Path(os.environ["VOLLEYCUT_REPLAY_LEDGER"])
    ledger = json.loads(path.read_text(encoding="utf-8-sig"))
    replay = ledger["replay"]
    archive = path.parent / ledger["privateValues"][replay["model"]]
    if sha256(archive.read_bytes()).hexdigest() != replay["modelSha256"]:
        raise ValueError("Replay ledger digest mismatch")
    with ZipFile(archive) as release:
        if release.read("return-head.json") != (BUNDLE / "return-head.json").read_bytes():
            raise ValueError("Free-ball classifier differs from selected release")
        shared = ROOT / "models/serving-side/joint-v1/ball.onnx"
        if release.read("ball.onnx") != shared.read_bytes():
            raise ValueError("Incompatible ball model")
        for name in ("wide.onnx", "center.onnx", "team.onnx", "motion.onnx", "check.onnx"):
            weights = release.read(name)
            if weights != (BUNDLE / name).read_bytes():
                raise ValueError("ONNX weights differ from selected release")
            model = onnx.load_from_string(weights)
            if name in ("wide.onnx", "center.onnx"):
                verify_batch(name, weights, model)
    print("Verified six ONNX models, pose batching and the return head.")


if __name__ == "__main__":
    verify()
