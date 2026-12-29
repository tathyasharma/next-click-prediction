"""Inference pieces with no PyTorch import, so the serving image stays small."""
import onnxruntime as ort

MAX_LEN = 20


def session(path, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
