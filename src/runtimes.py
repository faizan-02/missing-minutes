"""Load a model in PyTorch, ONNX Runtime or OpenVINO behind one interface.

Every loader returns a function: numpy batch in, numpy features out. CPU only.
"""
import pickle

import onnxruntime
import openvino
import torch

from src import osnet


class SafePickle:
    """The model zoo files predate PyTorch's safe format. Unpickling can run code hidden
    in a file, so this only lets it create the four things plain weights need."""
    ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
               ("torch", "FloatStorage"), ("torch", "LongStorage")}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in SafePickle.ALLOWED:
                raise pickle.UnpicklingError(f"Blocked {module}.{name} in weights file")
            return super().find_class(module, name)

    @staticmethod
    def load(file, **options):
        return SafePickle.Unpickler(file, **options).load()


def load_weights(arch, weights):
    state = torch.load(weights, map_location="cpu", weights_only=False, pickle_module=SafePickle)
    state = state.get("state_dict", state)
    # The identity classifier is only used in training, so its weights are dropped.
    state = {k.removeprefix("module."): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    model = getattr(osnet, arch)(num_classes=1, pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) != {"classifier.weight", "classifier.bias"}:
        raise ValueError(f"Weights do not fit {arch}: missing {missing}, unexpected {unexpected}")
    return model.eval()


def pytorch_runner(network, threads):
    network = network.to(memory_format=torch.channels_last)  # faster here, same output

    def run(batch):
        torch.set_num_threads(threads)
        with torch.inference_mode():
            return network(torch.from_numpy(batch).to(memory_format=torch.channels_last)).numpy()
    return run


def onnx_runner(path, threads):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    photos = session.get_inputs()[0]

    def run(batch):
        return session.run(None, {photos.name: batch})[0]
    run.size = tuple(photos.shape[2:])  # height, width
    return run


def openvino_runner(path, threads):
    compiled = openvino.Core().compile_model(str(path), "CPU", {
        "INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1, "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": "f32"})
    return lambda batch: compiled(batch)[0].copy()
