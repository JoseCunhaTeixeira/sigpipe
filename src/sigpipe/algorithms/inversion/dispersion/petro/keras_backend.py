"""keras made importable for a Silex network (prepare_keras): its backend, and a stand-in for
TensorFlow where none is installed. sigpipe's Silex and silex call it before keras's first
import."""

import importlib.machinery
import importlib.util
import os
import sys

# keras's backend unless the program names another (KERAS_BACKEND): torch, sigpipe's silex extra's.
DEFAULT_KERAS_BACKEND = "torch"


class _StubTensorShape:
    pass


class _StubDType:
    pass


class _StubTypeSpec:
    pass


def prepare_keras() -> None:
    """Before keras's first import (it reads its settings then): its backend torch unless the
    program names another (KERAS_BACKEND; the device keras runs on is the program's to choose,
    KERAS_TORCH_DEVICE: a GPU torch finds, else the CPU), and, only where no TensorFlow is
    installed (a program's own is never stood in for), a stub of the four names keras and keras-hub
    reach in it. keras-hub >=0.31 (what `keras-nlp` re-exports) imports TF-only model converters
    from its top-level __init__, though Silex uses only its core NLP layers, and keras's own
    save/load code probes tf.TensorShape, tf.DType, tf.TypeSpec and tf.dtypes to special-case real
    TensorFlow tensors, which a torch-backend model never makes. TensorFlow has no wheels for
    Python 3.14: without the stub keras-nlp, and keras's model loading, cannot import. To remove
    once keras-hub imports those converters lazily or TensorFlow ships 3.14 wheels."""
    os.environ.setdefault("KERAS_BACKEND", DEFAULT_KERAS_BACKEND)
    if "tensorflow" in sys.modules or importlib.util.find_spec("tensorflow") is not None:
        return
    stub = importlib.util.module_from_spec(
        importlib.machinery.ModuleSpec("tensorflow", loader=None)
    )
    setattr(stub, "TensorShape", _StubTensorShape)  # noqa: B010
    setattr(stub, "DType", _StubDType)  # noqa: B010
    setattr(stub, "TypeSpec", _StubTypeSpec)  # noqa: B010
    setattr(stub, "dtypes", object())  # noqa: B010
    sys.modules["tensorflow"] = stub
