"""LSWMD.pkl(WM-811K)을 안전하게 읽는 모듈.

왜 필요한가: 인터넷에서 받은 pickle은 읽는 순간 코드가 실행될 수 있다.
그래서 pandas를 직접 불러오지 않고, 허용 목록에 있는 numpy 클래스만 실제로 만들고
pandas 관련 객체는 '상태만 담는 빈 껍데기'로 대체해 읽는다.
사전 점검(pickletools로 opcode만 훑음)에서 이 파일이 참조하는 전역은
pandas DataFrame/BlockManager/Index/RangeIndex, numpy ndarray/dtype/_reconstruct/scalar, slice뿐임을 확인했다.
"""
import pickle

import numpy as np


class _Shell:
    """pandas 객체 대신 상태만 보관하는 껍데기."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.state = None

    def __setstate__(self, state):
        self.state = state


def _new_index(cls, d):
    shell = _Shell()
    shell.state = d
    shell.cls = cls
    return shell


_NUMPY_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
    ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        key = (module, name)
        if key in _NUMPY_ALLOWED:
            return _NUMPY_ALLOWED[key]
        if module in ("__builtin__", "builtins") and name == "slice":
            return slice
        if module == "pandas.indexes.base" and name == "_new_Index":
            return _new_index
        if module.startswith("pandas"):
            return _Shell
        raise pickle.UnpicklingError(f"허용되지 않은 전역: {module}.{name}")


def load_raw(path):
    with open(path, "rb") as f:
        return RestrictedUnpickler(f, encoding="latin1").load()
