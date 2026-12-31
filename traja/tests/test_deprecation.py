import subprocess
import sys
import warnings

import pytest

import traja
from traja._deprecation import deprecated


def test_function_warns_and_works():
    @deprecated
    def add(a, b=1):
        """Add."""
        return a + b

    with pytest.warns(FutureWarning, match="add is deprecated.*26.0") as record:
        assert add(1, b=2) == 3
    # The warning points at the code of the user
    assert record[0].filename == __file__
    assert add.__doc__ == "Add."


def test_class_warns_once_and_works():
    @deprecated
    class Model:
        def __init__(self, size):
            self.size = size

    with pytest.warns(FutureWarning, match="Model is deprecated") as record:
        model = Model(size=3)
    assert len(record) == 1
    assert isinstance(model, Model) and model.size == 3


def test_models_and_loader_warn_once():
    pytest.importorskip("torch")
    with pytest.warns(FutureWarning) as record:
        traja.models.LSTM(input_size=2, hidden_size=4, output_size=2)
    assert [str(w.message).split()[0] for w in record] == ["LSTM"]

    df = traja.generate(n=200, seed=0)[["x", "y"]]
    df["ID"] = 0
    with pytest.warns(FutureWarning) as record:
        traja.dataset.MultiModalDataLoader(
            df, batch_size=2, n_past=5, n_future=5, num_workers=0, split_by_id=False
        )
    names = [str(w.message).split()[0] for w in record if w.category is FutureWarning]
    assert names == ["MultiModalDataLoader"]


def test_kept_features_do_not_warn():
    df = traja.generate(n=50, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        df.traja.to_tensor()
        df.traja.augment_rotate(angle=45)
        df.traja.extract_features()


WITHOUT_TORCH = """
import sys, warnings

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ImportError("torch is blocked")

sys.meta_path.insert(0, Blocker())
warnings.filterwarnings("error", message=".*PyTorch.*")
import traja

assert not hasattr(traja.models, "other")
try:
    from traja.models import LSTM
except ImportError as error:
    assert "needs PyTorch" in str(error)
else:
    raise AssertionError("LSTM was imported")
"""


def test_import_without_torch():
    subprocess.run([sys.executable, "-c", WITHOUT_TORCH], check=True)
