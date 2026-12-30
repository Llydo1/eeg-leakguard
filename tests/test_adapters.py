"""Unit tests for optional framework adapters in eeg_leakguard.adapters."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import eeg_leakguard
from eeg_leakguard.adapters import (
    from_mne_epochs,
    from_sklearn_cv,
    from_torch_logits,
)


def test_adapters_import_hygiene_subprocess() -> None:
    """Importing and using framework-free paths in adapters loads no optional frameworks."""
    src_dir = str(Path(eeg_leakguard.__file__).resolve().parents[1])
    code = (
        "import sys, json, numpy as np\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "from eeg_leakguard import adapters\n"
        "class _MiniSplit:\n"
        "    def split(self, X, y=None, groups=None):\n"
        "        yield [0, 1], [2, 3]\n"
        "folds = adapters.from_sklearn_cv(_MiniSplit(), np.zeros((4, 2)))\n"
        "logits, y = adapters.from_torch_logits([[1.0, 2.0], [0.5, -0.5]], [1, 0])\n"
        "forbidden = ['sklearn', 'mne', 'torch', 'pydantic']\n"
        "loaded = [\n"
        "    m for m in forbidden\n"
        "    if any(k == m or k.startswith(m + '.') for k in sys.modules)\n"
        "]\n"
        "out = {'n_folds': len(folds), 'shape': list(logits.shape), 'loaded': loaded}\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
    )
    payload = json.loads(proc.stdout.strip())
    assert payload == {"n_folds": 1, "shape": [2, 2], "loaded": []}


def test_from_sklearn_cv_group_kfold() -> None:
    """from_sklearn_cv materializes contiguous int64 folds from real GroupKFold."""
    model_selection = pytest.importorskip("sklearn.model_selection")
    X = np.arange(36, dtype=np.float64).reshape(12, 3)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.array(["s1", "s1", "s1", "s2", "s2", "s2", "s3", "s3", "s3", "s4", "s4", "s4"])

    splitter = model_selection.GroupKFold(n_splits=4)
    folds = from_sklearn_cv(splitter, X, y=y, groups=groups)

    assert len(folds) == 4
    seen_val: list[int] = []
    for train_idx, val_idx in folds:
        assert train_idx.dtype == np.int64
        assert val_idx.dtype == np.int64
        assert train_idx.ndim == 1
        assert val_idx.ndim == 1
        assert train_idx.flags["C_CONTIGUOUS"]
        assert val_idx.flags["C_CONTIGUOUS"]
        assert set(train_idx.tolist()).isdisjoint(val_idx.tolist())
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
        seen_val.extend(val_idx.tolist())
    assert sorted(seen_val) == list(range(12))


def test_from_sklearn_cv_stratified_group_kfold() -> None:
    """from_sklearn_cv works cleanly with real StratifiedGroupKFold."""
    model_selection = pytest.importorskip("sklearn.model_selection")
    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 4))
    groups = np.repeat(["sub-01", "sub-02", "sub-03", "sub-04", "sub-05", "sub-06"], 4)
    y = np.tile([0, 0, 1, 1], 6)

    splitter = model_selection.StratifiedGroupKFold(n_splits=3)
    folds = from_sklearn_cv(splitter, X, y=y, groups=groups)

    assert len(folds) == 3
    for train_idx, val_idx in folds:
        assert train_idx.dtype == np.int64
        assert val_idx.dtype == np.int64
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
        assert set(y[val_idx]) == {0, 1}


def test_from_sklearn_cv_validation_errors() -> None:
    """from_sklearn_cv rejects invalid splitters, empty folds, bad dtypes, and OOB indices."""
    X = np.zeros((6, 2))

    with pytest.raises(TypeError, match="pip install eeg-leakguard\\[sklearn\\]"):
        from_sklearn_cv(object(), X)

    with pytest.raises(TypeError, match="callable .split"):
        from_sklearn_cv(None, X)

    class _ZeroFoldSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            return iter(())

    with pytest.raises(ValueError, match="zero folds"):
        from_sklearn_cv(_ZeroFoldSplitter(), X)

    class _EmptyValSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield ([0, 1, 2], [])

    with pytest.raises(ValueError, match="must not be empty"):
        from_sklearn_cv(_EmptyValSplitter(), X)

    class _FloatIdxSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield (np.array([0.0, 1.0]), np.array([2, 3]))

    with pytest.raises(ValueError, match="must be integers"):
        from_sklearn_cv(_FloatIdxSplitter(), X)

    class _BoolIdxSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield (np.array([True, False]), np.array([2, 3]))

    with pytest.raises(ValueError, match="must be integers"):
        from_sklearn_cv(_BoolIdxSplitter(), X)

    class _TwoDSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield (np.array([[0, 1]]), np.array([2, 3]))

    with pytest.raises(ValueError, match="must be 1D"):
        from_sklearn_cv(_TwoDSplitter(), X)

    class _OOBSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield (np.array([0, 1, 99]), np.array([2, 3]))

    with pytest.raises(ValueError, match="out-of-bounds"):
        from_sklearn_cv(_OOBSplitter(), X)

    class _NegSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield (np.array([-1, 1]), np.array([2, 3]))

    with pytest.raises(ValueError, match="non-negative"):
        from_sklearn_cv(_NegSplitter(), X)

    class _BadTupleSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield ([0], [1], [2])

    with pytest.raises(ValueError, match="unpack into"):
        from_sklearn_cv(_BadTupleSplitter(), X)


def test_from_torch_logits_real_tensors() -> None:
    """from_torch_logits safely detaches grad-enabled 1D/2D/bfloat16 torch tensors."""
    torch = pytest.importorskip("torch")

    # 2D logits with requires_grad=True, without y_true
    t_logits = torch.tensor(
        [[1.5, -0.5, 0.2], [-1.0, 2.0, 0.0]], dtype=torch.float32, requires_grad=True
    )
    out_only = from_torch_logits(t_logits)
    assert isinstance(out_only, np.ndarray)
    assert out_only.dtype == np.float64
    assert out_only.shape == (2, 3)
    assert out_only.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out_only, [[1.5, -0.5, 0.2], [-1.0, 2.0, 0.0]], rtol=1e-6)

    # 2D non-contiguous logits with y_true tensor
    t_transposed = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True).T
    t_y = torch.tensor([0, 2], dtype=torch.int32)
    logits_np, y_np = from_torch_logits(t_transposed, y_true=t_y)
    assert logits_np.shape == (2, 3)
    assert logits_np.dtype == np.float64
    assert logits_np.flags["C_CONTIGUOUS"]
    assert y_np.dtype == np.int64
    assert y_np.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(y_np, np.array([0, 2], dtype=np.int64))

    # 1D binary logits with requires_grad=True
    t_bin = torch.tensor([0.8, -1.2, 2.4], dtype=torch.float32, requires_grad=True)
    t_y_bin = torch.tensor([1, 0, 1], dtype=torch.long)
    bin_logits, bin_y = from_torch_logits(t_bin, y_true=t_y_bin)
    assert bin_logits.shape == (3,)
    assert bin_logits.dtype == np.float64
    np.testing.assert_array_equal(bin_y, np.array([1, 0, 1], dtype=np.int64))

    # bfloat16 tensor conversion
    t_bf16 = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=torch.bfloat16)
    bf16_np = from_torch_logits(t_bf16)
    assert bf16_np.dtype == np.float64
    np.testing.assert_allclose(bf16_np, [[1.0, -2.0], [0.5, 0.25]], atol=1e-2)

    # Non-finite torch tensor rejected
    t_nan = torch.tensor([[1.0, float("nan")]], requires_grad=True)
    with pytest.raises(ValueError, match="finite"):
        from_torch_logits(t_nan)


def test_from_torch_logits_numpy_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """from_torch_logits works on NumPy/list/duck-typed inputs even when torch is unavailable."""
    monkeypatch.setitem(sys.modules, "torch", None)

    arr_2d = np.asfortranarray(np.array([[0.1, 0.9], [2.0, -1.0]], dtype=np.float32))
    out, y = from_torch_logits(arr_2d, y_true=[1, 0])
    assert out.dtype == np.float64
    assert out.flags["C_CONTIGUOUS"]
    assert y.dtype == np.int64
    assert y.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out, arr_2d)
    np.testing.assert_array_equal(y, np.array([1, 0], dtype=np.int64))

    # Duck-typed tensor object
    class _FakeTensor:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._data

    duck_out = from_torch_logits(_FakeTensor(np.array([1.2, -0.3], dtype=np.float32)))
    assert duck_out.dtype == np.float64
    np.testing.assert_allclose(duck_out, [1.2, -0.3], rtol=1e-6)

    # Validation edge cases
    with pytest.raises(ValueError, match="1D \\(N,\\) or 2D \\(N, C\\)"):
        from_torch_logits(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="must not be empty"):
        from_torch_logits(np.empty((0, 2)))
    with pytest.raises(ValueError, match="numeric"):
        from_torch_logits(np.array([True, False]))
    with pytest.raises(ValueError, match="finite"):
        from_torch_logits([1.0, float("inf")])
    with pytest.raises(ValueError, match="1D"):
        from_torch_logits([[1.0, 2.0], [3.0, 4.0]], y_true=[[0], [1]])
    with pytest.raises(ValueError, match="integer class labels"):
        from_torch_logits([[1.0, 2.0], [3.0, 4.0]], y_true=[0.0, 1.0])
    with pytest.raises(ValueError, match="integer class labels"):
        from_torch_logits([[1.0, 2.0], [3.0, 4.0]], y_true=[True, False])
    with pytest.raises(ValueError, match="Length mismatch"):
        from_torch_logits([[1.0, 2.0], [3.0, 4.0]], y_true=[0, 1, 0])


def _make_fake_mne_module() -> tuple[types.ModuleType, type[Any]]:
    """Build a minimal fake ``mne`` module exposing ``BaseEpochs``."""
    fake_mne = types.ModuleType("mne")

    class BaseEpochs:
        def __init__(
            self,
            *,
            events: np.ndarray,
            sfreq: float,
            tmin: float,
            tmax: float,
            metadata: Any = None,
            data: np.ndarray | None = None,
        ) -> None:
            self.events = events
            self.info = {"sfreq": sfreq}
            self.tmin = tmin
            self.tmax = tmax
            self.metadata = metadata
            self._data = data
            self.get_data_called = False

        def get_data(self) -> np.ndarray:
            self.get_data_called = True
            assert self._data is not None
            return self._data

    fake_mne.BaseEpochs = BaseEpochs  # type: ignore[attr-defined]
    return fake_mne, BaseEpochs


def test_from_mne_epochs_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """from_mne_epochs raises a clear ImportError with install command when mne is absent."""
    monkeypatch.setitem(sys.modules, "mne", None)
    with pytest.raises(ImportError, match="pip install eeg-leakguard\\[mne\\]"):
        from_mne_epochs(object())


def test_from_mne_epochs_interval_metadata_and_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """from_mne_epochs computes exact starts/ends/timestamps, metadata, and optional windows."""
    fake_mne, BaseEpochs = _make_fake_mne_module()
    monkeypatch.setitem(sys.modules, "mne", fake_mne)

    class _FakeColumn:
        def __init__(self, values: list[Any]) -> None:
            self._values = values

        def to_numpy(self) -> np.ndarray:
            return np.asarray(self._values)

    class _FakeDataFrame:
        def __init__(self, cols: dict[str, list[Any]]) -> None:
            self.columns = list(cols.keys())
            self._cols = {k: _FakeColumn(v) for k, v in cols.items()}

        def __getitem__(self, key: str) -> _FakeColumn:
            return self._cols[key]

    events = np.array(
        [
            [500, 0, 1],
            [1000, 0, 2],
            [1500, 0, 1],
        ],
        dtype=np.int64,
    )
    meta = _FakeDataFrame(
        {
            "subj_id": ["sub-01", "sub-01", "sub-02"],
            "session": ["ses-01", "ses-01", "ses-01"],
            "run": ["run-1", "run-2", "run-1"],
            "split": ["train", "train", "test"],
        }
    )
    raw_windows = np.arange(3 * 2 * 5, dtype=np.float32).reshape(3, 2, 5)
    epochs = BaseEpochs(
        events=events,
        sfreq=250.0,
        tmin=-0.2,
        tmax=0.8,
        metadata=meta,
        data=raw_windows,
    )

    # Without extract_data: get_data() is NOT invoked
    extracted = from_mne_epochs(
        epochs,
        subject_col="subj_id",
        block_col="run",
        extract_data=False,
    )
    assert not epochs.get_data_called
    assert "windows" not in extracted
    assert extracted["sfreq"] == 250.0
    np.testing.assert_allclose(extracted["timestamps"], [2.0, 4.0, 6.0])
    np.testing.assert_allclose(extracted["starts"], [1.8, 3.8, 5.8])
    np.testing.assert_allclose(extracted["ends"], [2.8, 4.8, 6.8])
    assert extracted["labels"].dtype == np.int64
    np.testing.assert_array_equal(extracted["labels"], [1, 2, 1])
    np.testing.assert_array_equal(extracted["subjects"], ["sub-01", "sub-01", "sub-02"])
    np.testing.assert_array_equal(extracted["sessions"], ["ses-01", "ses-01", "ses-01"])
    np.testing.assert_array_equal(extracted["blocks"], ["run-1", "run-2", "run-1"])
    np.testing.assert_array_equal(extracted["splits"], ["train", "train", "test"])

    # With extract_data=True and dict metadata (partial columns)
    epochs_dict = BaseEpochs(
        events=events,
        sfreq=250.0,
        tmin=0.0,
        tmax=1.0,
        metadata={"subject": ["s1", "s1", "s2"]},
        data=raw_windows,
    )
    extracted_with_data = from_mne_epochs(epochs_dict, extract_data=True)
    assert epochs_dict.get_data_called
    assert "subjects" in extracted_with_data
    assert "sessions" not in extracted_with_data
    assert "blocks" not in extracted_with_data
    assert "splits" not in extracted_with_data
    assert extracted_with_data["windows"].dtype == np.float64
    assert extracted_with_data["windows"].flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(extracted_with_data["windows"], raw_windows)


def test_from_mne_epochs_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """from_mne_epochs validates BaseEpochs type, sfreq, boundaries, events, metadata, and data."""
    fake_mne, BaseEpochs = _make_fake_mne_module()
    monkeypatch.setitem(sys.modules, "mne", fake_mne)

    with pytest.raises(TypeError, match="mne.BaseEpochs"):
        from_mne_epochs("not_an_epochs")

    valid_events = np.array([[100, 0, 1], [200, 0, 2]])

    bad_sfreq = BaseEpochs(events=valid_events, sfreq=0.0, tmin=0.0, tmax=1.0)
    with pytest.raises(ValueError, match="sfreq"):
        from_mne_epochs(bad_sfreq)

    bad_bounds = BaseEpochs(events=valid_events, sfreq=100.0, tmin=1.0, tmax=1.0)
    with pytest.raises(ValueError, match="tmax"):
        from_mne_epochs(bad_bounds)

    empty_events = BaseEpochs(
        events=np.empty((0, 3), dtype=np.int64), sfreq=100.0, tmin=0.0, tmax=1.0
    )
    with pytest.raises(ValueError, match="must not be empty"):
        from_mne_epochs(empty_events)

    bad_meta_len = BaseEpochs(
        events=valid_events,
        sfreq=100.0,
        tmin=0.0,
        tmax=1.0,
        metadata={"subject": ["only_one"]},
    )
    with pytest.raises(ValueError, match="length 2"):
        from_mne_epochs(bad_meta_len)

    nan_data = BaseEpochs(
        events=valid_events,
        sfreq=100.0,
        tmin=0.0,
        tmax=1.0,
        data=np.array([[[1.0, np.nan]], [[2.0, 3.0]]]),
    )
    with pytest.raises(ValueError, match="non-finite"):
        from_mne_epochs(nan_data, extract_data=True)


def test_from_mne_epochs_real_mne_integration() -> None:
    """Real MNE-Python EpochsArray integrates cleanly with from_mne_epochs and audits."""
    mne = pytest.importorskip("mne")
    pd = pytest.importorskip("pandas")

    sfreq = 128.0
    n_epochs, n_channels, n_times = 6, 4, 256
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 1e-6, size=(n_epochs, n_channels, n_times))
    info = mne.create_info(
        ch_names=[f"EEG{i}" for i in range(n_channels)],
        sfreq=sfreq,
        ch_types="eeg",
    )
    events = np.column_stack(
        [
            np.array([0, 128, 256, 384, 512, 640], dtype=np.int64),
            np.zeros(n_epochs, dtype=np.int64),
            np.array([1, 2, 1, 2, 1, 2], dtype=np.int64),
        ]
    )
    metadata = pd.DataFrame(
        {
            "subject": ["sub-01", "sub-01", "sub-01", "sub-02", "sub-02", "sub-02"],
            "session": ["ses-01"] * 6,
            "block": ["run-01"] * 6,
            "split": ["train", "train", "test", "test", "test", "test"],
        }
    )
    epochs = mne.EpochsArray(
        data,
        info,
        events=events,
        tmin=0.0,
        event_id={"rest": 1, "task": 2},
        metadata=metadata,
        verbose=False,
    )

    extracted = from_mne_epochs(
        epochs,
        subject_col="subject",
        session_col="session",
        block_col="block",
        split_col="split",
        extract_data=True,
    )
    assert extracted["sfreq"] == pytest.approx(sfreq)
    assert extracted["windows"].shape == (n_epochs, n_channels, n_times)
    assert extracted["windows"].dtype == np.float64
    assert extracted["starts"].shape == (n_epochs,)
    assert extracted["ends"].shape == (n_epochs,)
    assert np.all(extracted["ends"] > extracted["starts"])
    np.testing.assert_array_equal(extracted["labels"], [1, 2, 1, 2, 1, 2])
    np.testing.assert_array_equal(
        extracted["subjects"], ["sub-01", "sub-01", "sub-01", "sub-02", "sub-02", "sub-02"]
    )
    np.testing.assert_array_equal(
        extracted["splits"], ["train", "train", "test", "test", "test", "test"]
    )

    from eeg_leakguard.splits import audit_splits

    sp = audit_splits(
        splits=extracted["splits"],
        subjects=extracted["subjects"],
        sessions=extracted["sessions"],
        blocks=extracted["blocks"],
        timestamps=extracted["timestamps"],
    )
    assert sp.subject_overlaps == {"train__test": ["sub-01"]}

