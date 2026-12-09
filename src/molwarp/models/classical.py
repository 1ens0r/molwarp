"""Classical property-prediction baseline: ECFP4 + RDKit 2D descriptors + XGBoost.

Used as the non-neural control for QM9 / ADMET property prediction. Features are
the concatenation of a 2048-bit Morgan (radius 2, ECFP4-equivalent) fingerprint
and the RDKit 2D descriptor block, exactly as required by the Phase 1-2
baseline matrix.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # RDKit is imported eagerly so featurization helpers are always available.
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
except Exception:  # pragma: no cover - surfaced lazily on use
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    rdFingerprintGenerator = None  # type: ignore[assignment]

try:  # Avoid a hard import cycle; the canonical target order lives in transformer.
    from .transformer import QM9_TARGETS
except Exception:  # pragma: no cover
    QM9_TARGETS = ("mu", "alpha", "gap", "homo", "lumo", "r2")  # type: ignore[assignment]

__all__ = [
    "ClassicalBaseline",
    "XGBoostBaseline",
    "featurize_molecules",
    "featurize_smiles",
    "morgan_fingerprint",
    "rdkit_descriptors",
    "descriptor_names",
]


def _require_rdkit() -> None:
    if Chem is None or Descriptors is None:
        raise ImportError(
            "RDKit is required for the classical baseline. Install with `uv pip install rdkit`."
        )


def _to_mol(mol_or_smiles: Any):
    _require_rdkit()
    if isinstance(mol_or_smiles, str):
        return Chem.MolFromSmiles(mol_or_smiles)
    return mol_or_smiles


def descriptor_names() -> list[str]:
    """Deterministic, sorted list of RDKit 2D descriptor names."""
    _require_rdkit()
    names = getattr(Descriptors, "_descList", [])
    return sorted(str(name) for name, _ in names)


_DESCRIPTOR_NAMES_CACHE: list[str] | None = None


def _cached_descriptor_names() -> list[str]:
    global _DESCRIPTOR_NAMES_CACHE
    if _DESCRIPTOR_NAMES_CACHE is None:
        _DESCRIPTOR_NAMES_CACHE = descriptor_names()
    return _DESCRIPTOR_NAMES_CACHE


def morgan_fingerprint(
    mol_or_smiles: Any, radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    """Return a 2048-bit Morgan (ECFP4-equivalent) fingerprint as ``uint8`` bits."""
    mol = _to_mol(mol_or_smiles)
    out = np.zeros(n_bits, dtype=np.float32)
    if mol is None:
        return out
    if rdFingerprintGenerator is not None and hasattr(rdFingerprintGenerator, "GetMorganGenerator"):
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = generator.GetFingerprint(mol)
    else:  # pragma: no cover - legacy RDKit fallback
        from rdkit.Chem import AllChem

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    from rdkit import DataStructs

    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.astype(np.float32)


def rdkit_descriptors(mol_or_smiles: Any) -> np.ndarray:
    """Return the full RDKit 2D descriptor vector in :func:`descriptor_names` order."""
    _require_rdkit()
    mol = _to_mol(mol_or_smiles)
    names = _cached_descriptor_names()
    if mol is None:
        return np.zeros(len(names), dtype=np.float32)

    values: dict[str, float]
    try:
        values = dict(Descriptors.CalcMolDescriptors(mol, missingVal=0.0))
    except Exception:  # pragma: no cover - very old RDKit
        values = {}
        for name, fn in Descriptors._descList:
            try:
                values[str(name)] = float(fn(mol))
            except Exception:
                values[str(name)] = 0.0

    vec = np.empty(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        try:
            vec[i] = float(values.get(name, 0.0))
        except Exception:
            vec[i] = 0.0
    return np.nan_to_num(vec, nan=0.0, posinf=1e6, neginf=-1e6)


def featurize_molecules(
    molecules: Iterable[Any],
    radius: int = 2,
    n_bits: int = 2048,
    use_descriptors: bool = True,
) -> np.ndarray:
    """Featurize an iterable of RDKit mols or SMILES strings into a 2D matrix."""
    rows: list[np.ndarray] = []
    for item in molecules:
        parts = [morgan_fingerprint(item, radius=radius, n_bits=n_bits)]
        if use_descriptors:
            parts.append(rdkit_descriptors(item))
        rows.append(np.concatenate(parts))
    if not rows:
        width = n_bits + (len(_cached_descriptor_names()) if use_descriptors else 0)
        return np.zeros((0, width), dtype=np.float32)
    return np.vstack(rows).astype(np.float32)


def featurize_smiles(
    smiles: Iterable[str],
    radius: int = 2,
    n_bits: int = 2048,
    use_descriptors: bool = True,
) -> np.ndarray:
    """Alias of :func:`featurize_molecules` for SMILES input."""
    return featurize_molecules(
        smiles, radius=radius, n_bits=n_bits, use_descriptors=use_descriptors
    )


def _as_2d_targets(targets: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | np.ndarray):
    if isinstance(targets, Mapping):
        keys = list(targets.keys())
        if all(k in keys for k in QM9_TARGETS):
            keys = list(QM9_TARGETS)
        else:
            keys = sorted(keys)
        return np.column_stack([np.asarray(targets[k], dtype=np.float64) for k in keys]), keys
    arr = np.asarray(targets, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr, [f"target_{i}" for i in range(arr.shape[1])]


class ClassicalBaseline:
    """XGBoost regressor over ECFP4 + RDKit 2D descriptors (multi-target)."""

    def __init__(
        self,
        n_bits: int = 2048,
        radius: int = 2,
        use_descriptors: bool = True,
        n_estimators: int = 400,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        reg_lambda: float = 1.0,
        n_jobs: int = -1,
        random_state: int = 0,
        **xgb_kwargs: Any,
    ) -> None:
        self.n_bits = int(n_bits)
        self.radius = int(radius)
        self.use_descriptors = bool(use_descriptors)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.n_jobs = int(n_jobs)
        self.random_state = int(random_state)
        self.xgb_kwargs = dict(xgb_kwargs)
        self.model_ = None
        self.target_names_: list[str] = []
        self.feature_names_: list[str] = self._make_feature_names()

    def _make_feature_names(self) -> list[str]:
        names = [f"morgan_{i}" for i in range(self.n_bits)]
        if self.use_descriptors:
            names += [f"rdkit_{n}" for n in _cached_descriptor_names()]
        return names

    @property
    def feature_dim(self) -> int:
        return len(self.feature_names_)

    def featurize(self, molecules: Iterable[Any]) -> np.ndarray:
        return featurize_molecules(
            molecules,
            radius=self.radius,
            n_bits=self.n_bits,
            use_descriptors=self.use_descriptors,
        )

    def fit(
        self,
        molecules: Iterable[Any],
        targets: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | np.ndarray,
    ) -> "ClassicalBaseline":
        try:
            import xgboost as xgb
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise ImportError(
                "xgboost is required for the classical baseline: `uv pip install xgboost`."
            ) from exc

        x = self.featurize(molecules)
        y, names = _as_2d_targets(targets)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"Feature rows {x.shape[0]} != target rows {y.shape[0]}")
        self.target_names_ = names

        params = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            tree_method="hist",
        )
        params.update(self.xgb_kwargs)

        if y.shape[1] == 1:
            self.model_ = xgb.XGBRegressor(**params).fit(x, y[:, 0])
        else:
            from sklearn.multioutput import MultiOutputRegressor

            self.model_ = MultiOutputRegressor(xgb.XGBRegressor(**params)).fit(x, y)
        return self

    def predict(self, molecules: Iterable[Any]) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ClassicalBaseline.fit must be called before predict")
        x = self.featurize(molecules)
        out = np.asarray(self.model_.predict(x), dtype=np.float64)
        if out.ndim == 1:
            out = out[:, None]
        return out

    def mae(self, molecules: Iterable[Any], targets: Sequence[Sequence[float]]) -> np.ndarray:
        pred = self.predict(molecules)
        y, _ = _as_2d_targets(targets)
        return np.abs(pred - y).mean(axis=0)


# Descriptive alias matching the baseline name used in experiment tables.
XGBoostBaseline = ClassicalBaseline
