"""eeg-leakguard: Lightweight auditing for biosignal machine learning pipelines.

Core runtime depends strictly on ``numpy``, ``scipy``, and the Python standard
library. Optional framework adapters (``scikit-learn``, ``MNE-Python``,
``PyTorch``) use lazy imports inside adapter functions only.
"""

from __future__ import annotations

from eeg_leakguard.adapters import (
    from_mne_epochs,
    from_sklearn_cv,
    from_torch_logits,
)
from eeg_leakguard.calibration import (
    TemperatureScaler,
    audit_calibration,
    compute_ece,
    compute_subject_ece,
    compute_subject_level_calibration,
)
from eeg_leakguard.ood import (
    KNNScorer,
    MahalanobisScorer,
    MSPScorer,
    audit_ood,
    compute_ood_metrics,
)
from eeg_leakguard.overlap import (
    audit_guard_band_curve,
    audit_near_duplicates,
    audit_overlap,
    audit_window_overlap,
)
from eeg_leakguard.schema import (
    PACKAGE_VERSION,
    SCHEMA_VERSION,
    AuditReport,
    AuditStatus,
    CalibrationAuditResult,
    ExitCode,
    Finding,
    InputFingerprint,
    OODAuditResult,
    OverlapAuditResult,
    Severity,
    SplitAuditResult,
    TemperatureScalingResult,
    fingerprint_array,
    fingerprint_file,
    fingerprint_mapping,
    get_audit_report_json_schema,
)
from eeg_leakguard.splits import (
    audit_cv_splits,
    audit_splits,
)

__version__: str = PACKAGE_VERSION

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "ExitCode",
    "Severity",
    "AuditStatus",
    "Finding",
    "InputFingerprint",
    "SplitAuditResult",
    "OverlapAuditResult",
    "TemperatureScalingResult",
    "CalibrationAuditResult",
    "OODAuditResult",
    "AuditReport",
    "fingerprint_array",
    "fingerprint_mapping",
    "fingerprint_file",
    "get_audit_report_json_schema",
    "audit_splits",
    "audit_cv_splits",
    "audit_overlap",
    "audit_window_overlap",
    "audit_near_duplicates",
    "audit_guard_band_curve",
    "audit_calibration",
    "compute_ece",
    "compute_subject_ece",
    "compute_subject_level_calibration",
    "TemperatureScaler",
    "audit_ood",
    "compute_ood_metrics",
    "MSPScorer",
    "MahalanobisScorer",
    "KNNScorer",
    "from_sklearn_cv",
    "from_mne_epochs",
    "from_torch_logits",
]
