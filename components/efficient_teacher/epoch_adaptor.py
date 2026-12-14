"""Epoch Adaptor (paper Sec. 3.3). Not implemented in this draft; enabling either flag raises.

1. Domain adaptation (burn-in): a domain classifier behind a gradient reversal layer on the neck features
   tells labeled from unlabeled images; loss weight 0.1 (Eq. 7-8).
2. Distribution adaptation (SSOD): per-class tau_low / tau_high, recomputed every epoch from the sorted teacher
   scores so that the number of accepted boxes follows the class distribution of the labeled set (Eq. 9-10,
   alpha = 60 %).
"""

from __future__ import annotations

from components.efficient_teacher.efficient_teacher_defs import EfficientTeacherConfig


def check_supported(cfg: EfficientTeacherConfig) -> None:
    if cfg.domain_adaptation:
        raise NotImplementedError("domain_adaptation is not implemented yet")
    if cfg.adaptive_thresholds:
        raise NotImplementedError("adaptive_thresholds is not implemented yet")
