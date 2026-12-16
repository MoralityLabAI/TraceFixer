"""Standardized multi-layer TopK SAE towers and covariate-residualized feature scoring."""

from tracefixer.sae.scoring import (
    add_bh_q_values,
    roc_auc,
    score_sae_layer_features,
)
from tracefixer.sae.tower import (
    SAELayerConfig,
    SAETowerResult,
    TopKSAE,
    train_sae_layer,
    train_sae_tower,
)

__all__ = [
    "SAELayerConfig",
    "SAETowerResult",
    "TopKSAE",
    "add_bh_q_values",
    "roc_auc",
    "score_sae_layer_features",
    "train_sae_layer",
    "train_sae_tower",
]
