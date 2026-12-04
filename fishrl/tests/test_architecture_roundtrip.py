"""The checkpoint must record EVERY architecture knob the model shapes depend on, and
`config_from_checkpoint` must rebuild those shapes exactly -- otherwise a resized model
fails to reload in the trainer resume path, the eval panels, or the parallel collector.
It must also refuse weights trained against a different observation layout."""
from __future__ import annotations

import pytest

from fishrl.obs.encoder import LAYOUT_ID
from fishrl.train.config import Config
from fishrl.train.train_loop import (ARCH_KEYS, _arch_record, _load_model_state, _model_state,
                                     build_models, config_from_checkpoint)


def _resized() -> Config:
    # a non-default model on every architecture axis
    return Config(device="cpu", d_model=48, tf_layers=2, tf_heads=3, ctx_dim=96,
                  critic_hidden=(64, 32), critic_deckout_aux=0.1, text_change_mode="full")


def test_arch_record_carries_every_arch_key_and_the_layout():
    rec = _arch_record(_resized())
    assert set(ARCH_KEYS) <= set(rec)
    assert rec["layout_id"] == LAYOUT_ID
    assert rec["critic_hidden"] == [64, 32]                     # serialisable form


def test_resized_model_roundtrips_through_the_saved_config():
    cfg = _resized()
    m = build_models(cfg)
    # rebuilding from ONLY the saved config dict must produce load-compatible shapes
    cfg2 = config_from_checkpoint(_arch_record(cfg), device="cpu")
    for k in ARCH_KEYS:
        assert getattr(cfg2, k) == getattr(cfg, k), k
    m2 = build_models(cfg2)
    _load_model_state(m2, _model_state(m))            # raises on any shape mismatch
    # the rebuilt nets really are the resized shape, not the default
    assert m2.actor.backbone.card.name.weight.shape[0] == 48
    assert m2.critic.backbone.card.name.weight.shape[0] == 48
    assert m2.critic.value_head.in_features == 32


def test_overrides_win_over_saved_runtime_knobs_but_not_architecture():
    cfg = _resized()
    rebuilt = config_from_checkpoint(_arch_record(cfg), device="cpu", pool_frac=0.9, iters=7)
    assert rebuilt.pool_frac == 0.9 and rebuilt.iters == 7   # runtime knobs applied
    assert (rebuilt.d_model, rebuilt.ctx_dim, rebuilt.critic_hidden) == (48, 96, (64, 32))


def test_layout_mismatch_is_refused():
    rec = _arch_record(Config())
    with pytest.raises(ValueError, match="layout"):
        config_from_checkpoint(rec | {"layout_id": "000000000000"})
    no_layout = {k: v for k, v in rec.items() if k != "layout_id"}
    with pytest.raises(ValueError, match="layout"):
        config_from_checkpoint(no_layout)
