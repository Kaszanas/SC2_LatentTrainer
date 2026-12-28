"""Tests for the encoder variants and ablation rows of the event model."""

import json
from pathlib import Path

import pytest
import torch
from test_event_guided_vae import (
    _batch,
    _loader,
    _module,
    _perturb_after,
    _split,
    _swap,
    _trainer,
)

from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSequenceDataset
from latent_trainer.models.ablations import ABLATIONS, prepare_ablation
from latent_trainer.models.event_guided_vae import LEVEL1_MODES, final_state

VARIANTS = [
    *({"level1_mode": mode} for mode in LEVEL1_MODES),
    {"joint": True},
    {"adversary_on_mu": True},
]
IDS = [*LEVEL1_MODES, "joint", "adversary_on_mu"]


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_variant_is_causal(variant):
    """Changing anything after tick t leaves every output up to t unchanged."""
    split = _split()
    module = _module(split, **variant).eval()
    batch = _batch(split, range(4))
    tick = 4
    with torch.no_grad():
        mu, logvar = module.model.encode(batch)
        mu2, logvar2 = module.model.encode(_perturb_after(batch, tick))
    keep = slice(0, tick + 1)
    assert torch.allclose(mu[:, :, keep], mu2[:, :, keep], atol=1e-5)
    assert torch.allclose(logvar[:, :, keep], logvar2[:, :, keep], atol=1e-5)
    assert not torch.allclose(mu[:, :, tick + 1 :], mu2[:, :, tick + 1 :])


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_variant_logit_equals_the_cut_game(variant):
    """One pass gives the same per-tick prediction as the game cut there."""
    split = _split()
    module = _module(split, **variant).eval()
    games, tick = [2, 5], 3
    batch = _batch(split, games)
    loop = int(batch["slice_loops"][0, 0, tick])
    cropped_set = EventSequenceDataset(
        split, drop_tail_frac=0.0, crop=loop / GAME_LOOPS_PER_SECOND
    )
    positions = [cropped_set.replay_indices.tolist().index(g) for g in games]
    cropped = collate_event_sequences(
        [cropped_set[p] for p in positions], max_events_per_slice=8
    )
    with torch.no_grad():
        mu, _ = module.model.encode(batch)
        mu_cut, _ = module.model.encode(cropped)
        per_tick = module.model.tick_logits(mu)[:, tick]
        at_cut = module.model.cls(final_state(mu_cut, cropped))[:, 0]
    assert torch.allclose(per_tick, at_cut, atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_variant_ignores_padding_and_slot(variant):
    """Padding changes nothing; swapping the players swaps latents, negates logits."""
    split = _split()
    module = _module(split, **variant).eval()
    with torch.no_grad():
        alone, _ = module.model.encode(_batch(split, [0]))
        padded, _ = module.model.encode(_batch(split, [0, 7]))
        batch = _batch(split, range(6))
        mu, _ = module.model.encode(batch)
        mu_swapped, _ = module.model.encode(_swap(batch))
        logit = module.model.tick_logits(mu)
        logit_swapped = module.model.tick_logits(mu_swapped)
    assert torch.allclose(alone[0], padded[0, :, : alone.shape[2]], atol=1e-5)
    assert torch.allclose(mu_swapped, mu.flip(1), atol=1e-5)
    assert torch.allclose(logit_swapped, -logit, atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_variant_trains_and_round_trips(variant, tmp_path):
    """One epoch trains; the checkpoint restores the variant and its outputs."""
    split = _split()
    module = _module(split, kl_warmup_steps=2, **variant)
    before = {k: v.detach().clone() for k, v in module.state_dict().items()}
    trainer = _trainer(tmp_path)
    trainer.fit(module, _loader(split), _loader(split))
    after = module.state_dict()
    for prefix in ("model.encoder.", "model.outcome_head.", "adversarial_classifier."):
        assert any(
            k.startswith(prefix) and not torch.equal(before[k], after[k])
            for k in before
        ), prefix
    path = tmp_path / "variant.ckpt"
    trainer.save_checkpoint(path)
    loaded = type(module).load_from_checkpoint(path, map_location="cpu").eval()
    module.eval()
    batch = _batch(split, range(3))
    with torch.no_grad():
        restored = loaded.model.encode(batch)[0]
        assert torch.allclose(restored, module.model.encode(batch)[0])


def test_default_creates_no_extra_parameters():
    """Variants only add parameters; the default has the published names."""
    split = _split()
    default = set(_module(split).state_dict())
    for variant in VARIANTS[1:]:
        assert default <= set(_module(split, **variant).state_dict())


def test_published_checkpoint_still_loads():
    """The served event_v1 checkpoint loads strictly into today's class."""
    results = Path("output/hpo/event_v1/final_results.json")
    if not results.exists():
        pytest.skip("no event_v1 run on this machine")
    checkpoint = Path(json.loads(results.read_text())["served"]["checkpoint"])
    if not checkpoint.exists():
        pytest.skip("served checkpoint missing")
    from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

    loaded = LitEventGuidedVAE.load_from_checkpoint(checkpoint, map_location="cpu")
    assert loaded.model.level1_mode == "query" and not loaded.model.joint


def test_unknown_level1_mode_is_refused():
    """A typo in the design name fails loudly."""
    with pytest.raises(ValueError, match="level1_mode"):
        _module(_split(), level1_mode="attention")


def test_tail_slices_cut_each_game_by_its_own_amount():
    """Per-game tails replace the share; at least one slice is kept."""
    split = _split(n=4)
    share = EventSequenceDataset(split, drop_tail_frac=0.0)
    cut = EventSequenceDataset(
        split, drop_tail_frac=0.0, tail_slices=torch.tensor([0, 3, 100, 1])
    )
    assert cut.keep_slices[0] == share.keep_slices[0]
    assert cut.keep_slices[1] == share.keep_slices[1] - 3
    assert cut.keep_slices[2] == 1
    assert cut.horizon_loops[3] < share.horizon_loops[3]
    with pytest.raises(ValueError, match="tail_slices"):
        EventSequenceDataset(split, tail_slices=torch.tensor([1, 2]))


def test_ablation_config_copies_the_baseline_with_one_change(tmp_path):
    """A row's config is the baseline's plus its change; a clash is refused."""
    base = tmp_path / "event_v1"
    base.mkdir()
    (base / "best_config.json").write_text(
        json.dumps({"params": {"d_model": 64, "dropout": 0.1}, "cache_sha256": "abc"})
    )
    row = tmp_path / "event_v1_A4"
    written = prepare_ablation(base, row, "A4")
    assert written["params"] == {
        "d_model": 64,
        "dropout": 0.1,
        "level1_mode": "contextual",
    }
    assert written["cache_sha256"] == "abc"
    assert prepare_ablation(base, row, "A4")["params"] == written["params"]
    with pytest.raises(ValueError, match="different"):
        prepare_ablation(base, row, "A0")
    assert set(ABLATIONS) == {"A0", "A2", "A3", "A4", "J", "D", "T15", "Tc", "T0"}
    # T0 trains on the game ends and may never be served:
    assert ABLATIONS["T0"]["config"] == {"drop_tail_frac": 0.0}
    assert ABLATIONS["T0"]["servable"] is False
