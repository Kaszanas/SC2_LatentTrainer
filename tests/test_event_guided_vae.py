"""Tests for the event-stream guided VAE and its Lightning module."""

import functools

import lightning as pl
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.preprocess_events import _flatten_split
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import (
    N_RECON_PAST,
    final_state,
    last_ticks,
)
from latent_trainer.models.lightning.lit_event_guided_vae import (
    LitEventGuidedVAE,
    cutoff_ticks,
    pair_rows,
    tick_weights,
)

VOCAB = ["<PAD>", "<UNK>", "Marine", "SCV", "Zergling"]
SMALL = dict(
    d_model=32,
    n_heads=4,
    n_layers=2,
    latent_dim=8,
    supervised_dim=3,
    decoder_width=32,
    decoder_layers=2,
    dropout=0.0,
)


def _player(n_ticks: int, n_events: int, race: int, seed: int) -> PlayerEventStreams:
    rng = np.random.default_rng(seed)
    ticks = np.arange(n_ticks, dtype=np.int32)
    loops = np.sort(rng.integers(1, (n_ticks - 1) * 160, n_events)).astype(np.int32)
    return PlayerEventStreams(
        stat_values=rng.gamma(2.0, 50.0, (n_ticks, N_STAT_CHANNELS)).astype(np.float32),
        stat_loops=np.maximum(ticks * 160, 1).astype(np.int32),
        stat_tick=ticks,
        evt_type=rng.integers(1, len(EVENT_TYPE_NAMES), n_events).astype(np.int8),
        evt_unit_local=rng.integers(0, 3, n_events).astype(np.int32),
        evt_loops=loops,
        evt_tick=np.minimum(-(-loops // 160), n_ticks - 1).astype(np.int32),
        race=race,
    )


def _split(n: int = 8, seed: int = 0, n_events: int = 30) -> EventSplit:
    samples = [
        ReplayEventSample(
            players=(
                _player(10 + i, n_events, i % 3, seed + 2 * i),
                _player(10 + i, n_events, (i + 1) % 3, seed + 2 * i + 1),
            ),
            local_vocab=["Marine", "SCV", "Zergling"],
            label=i % 2,
        )
        for i in range(n)
    ]
    return EventSplit(**_flatten_split(samples, VOCAB))


def _module(split: EventSplit, **overrides) -> LitEventGuidedVAE:
    kwargs = dict(
        channel_names=list(STAT_CHANNEL_NAMES),
        unit_vocab=VOCAB,
        event_type_names=list(EVENT_TYPE_NAMES),
        race_names=list(RACE_NAMES),
        **SMALL,
    )
    kwargs.update(overrides)
    return LitEventGuidedVAE(**kwargs).fit_input_transform(split.stat_values)


def _batch(split: EventSplit, indices) -> dict:
    dataset = EventSequenceDataset(split, drop_tail_frac=0.0)
    return collate_event_sequences(
        [dataset[i] for i in indices], max_events_per_slice=8
    )


def _swap(batch: dict) -> dict:
    """Swap the two players in every per-player tensor and flip the label."""
    swapped = {}
    for key, value in batch.items():
        if (
            value.dim() >= 2
            and value.shape[1] == 2
            and key not in ("label", "crop_loop")
        ):
            swapped[key] = value.flip(1)
        else:
            swapped[key] = value
    swapped["label"] = 1 - batch["label"]
    return swapped


def test_output_shapes():
    """Latents and one logit per tick; each tick reconstructs Q queried ticks."""
    split = _split()
    module = _module(split).eval()
    batch = _batch(split, range(4))
    out = module(batch)
    slices = batch["slice_mask"].shape[2]
    latent = SMALL["latent_dim"]
    queries = N_RECON_PAST + 2  # the tick itself, earlier ticks, the next tick
    assert out["mu"].shape == out["logvar"].shape == (4, 2, slices, latent)
    assert (
        out["recon"].shape
        == out["target"].shape
        == (4, 2, slices, queries, N_STAT_CHANNELS - 1)
    )
    assert out["recon_valid"].shape == (4, 2, slices, queries)
    assert out["logit"].shape == out["pair_mask"].shape == (4, slices)


def test_padding_does_not_change_the_encoding():
    """A replay encodes the same alone and next to a longer, busier replay."""
    split = _split()
    module = _module(split).eval()
    with torch.no_grad():
        alone, _ = module.model.encode(_batch(split, [0]))
        padded, _ = module.model.encode(_batch(split, [0, 7]))
    n_slices = alone.shape[2]
    assert torch.allclose(alone[0], padded[0, :, :n_slices], atol=1e-5)


def _perturb_after(batch: dict, tick: int) -> dict:
    """Change every real input after ``tick``: stats, event units and types."""
    changed = {key: value.clone() for key, value in batch.items()}
    for game in range(changed["label"].shape[0]):
        for player in range(2):
            real = changed["slice_mask"][game, player, tick + 1 :]
            rows = changed["slice_stat_index"][game, player, tick + 1 :][real]
            changed["stat_values"][game, player, rows] += 500.0
    later = (changed["evt_slice"] > tick) & changed["evt_mask"]
    changed["evt_unit"] = torch.where(later, 2, changed["evt_unit"])
    changed["evt_type"] = torch.where(later, 1, changed["evt_type"])
    return changed


@pytest.mark.parametrize("tick", [0, 4, 8])
def test_outputs_at_a_tick_ignore_everything_after_it(tick):
    """Causality: changing any input after tick t leaves outputs up to t alone."""
    split = _split()
    module = _module(split).eval()
    batch = _batch(split, range(4))
    changed = _perturb_after(batch, tick)
    with torch.no_grad():
        mu, logvar = module.model.encode(batch)
        mu_changed, logvar_changed = module.model.encode(changed)
    keep = slice(0, tick + 1)
    assert torch.allclose(mu[:, :, keep], mu_changed[:, :, keep], atol=1e-5)
    assert torch.allclose(logvar[:, :, keep], logvar_changed[:, :, keep], atol=1e-5)
    assert not torch.allclose(mu[:, :, tick + 1 :], mu_changed[:, :, tick + 1 :])


@pytest.mark.parametrize("tick", [3, 9])
def test_the_logit_at_a_tick_equals_the_game_cut_there(tick):
    """One pass over the whole game gives the cropped game's prediction."""
    split = _split()
    module = _module(split).eval()
    games = [2, 5]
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
        per_tick = module.model.tick_logits(mu)[:, tick]
        mu_cut, _ = module.model.encode(cropped)
        at_cut = module.model.cls(final_state(mu_cut, cropped))[:, 0]
    assert torch.allclose(per_tick, at_cut, atol=1e-5)


def test_reconstruction_queries_forecast_the_next_tick_only_when_it_exists():
    """Query 0 is the tick, earlier queries precede it, the last is t + 1."""
    split = _split()
    module = _module(split).eval()
    batch = _batch(split, [0, 7])
    query, valid = module.model.recon_queries(batch)
    ticks = torch.arange(query.shape[2]).view(1, 1, -1)
    assert torch.equal(query[..., 0], ticks.expand_as(query[..., 0]))
    past = query[..., 1:-1]
    assert ((past < ticks.unsqueeze(-1)) | ~valid[..., 1:-1]).all()
    assert not valid[..., 0, 1:-1].any()  # nothing before the first tick
    following = (ticks + 1).expand_as(query[..., -1])
    assert torch.equal(query[..., -1][valid[..., -1]], following[valid[..., -1]])
    # The last real tick of each stream has no next tick to forecast.
    last = last_ticks(batch)
    for game in range(2):
        for player in range(2):
            assert not valid[game, player, last[game, player], -1]


def test_every_game_weighs_the_same_whatever_its_length():
    """Row weights sum to 1 per batch and are equal across games."""
    split = _split()
    batch = _batch(split, [0, 7])
    games, ticks, weight = pair_rows(batch)
    totals = torch.zeros(2).index_add_(0, games, weight)
    assert torch.allclose(totals, torch.full((2,), 0.5))
    assert torch.allclose(tick_weights(batch).sum(), torch.tensor(1.0))
    assert len(ticks) == int(batch["slice_mask"].all(dim=1).sum())


def test_cutoff_ticks_read_the_last_tick_before_and_skip_short_games():
    """At a cutoff, games that end earlier are left out."""
    split = _split()
    batch = _batch(split, [0, 7])  # 10 and 17 ticks
    cutoff_s = 12 * 160 / GAME_LOOPS_PER_SECOND
    tick, included = cutoff_ticks(batch, cutoff_s)
    assert included.tolist() == [False, True]
    assert int(tick[1]) == 12
    full_tick, full_included = cutoff_ticks(batch, None)
    assert full_included.all() and full_tick.tolist() == [9, 16]


def test_batches_without_index_keys_encode_identically():
    """Older batches lacking evt_slot/slice_valid_index take the fallback path."""
    split = _split()
    module = _module(split).eval()
    batch = _batch(split, range(4))
    bare = {
        k: v for k, v in batch.items() if k not in ("evt_slot", "slice_valid_index")
    }
    with torch.no_grad():
        fast, _ = module.model.encode(batch)
        fallback, _ = module.model.encode(bare)
    assert torch.equal(fast, fallback)


def test_swapping_players_negates_the_logit_exactly():
    """Slot independence by construction: P(swapped) = 1 - P."""
    split = _split()
    module = _module(split).eval()
    batch = _batch(split, range(6))
    with torch.no_grad():
        mu, _ = module.model.encode(batch)
        mu_swapped, _ = module.model.encode(_swap(batch))
        logit = module.model.tick_logits(mu)
        logit_swapped = module.model.tick_logits(mu_swapped)
    assert torch.allclose(mu_swapped, mu.flip(1), atol=1e-5)
    assert torch.allclose(logit_swapped, -logit, atol=1e-5)


def test_heads_are_antisymmetric_for_any_latent():
    """Both the outcome head and the adversary negate under a swap."""
    module = _module(_split())
    z = torch.randn(5, 2, SMALL["latent_dim"])
    head, adversary = module.model.cls, module.adversarial_classifier
    assert torch.allclose(head(z.flip(1)), -head(z), atol=1e-6)
    free = z[:, :, SMALL["supervised_dim"] :]
    assert torch.allclose(adversary(free.flip(1)), -adversary(free), atol=1e-6)


def test_replays_without_events_encode():
    """Streams with no events still produce finite latents."""
    split = _split(n=2, n_events=0)
    module = _module(split).eval()
    with torch.no_grad():
        mu, logvar = module.model.encode(_batch(split, [0, 1]))
    assert torch.isfinite(mu).all() and torch.isfinite(logvar).all()


def _loader(split: EventSplit) -> DataLoader:
    return DataLoader(
        EventSequenceDataset(split, drop_tail_frac=0.0),
        batch_size=4,
        collate_fn=functools.partial(collate_event_sequences, max_events_per_slice=8),
    )


def _trainer(tmp_path, max_epochs: int = 1) -> pl.Trainer:
    return pl.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )


def test_training_updates_all_three_parameter_groups(tmp_path):
    """One epoch changes the encoder, decoder, outcome head and adversary."""
    split = _split()
    module = _module(split, kl_warmup_steps=4)
    before = {k: v.detach().clone() for k, v in module.state_dict().items()}
    trainer = _trainer(tmp_path)
    trainer.fit(module, _loader(split), _loader(split))
    after = module.state_dict()
    for prefix in (
        "model.encoder.",
        "model.decoder.",
        "model.outcome_head.",
        "adversarial_classifier.",
    ):
        changed = [
            k
            for k in before
            if k.startswith(prefix) and not torch.equal(before[k], after[k])
        ]
        assert changed, prefix
    # The fitted input scaling is not trained.
    assert torch.equal(before["model.transform.mean"], after["model.transform.mean"])
    assert int(module.kl_step) == 2  # two training batches
    for name in (
        "val_loss",
        "val_vae_loss",
        "val_cls_loss",
        "val_acc",
        "val_kl",
        "val_forecast_loss",
        "val_acc_final",
        "val_objective",
    ):
        assert name in trainer.callback_metrics, name


def test_checkpoint_round_trip_keeps_vocab_and_scaling(tmp_path):
    """A saved checkpoint restores hyperparameters, scaling and outputs."""
    split = _split()
    module = _module(split, data_config={"slice_ticks": 1})
    trainer = _trainer(tmp_path)
    trainer.fit(module, _loader(split))
    path = tmp_path / "event.ckpt"
    trainer.save_checkpoint(path)

    loaded = LitEventGuidedVAE.load_from_checkpoint(path, map_location="cpu").eval()
    module.eval()
    assert loaded.hparams.unit_vocab == VOCAB
    assert loaded.hparams.data_config == {"slice_ticks": 1}
    assert bool(loaded.model.transform.fitted)
    batch = _batch(split, range(3))
    with torch.no_grad():
        assert torch.allclose(
            loaded.model.encode(batch)[0], module.model.encode(batch)[0]
        )


def test_bf16_autocast_forward_and_loss():
    """The forward pass and the logit losses run under bf16 autocast."""
    split = _split()
    module = _module(split)
    batch = _batch(split, range(4))
    inputs, label = module._unpack(batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        vae_loss, logit, _ = module._vae_forward(inputs)
        loss = vae_loss + module._outcome_loss(logit, label)
    loss.backward()
    assert torch.isfinite(loss)


def test_invalid_dimensions_are_refused():
    """The supervised dims must leave free dims; heads must divide the width."""
    split = _split()
    with pytest.raises(ValueError, match="supervised_dim"):
        _module(split, supervised_dim=8)
    with pytest.raises(ValueError, match="n_heads"):
        _module(split, n_heads=5)
