"""
Causal guided VAE over per-player event streams (hierarchical transformer).

Each player is encoded on their own (shared weights), so ``z`` describes that
player only; the opponent enters through the race tokens and the outcome
head. Shapes below use ``B`` replays, 2 players, ``S`` slices (ticks), ``K``
events per slice, ``C`` scaled stat channels and ``d`` the model width.

Encoder:

1. Stat token per slice: ``Linear(C -> d)`` of the slice's last stat tick,
   scaled by the model's own :class:`ChannelTransform`.
2. Event tokens: type + unit embedding + the event's offset before the end of
   its slice.
3. Level 1 (within a slice): the stat token attends over the slice's events
   and a learned "no events" token; plus ``log1p(event count)``. A slice's
   events all happen before its end, so nothing from a later tick enters.
4. Level 2 (across slices), **causal**: ``[own race, opponent race,
   slices...]`` through a pre-norm transformer whose mask lets slice ``t``
   attend only to the race tokens and slices ``<= t`` (the upper triangle is
   masked, as in text generation). Slices carry a sinusoidal encoding of
   their real game time. Every slice's output gives that tick's ``mu`` and
   ``logvar``: the state of the game so far, per player.

So one pass gives a latent and a win probability at every tick, and the
output at tick ``t`` never depends on anything after ``t``.

Decoder: ``MLP(z, fourier(t seconds), race)`` -> the ``C`` channels at time
``t``. From the latent of tick ``t`` it reconstructs that tick and earlier
ticks, and forecasts the next tick.

Outcome: an antisymmetric head on both players' supervised dims at the same
tick, ``g(a, b) - g(b, a)``: swapping the players negates the logit exactly,
so the model cannot use the player slot.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from latent_trainer.features.channel_transform import ChannelTransform
from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND

N_PREFIX_TOKENS = 2  # own race, opponent race
N_RECON_PAST = 4  # earlier ticks reconstructed from each tick's latent
# Level-1 designs compared by ablation; "query" is the published model:
LEVEL1_MODES: tuple[str, ...] = (
    "query",
    "stats_only",
    "query_context",
    "seeds",
    "contextual",
)
N_POOL_SEEDS = 4  # learned pooling queries of the "seeds" mode
N_CONTEXT_LAYERS = 1  # within-tick self-attention layers of "contextual"


def sinusoidal_time(
    seconds: torch.Tensor,
    dim: int,
    min_period: float = 7.0,
    max_period: float = 4000.0,
) -> torch.Tensor:
    """
    Encode game times with sines and cosines of geometric periods.

    Parameters
    ----------
    seconds : torch.Tensor
        Game times in seconds, any shape.
    dim : int
        Output width (even).
    min_period : float
        Shortest period in seconds (one PlayerStats tick is 7.14 s), by
        default 7.0.
    max_period : float
        Longest period in seconds, by default 4000.0.

    Returns
    -------
    torch.Tensor
        ``[..., dim]`` encoding.
    """
    half = dim // 2
    exponent = torch.arange(half, device=seconds.device, dtype=torch.float32)
    exponent = exponent / max(half - 1, 1)
    periods = min_period * (max_period / min_period) ** exponent
    angles = 2 * math.pi * seconds.float().unsqueeze(-1) / periods
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class PairHead(nn.Module):
    """
    Antisymmetric pair classifier: ``logit = g(a, b) - g(b, a)``.

    Swapping the two players negates the logit, so
    ``P(player 1 wins | swapped) = 1 - P(player 1 wins)`` exactly.

    Parameters
    ----------
    in_dim : int
        Features per player.
    hidden : int
        Hidden width of ``g``, by default 32.
    """

    def __init__(self, in_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the logit that player 1 wins.

        Parameters
        ----------
        x : torch.Tensor
            Per-player features ``[..., 2, in_dim]``.

        Returns
        -------
        torch.Tensor
            Logits ``[..., 1]``.
        """
        a, b = x[..., 0, :], x[..., 1, :]
        return self.net(torch.cat([a, b], dim=-1)) - self.net(torch.cat([b, a], dim=-1))


def pair_mask(batch: dict) -> torch.Tensor:
    """
    Return the ticks both players have.

    The two players' slices share one tick grid (slice ``t`` of both streams
    covers the same game time), so they are paired by index.

    Parameters
    ----------
    batch : dict
        Output of ``collate_event_sequences``.

    Returns
    -------
    torch.Tensor
        ``[B, S]`` bool.
    """
    mask = batch["slice_mask"]
    return mask[:, 0] & mask[:, 1]


def last_pair_tick(batch: dict) -> torch.Tensor:
    """
    Return each game's last tick that both players have.

    Parameters
    ----------
    batch : dict
        Output of ``collate_event_sequences``.

    Returns
    -------
    torch.Tensor
        ``[B]`` long slice index (0 for a game with no shared tick).
    """
    mask = pair_mask(batch)
    positions = torch.arange(mask.shape[1], device=mask.device)
    return torch.where(mask, positions, -1).amax(dim=1).clamp(min=0)


def at_ticks(x: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """
    Pick one tick per game from a per-tick, per-player tensor.

    Parameters
    ----------
    x : torch.Tensor
        ``[B, 2, S, ...]``.
    ticks : torch.Tensor
        ``[B]`` slice index per game.

    Returns
    -------
    torch.Tensor
        ``[B, 2, ...]``.
    """
    games = torch.arange(x.shape[0], device=x.device)
    return x[games, :, ticks]


def last_ticks(batch: dict) -> torch.Tensor:
    """
    Return each stream's last visible slice.

    Parameters
    ----------
    batch : dict
        Output of ``collate_event_sequences`` (possibly with slices hidden).

    Returns
    -------
    torch.Tensor
        ``[B, 2]`` long slice index (0 for a stream with no visible slice).
    """
    mask = batch["slice_mask"]
    positions = torch.arange(mask.shape[-1], device=mask.device)
    return torch.where(mask, positions, -1).amax(dim=-1).clamp(min=0)


def final_state(x: torch.Tensor, batch: dict) -> torch.Tensor:
    """
    Read a per-tick, per-player tensor at each player's last visible slice.

    This is "the game so far" for each player. For an uncut pair both players
    end at the same tick; when one player's last slices are hidden (minute
    occlusion), each is still read at their own last visible slice, so hiding
    one player's data never moves the other's reading time.

    Parameters
    ----------
    x : torch.Tensor
        ``[B, 2, S, ...]``.
    batch : dict
        The batch ``x`` was computed from.

    Returns
    -------
    torch.Tensor
        ``[B, 2, ...]``.
    """
    last = last_ticks(batch)
    games = torch.arange(x.shape[0], device=x.device).unsqueeze(1)
    players = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    return x[games, players, last]


def causal_mask(n_slices: int, device: torch.device) -> torch.Tensor:
    """
    Return the level-2 attention mask: ``True`` where attention is blocked.

    The race tokens see only each other; slice ``t`` sees the race tokens and
    slices ``0 .. t``.

    Parameters
    ----------
    n_slices : int
        Slices in the batch.
    device : torch.device
        Device of the mask.

    Returns
    -------
    torch.Tensor
        ``[P + S, P + S]`` bool with ``P = N_PREFIX_TOKENS``.
    """
    size = N_PREFIX_TOKENS + n_slices
    blocked = torch.ones(size, size, dtype=torch.bool, device=device).triu(1)
    blocked[:N_PREFIX_TOKENS, N_PREFIX_TOKENS:] = True
    return blocked


class suEventGuidedVAE(nn.Module):
    """
    Causal hierarchical transformer guided VAE over per-player event streams.

    Parameters
    ----------
    channel_names : list[str]
        Raw stat channel names (cache order); scaled by :class:`ChannelTransform`.
    n_units : int
        Unit vocabulary size (id 0 is padding).
    n_event_types : int
        Event type vocabulary size (id 0 is padding).
    n_races : int
        Number of races, by default 3.
    d_model : int
        Model width, by default 128.
    n_heads : int
        Attention heads (must divide ``d_model``), by default 4.
    n_layers : int
        Level-2 transformer layers, by default 4.
    ffn_mult : int
        Feed-forward width as a multiple of ``d_model``, by default 4.
    dropout : float
        Dropout in the attention and feed-forward blocks, by default 0.1.
    latent_dim : int
        Latent size per player, by default 32.
    supervised_dim : int
        Latent dims per player read by the outcome head, by default 8.
    decoder_width : int
        Hidden width of the decoder MLP, by default 256.
    decoder_layers : int
        Hidden layers of the decoder MLP, by default 3.
    n_time_features : int
        Sine/cosine pairs encoding the decoder's query time, by default 16.
    level1_mode : str
        How a tick's events become its token (:data:`LEVEL1_MODES`), by default
        ``"query"``: the tick's stats query its events (the published model).
        ``"stats_only"`` drops events; ``"query_context"`` adds game time and
        the matchup to the query; ``"seeds"`` pools with several learned
        queries; ``"contextual"`` lets the stats and events attend to each
        other within the tick first.
    joint : bool
        Add causal cross-player attention to level 2 (tick ``t`` of a player
        attends to the opponent's ticks ``<= t``), by default False. The
        latent then describes the pair, not the player alone.

    Raises
    ------
    ValueError
        If ``supervised_dim`` is not in ``(0, latent_dim)``, ``n_heads`` does
        not divide ``d_model`` or ``level1_mode`` is unknown.
    """

    def __init__(
        self,
        channel_names: list[str],
        n_units: int,
        n_event_types: int,
        n_races: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        latent_dim: int = 32,
        supervised_dim: int = 8,
        decoder_width: int = 256,
        decoder_layers: int = 3,
        n_time_features: int = 16,
        level1_mode: str = "query",
        joint: bool = False,
    ) -> None:
        super().__init__()
        if not 0 < supervised_dim < latent_dim:
            raise ValueError(
                f"supervised_dim must be in (0, latent_dim), got {supervised_dim} "
                f"and {latent_dim}"
            )
        if d_model % n_heads:
            raise ValueError(f"n_heads={n_heads} must divide d_model={d_model}")
        if level1_mode not in LEVEL1_MODES:
            raise ValueError(f"level1_mode must be one of {LEVEL1_MODES}")

        self.latent_dim = latent_dim
        self.supervised_dim = supervised_dim
        self.d_model = d_model
        self.n_time_features = n_time_features
        self.level1_mode = level1_mode
        self.joint = joint

        self.transform = ChannelTransform(channel_names)
        n_channels = self.transform.n_out

        # Level 1: one token per slice, attending over that slice's events.
        self.stat_proj = nn.Linear(n_channels, d_model)
        self.type_emb = nn.Embedding(n_event_types, d_model, padding_idx=0)
        self.unit_emb = nn.Embedding(n_units, d_model, padding_idx=0)
        self.offset_proj = nn.Linear(1, d_model)
        self.no_event = nn.Parameter(torch.zeros(1, 1, d_model))
        self.slice_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.count_proj = nn.Linear(1, d_model)
        self.slice_norm = nn.LayerNorm(d_model)
        # Variants only (the default creates none, so its checkpoints load):
        if level1_mode == "seeds":
            self.pool_seeds = nn.Parameter(torch.zeros(1, N_POOL_SEEDS, d_model))
            nn.init.normal_(self.pool_seeds, std=0.02)
        if level1_mode == "contextual":
            self.event_context = nn.TransformerEncoder(
                self._layer(d_model, n_heads, ffn_mult, dropout),
                N_CONTEXT_LAYERS,
                enable_nested_tensor=False,
            )

        # Level 2: race tokens, then slices with their game time (causal).
        self.race_emb = nn.Embedding(n_races, d_model)
        self.role_emb = nn.Embedding(2, d_model)  # 0 = own race, 1 = opponent
        self.encoder = nn.TransformerEncoder(
            self._layer(d_model, n_heads, ffn_mult, dropout),
            n_layers,
            enable_nested_tensor=False,
        )
        if joint:
            self.cross_attn = nn.ModuleList(
                nn.MultiheadAttention(
                    d_model, n_heads, dropout=dropout, batch_first=True
                )
                for _ in range(n_layers)
            )
            self.cross_norm = nn.ModuleList(
                nn.LayerNorm(d_model) for _ in range(n_layers)
            )
        self.out_norm = nn.LayerNorm(d_model)
        self.to_latent = nn.Linear(d_model, 2 * latent_dim)

        # Decoder queried by time.
        self.dec_race = nn.Embedding(n_races, 16)
        widths = [latent_dim + 2 * n_time_features + 16] + [
            decoder_width
        ] * decoder_layers
        blocks: list[nn.Module] = []
        for w_in, w_out in zip(widths[:-1], widths[1:], strict=True):
            blocks += [nn.Linear(w_in, w_out), nn.GELU()]
        blocks.append(nn.Linear(widths[-1], n_channels))
        self.decoder = nn.Sequential(*blocks)

        self.outcome_head = PairHead(supervised_dim)

    @staticmethod
    def _layer(
        d_model: int, n_heads: int, ffn_mult: int, dropout: float
    ) -> nn.TransformerEncoderLayer:
        """
        Return one pre-norm GELU transformer layer.

        Parameters
        ----------
        d_model : int
            Model width.
        n_heads : int
            Attention heads.
        ffn_mult : int
            Feed-forward width as a multiple of ``d_model``.
        dropout : float
            Dropout.

        Returns
        -------
        nn.TransformerEncoderLayer
            The layer (batch first).
        """
        return nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=d_model * ffn_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def compile_submodules(self) -> None:
        """
        Compile the heavy submodules in place with ``torch.compile``.

        Covers the per-slice event attention, the slice transformer and the
        decoder, so every entry point (``forward``, ``encode``, ``decode``)
        benefits. In-place compilation keeps parameter names, so checkpoints
        are unchanged. ``dynamic=True`` because batch, slice and event counts
        vary from batch to batch.
        """
        for module in (self.slice_attn, self.encoder, self.decoder):
            module.compile(dynamic=True)

    # Encoder:
    def _slice_tokens(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build one token per slice from its stats and its events.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Slice tokens ``[B, 2, S, d]`` (zeros at padded slices) and the
            scaled stats of each slice ``[B, 2, S, C]``.
        """
        scaled = self.transform(batch["stat_values"])  # [B, 2, Ls, C]
        index = batch["slice_stat_index"]  # [B, 2, S]
        slice_stats = torch.gather(
            scaled, 2, index.unsqueeze(-1).expand(-1, -1, -1, scaled.shape[-1])
        )
        stat_tok = self.stat_proj(slice_stats)  # [B, 2, S, d]
        batch_size, n_players, n_slices, width = stat_tok.shape
        if self.level1_mode == "stats_only":
            tokens = self.slice_norm(stat_tok)
            return tokens * batch["slice_mask"].unsqueeze(-1).to(tokens.dtype), (
                slice_stats
            )
        query_tok = stat_tok
        if self.level1_mode == "query_context":
            # The query also knows when it is and who plays whom:
            seconds = batch["slice_loops"].float() / GAME_LOOPS_PER_SECOND
            matchup = (
                self.race_emb(batch["race"])
                + self.role_emb.weight[0]
                + self.race_emb(batch["race"].flip(1))
                + self.role_emb.weight[1]
            )
            context = sinusoidal_time(seconds, width) + matchup.unsqueeze(2)
            query_tok = stat_tok + context.to(stat_tok.dtype)

        # Event tokens:
        evt_tok = self.type_emb(batch["evt_type"]) + self.unit_emb(batch["evt_unit"])
        end_loop = torch.gather(
            batch["slice_loops"], 2, batch["evt_slice"].clamp(max=max(n_slices - 1, 0))
        )
        ticks_before_end = (end_loop - batch["evt_loops"]).float() / TICK_INTERVAL_LOOPS
        evt_tok = evt_tok + self.offset_proj(
            ticks_before_end.clamp(min=0).unsqueeze(-1)
        )

        # Group by slice: each event is written to its own slot. Reading slots
        # out of events instead (a gather) made every empty slot point at one
        # row, and the backward pass then piled ~95% of all slots' gradients
        # onto that row one atomic add at a time.
        k = batch["evt_group"].shape[-1]
        n_slots = n_slices * k
        slot = self._event_slots(batch, n_slots)  # [B*2, Le], n_slots = spare
        # One buffer for all streams with a single spare row at the end: cutting
        # the spare off then leaves a contiguous view, so the reshapes below do
        # not copy it (a spare row per stream did, doubling peak memory).
        n_streams = batch_size * n_players
        total = n_streams * n_slots
        offset = torch.arange(n_streams, device=slot.device).unsqueeze(1) * n_slots
        target = torch.where(slot < n_slots, slot + offset, total).reshape(-1)
        buffer = evt_tok.new_zeros(total + 1, width)
        buffer.scatter_(
            0, target.unsqueeze(-1).expand(-1, width), evt_tok.reshape(-1, width)
        )
        grouped = buffer[:total]

        # Level 1, on real slices only, selected by index (no GPU sync):
        valid_index = batch.get("slice_valid_index")
        if valid_index is None:
            valid_index = batch["slice_mask"].reshape(-1).nonzero()[:, 0]
        query = query_tok.reshape(-1, width).index_select(0, valid_index).unsqueeze(1)
        keys = grouped.reshape(-1, k, width).index_select(0, valid_index)  # [Nv, K, d]
        n_valid = keys.shape[0]
        keys = torch.cat([self.no_event.expand(n_valid, 1, width), keys], dim=1)
        event_mask = batch["evt_group_mask"].reshape(-1, k).index_select(0, valid_index)
        padding = torch.cat(
            [
                torch.zeros(n_valid, 1, dtype=torch.bool, device=keys.device),
                ~event_mask,
            ],
            dim=1,
        )
        if self.level1_mode == "seeds":
            # Several learned queries (each with the stats), then their mean:
            queries = query + self.pool_seeds.to(query.dtype)
            attended, _ = self.slice_attn(
                queries, keys, keys, key_padding_mask=padding, need_weights=False
            )
            attended = attended.mean(dim=1, keepdim=True)
        elif self.level1_mode == "contextual":
            # Stats and events attend to each other; the stats position is kept:
            sequence = torch.cat([query, keys], dim=1)
            mask = torch.cat([padding[:, :1], padding], dim=1)
            attended = self.event_context(sequence, src_key_padding_mask=mask)[:, :1]
        else:
            attended, _ = self.slice_attn(
                query, keys, keys, key_padding_mask=padding, need_weights=False
            )
        count = batch["evt_count"].reshape(-1).index_select(0, valid_index)
        count = torch.log1p(count.float()).unsqueeze(-1)
        slice_vec = self.slice_norm(
            query.squeeze(1) + attended.squeeze(1) + self.count_proj(count)
        )
        tokens = stat_tok.new_zeros(batch_size * n_players * n_slices, width)
        tokens = tokens.index_copy(0, valid_index, slice_vec.to(tokens.dtype))
        return tokens.reshape(batch_size, n_players, n_slices, width), slice_stats

    @staticmethod
    def _event_slots(batch: dict, n_slots: int) -> torch.Tensor:
        """
        Return each event's flat slot in its stream, ``n_slots`` for none.

        Uses ``evt_slot`` from the collate; batches built without it get the
        same map by inverting ``evt_group`` on the device.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.
        n_slots : int
            ``S * K``; also the index of the spare slot.

        Returns
        -------
        torch.Tensor
            Slots ``[B * 2, Le]``.
        """
        group = batch["evt_group"]
        n_streams = group.shape[0] * group.shape[1]
        n_events = batch["evt_type"].shape[2]
        if "evt_slot" in batch:
            return batch["evt_slot"].reshape(n_streams, n_events)
        positions = torch.where(batch["evt_group_mask"], group, n_events)
        positions = positions.reshape(n_streams, -1)
        slot = torch.full(
            (n_streams, n_events + 1), n_slots, dtype=torch.long, device=group.device
        )
        order = torch.arange(n_slots, device=group.device).expand(n_streams, -1)
        # Masked slots all target the spare column n_events, which is dropped.
        return slot.scatter(1, positions, order)[:, :n_events]

    def _encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode both players at every tick and keep the scaled slice stats.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``mu``, ``logvar`` ``[B, 2, S, latent_dim]`` (tick ``t`` from
            slices ``<= t`` only; meaningless at padded slices) and slice
            stats ``[B, 2, S, C]``.
        """
        tokens, slice_stats = self._slice_tokens(batch)
        batch_size, n_players, n_slices, width = tokens.shape
        seconds = batch["slice_loops"].float() / GAME_LOOPS_PER_SECOND
        tokens = tokens + sinusoidal_time(seconds, width).to(tokens.dtype)

        own = self.race_emb(batch["race"]) + self.role_emb.weight[0]
        opponent = self.race_emb(batch["race"].flip(1)) + self.role_emb.weight[1]
        prefix = torch.stack([own, opponent], dim=2).to(tokens.dtype)  # [B, 2, 2, d]
        sequence = torch.cat([prefix, tokens], dim=2).reshape(
            batch_size * n_players, N_PREFIX_TOKENS + n_slices, width
        )
        padding = torch.cat(
            [
                torch.zeros(
                    batch_size,
                    n_players,
                    N_PREFIX_TOKENS,
                    dtype=torch.bool,
                    device=tokens.device,
                ),
                ~batch["slice_mask"],
            ],
            dim=2,
        ).reshape(batch_size * n_players, N_PREFIX_TOKENS + n_slices)

        mask = causal_mask(n_slices, tokens.device)
        if self.joint:
            hidden = self._joint_layers(sequence, mask, padding, batch_size)
        else:
            hidden = self.encoder(sequence, mask=mask, src_key_padding_mask=padding)
        stats = self.to_latent(self.out_norm(hidden[:, N_PREFIX_TOKENS:]))
        stats = stats.reshape(batch_size, n_players, n_slices, 2 * self.latent_dim)
        mu, logvar = stats.split(self.latent_dim, dim=-1)
        return mu, torch.clamp(logvar, min=-20, max=2), slice_stats

    def _joint_layers(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor,
        padding: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Run level 2 with causal cross-player attention after every layer.

        Each player's position ``i`` attends to the opponent's positions
        ``<= i`` (the same causal mask), so a tick never sees the opponent's
        later ticks. Both players share the weights, so swapping them swaps
        the outputs.

        Parameters
        ----------
        sequence : torch.Tensor
            ``[B * 2, P + S, d]``, players interleaved per game.
        mask : torch.Tensor
            :func:`causal_mask`.
        padding : torch.Tensor
            ``[B * 2, P + S]`` key padding.
        batch_size : int
            Games ``B``.

        Returns
        -------
        torch.Tensor
            ``[B * 2, P + S, d]``.
        """
        hidden = sequence
        length, width = sequence.shape[1], sequence.shape[2]
        other_padding = padding.reshape(batch_size, 2, length).flip(1)
        other_padding = other_padding.reshape(batch_size * 2, length)
        for layer, cross, norm in zip(
            self.encoder.layers, self.cross_attn, self.cross_norm, strict=True
        ):
            hidden = layer(hidden, src_mask=mask, src_key_padding_mask=padding)
            other = hidden.reshape(batch_size, 2, length, width).flip(1)
            other = norm(other.reshape(batch_size * 2, length, width))
            attended, _ = cross(
                norm(hidden),
                other,
                other,
                attn_mask=mask,
                key_padding_mask=other_padding,
                need_weights=False,
            )
            hidden = hidden + attended
        return hidden

    def encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode both players into their latent posteriors at every tick.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``mu`` and ``logvar`` ``[B, 2, S, latent_dim]``; ``logvar``
            clamped to ``[-20, 2]``. Use :func:`at_ticks` with
            :func:`last_pair_tick` for one state per game.
        """
        mu, logvar, _ = self._encode(batch)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Sample ``z = mu + eps * std``.

        Parameters
        ----------
        mu : torch.Tensor
            Posterior mean.
        logvar : torch.Tensor
            Posterior log-variance.

        Returns
        -------
        torch.Tensor
            Sampled latent, same shape as ``mu``.
        """
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    # Decoder and heads:
    def decode(
        self, z: torch.Tensor, seconds: torch.Tensor, race: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict the scaled stat channels at the given game times.

        Parameters
        ----------
        z : torch.Tensor
            Latents ``[N, latent_dim]``.
        seconds : torch.Tensor
            Query times in game seconds ``[N, T]``.
        race : torch.Tensor
            Race id per latent ``[N]``.

        Returns
        -------
        torch.Tensor
            Scaled channels ``[N, T, C]``; ``transform.inverse`` maps them to
            raw units.
        """
        n_times = seconds.shape[1]
        features = torch.cat(
            [
                z.unsqueeze(1).expand(-1, n_times, -1),
                sinusoidal_time(seconds, 2 * self.n_time_features).to(z.dtype),
                self.dec_race(race).unsqueeze(1).expand(-1, n_times, -1).to(z.dtype),
            ],
            dim=-1,
        )
        return self.decoder(features)

    def decode_ticks(
        self, z: torch.Tensor, batch: dict, query: torch.Tensor
    ) -> torch.Tensor:
        """
        Decode each tick's latent at other ticks of the same stream.

        Parameters
        ----------
        z : torch.Tensor
            Latents ``[B, 2, S, latent_dim]``.
        batch : dict
            Output of ``collate_event_sequences``.
        query : torch.Tensor
            ``[B, 2, S, Q]`` slice indices to decode at, per tick.

        Returns
        -------
        torch.Tensor
            Scaled channels ``[B, 2, S, Q, C]``.
        """
        batch_size, n_players, n_slices, latent = z.shape
        n_query = query.shape[-1]
        loops = batch["slice_loops"].unsqueeze(2).expand(-1, -1, n_slices, -1)
        seconds = torch.gather(loops, 3, query).float() / GAME_LOOPS_PER_SECOND
        race = batch["race"].unsqueeze(2).expand(-1, -1, n_slices)
        out = self.decode(
            z.reshape(-1, latent), seconds.reshape(-1, n_query), race.reshape(-1)
        )
        return out.reshape(batch_size, n_players, n_slices, n_query, -1)

    def cls(self, z: torch.Tensor) -> torch.Tensor:
        """
        Return the logit that player 1 wins from both players' supervised dims.

        Parameters
        ----------
        z : torch.Tensor
            Latents ``[..., 2, latent_dim]``, e.g. ``[B, 2, L]`` for one state
            per game; per-tick latents ``[B, 2, S, L]`` go through
            :meth:`tick_logits`.

        Returns
        -------
        torch.Tensor
            Logits ``[..., 1]``.
        """
        return self.outcome_head(z[..., : self.supervised_dim])

    def tick_logits(self, z: torch.Tensor) -> torch.Tensor:
        """
        Return the logit that player 1 wins after every tick.

        Parameters
        ----------
        z : torch.Tensor
            Per-tick latents ``[B, 2, S, latent_dim]``.

        Returns
        -------
        torch.Tensor
            Logits ``[B, S]`` (meaningless where :func:`pair_mask` is False).
        """
        return self.cls(z.transpose(1, 2))[..., 0]

    def recon_queries(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Choose which ticks each tick's latent reconstructs.

        Query 0 is the tick itself, the next :data:`N_RECON_PAST` are earlier
        ticks (random while training, evenly spaced otherwise, so validation
        is deterministic) and the last is the next tick: the forecast, which
        the latent of tick ``t`` has never seen.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Query slice indices ``[B, 2, S, Q]`` and their validity mask
            (earlier ticks need ``t > 0``; the forecast needs a real next
            tick).
        """
        mask = batch["slice_mask"]
        batch_size, n_players, n_slices = mask.shape
        device = mask.device
        ticks = torch.arange(n_slices, device=device).view(1, 1, -1, 1)
        ticks = ticks.expand(batch_size, n_players, -1, 1)
        if self.training:
            fraction = torch.rand(
                batch_size, n_players, n_slices, N_RECON_PAST, device=device
            )
        else:
            fraction = (torch.arange(N_RECON_PAST, device=device) + 0.5) / N_RECON_PAST
            fraction = fraction.expand(batch_size, n_players, n_slices, -1)
        past = (fraction * ticks).long()  # in [0, t) for t > 0
        following = (ticks + 1).clamp(max=n_slices - 1)
        query = torch.cat([ticks, past, following], dim=-1)

        here = mask.unsqueeze(-1)
        past_ok = (here & (ticks > 0)).expand(-1, -1, -1, N_RECON_PAST)
        next_real = torch.cat([mask[..., 1:], torch.zeros_like(mask[..., :1])], dim=-1)
        valid = torch.cat([here, past_ok, here & next_real.unsqueeze(-1)], dim=-1)
        return query, valid

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """
        Encode and sample per tick, reconstruct and forecast, predict the outcome.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        dict[str, torch.Tensor]
            ``mu``, ``logvar``, ``z`` ``[B, 2, S, L]``; ``recon`` and
            ``target`` ``[B, 2, S, Q, C]`` with ``recon_valid``
            ``[B, 2, S, Q]`` (the last query is the next-tick forecast);
            ``slice_mask`` ``[B, 2, S]``; ``pair_mask`` and ``logit``
            ``[B, S]``.
        """
        mu, logvar, slice_stats = self._encode(batch)
        z = self.reparameterize(mu, logvar)
        query, valid = self.recon_queries(batch)
        recon = self.decode_ticks(z, batch, query)
        n_slices, n_channels = slice_stats.shape[2], slice_stats.shape[3]
        stats = slice_stats.unsqueeze(2).expand(-1, -1, n_slices, -1, -1)
        target = torch.gather(
            stats, 3, query.unsqueeze(-1).expand(-1, -1, -1, -1, n_channels)
        )
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "recon": recon,
            "target": target,
            "recon_valid": valid,
            "slice_mask": batch["slice_mask"],
            "pair_mask": pair_mask(batch),
            "logit": self.tick_logits(z),
        }
