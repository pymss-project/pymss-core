"""Pooled Mel-Band RoFormer adapted from musetric/lab. See THIRD_PARTY_NOTICES.md."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .common import RotaryEmbedding, axial_pair, mask_to_complex_shape, split_roformer_bands
from .mel_band_roformer import MelBandRoformer
from .transformer import Attention


_LEAD_BACKING_CONFIG_KEYS = frozenset(
    {
        "pool",
        "merged_bands_from",
        "time_window",
        "time_heads",
        "band_map",
        "detail",
        "mask_rank",
        "mask_pool",
        "split_hidden",
    }
)


def is_lead_backing_model_config(model_config) -> bool:
    """Return whether a ``model`` config block uses this pooled architecture."""
    return isinstance(model_config, Mapping) and _LEAD_BACKING_CONFIG_KEYS <= set(model_config)


def _pool_time(x, factor, ops):
    if factor == 1:
        return x
    # Pad the last partial group with its final frame, as in the training model.
    pad = -x.shape[1] % factor
    if pad:
        x = ops.concatenate([x] + [x[:, -1:]] * pad, 1)
    return x.reshape(x.shape[0], -1, factor, *x.shape[2:]).mean(2)


def _repeat(x, factor, axis, ops):
    if factor == 1:
        return x
    shape = list(x.shape)
    shape[axis] *= factor
    return ops.stack([x] * factor, axis + 1).reshape(shape)


def _restore_grid(x, factor, first, frames, ops):
    if first is not None:
        x = ops.concatenate([x[:, :, :first], _repeat(x[:, :, first:], 2, 2, ops)], 2)
    return _repeat(x, factor, 1, ops)[:, :frames]


class _Rotary(RotaryEmbedding):
    """pymss-core compatible rotary embedding with scale/positions from the checkpoint."""

    def __init__(self, dim_head: int, scale: int = 1, positions=None, theta: float = 10000):
        super().__init__(dim_head, theta)
        self.scale = scale
        if positions is None:
            self.register_buffer("positions", None, persistent=False)
        else:
            self.register_buffer("positions", torch.tensor(positions, dtype=torch.float32), persistent=False)

    def get_seq_pos(self, seq_len, device, dtype, offset=0):
        if self.positions is None:
            return (torch.arange(seq_len, device=device, dtype=dtype) + offset) * self.scale
        positions = self.positions.to(device=device, dtype=dtype)
        return positions[-seq_len:]


class _BandMap(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x)


class LeadBackingRoformer(MelBandRoformer):
    """Mel-Band RoFormer variant that returns vocals, backing, lead and instrumental."""

    pymss_output_stems = ("vocals", "backing", "lead", "instrumental")

    def __init__(
        self,
        dim: int,
        *,
        pool,
        merged_bands_from,
        time_window,
        time_heads,
        band_map,
        detail,
        mask_rank: int,
        mask_pool: int,
        ff_mult=None,
        ff_hidden=None,
        mask_hidden: int | None = None,
        split_hidden: int = 0,
        mlp_hidden_layers=None,
        **kwargs,
    ):
        kwargs.pop("mask_estimator_depth", None)
        super().__init__(dim, mask_estimator_depth=1, **kwargs)
        self.zero_dc = False
        self.match_input_audio_length = True
        self.pool = list(pool)
        self.merged_bands_from = list(merged_bands_from)
        self.mask_pool = int(mask_pool)
        self.mask_rank = int(mask_rank)
        self.mask_hidden = int(mask_hidden or dim * 4)
        self.split_hidden = int(split_hidden or 0)
        self.detail_kinds = detail

        heads = int(kwargs.get("heads", 8))
        dim_head = int(kwargs.get("dim_head", 64))
        flash = bool(kwargs.get("flash_attn", True))
        attn_dropout = float(kwargs.get("attn_dropout", 0.0))
        num_bands = int(kwargs.get("num_bands", 60))
        if ff_hidden is None:
            mults = ff_mult or [4] * len(self.layers)
            ff_hidden = [int(dim * mult) for mult in mults]
        ff_hidden = list(ff_hidden)
        time_window = list(time_window)
        time_heads = list(time_heads)
        band_map = list(band_map)

        for i, (time_t, band_t) in enumerate(self.layers):
            window = max(1, int(time_window[i]) // self.pool[i]) if time_window[i] else None
            for sublayer in time_t.layers:
                rotary = _Rotary(dim_head, scale=int(self.pool[i]))
                if time_heads[i] != heads:
                    sublayer[0] = Attention(
                        dim=dim, heads=int(time_heads[i]), dim_head=dim_head,
                        dropout=attn_dropout, flash=flash,
                    )
                    # Narrow time attention uses a biased output projection.
                    sublayer[0].to_out[0] = nn.Linear(int(time_heads[i]) * dim_head, dim)
                sublayer[0].rotary_embed = rotary
                sublayer[0].window = window
                self._narrow_feed_forward(sublayer[1], dim, int(ff_hidden[i]))
            if band_map[i]:
                self.layers[i][1] = _BandMap(dim)
            else:
                positions = self._band_positions(self.merged_bands_from[i], num_bands)
                for sublayer in band_t.layers:
                    sublayer[0].rotary_embed = _Rotary(dim_head, positions=positions)
                    self._narrow_feed_forward(sublayer[1], dim, int(ff_hidden[i]))

        self.detail_paths = nn.ParameterDict()
        for i, kinds in enumerate(self.detail_kinds):
            if kinds:
                self.detail_paths[f"w{i}"] = nn.Parameter(torch.zeros(len(kinds) * dim, dim))
                self.detail_paths[f"b{i}"] = nn.Parameter(torch.zeros(dim))

        self._replace_mask_heads(dim)
        self.split_estimator = nn.ModuleList(
            self._split_band(dim, dim_in) for dim_in in self.mask_estimators[0].dim_inputs
        )

    @staticmethod
    def _narrow_feed_forward(ff, dim, inner):
        if inner != ff.net[1].out_features:
            ff.net[1] = nn.Linear(dim, inner)
            ff.net[4] = nn.Linear(inner, dim)

    @staticmethod
    def _band_positions(first, num_bands):
        if first is None:
            return None
        merged = [first + 2 * j + 0.5 for j in range((num_bands - first) // 2)]
        return list(range(first)) + merged

    def _replace_mask_heads(self, dim):
        for estimator in self.mask_estimators:
            for band, dim_in in zip(estimator.to_freqs, estimator.dim_inputs, strict=True):
                middle = nn.Sequential(
                    nn.Linear(self.mask_hidden, self.mask_rank),
                    nn.Linear(self.mask_rank, self.mask_hidden, bias=False),
                )
                band[0] = nn.Sequential(
                    nn.Linear(dim, self.mask_hidden),
                    nn.Tanh(),
                    middle,
                    nn.Tanh(),
                    nn.Linear(self.mask_hidden, dim_in * 2),
                )

    def _split_band(self, dim, dim_in):
        out = nn.Linear(self.split_hidden or self.mask_hidden, dim_in * 2)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        if not self.split_hidden:
            return out
        return nn.Sequential(nn.Linear(dim, self.split_hidden), nn.Tanh(), out)

    def _pooled_masks(self, x, ops, run, weight):
        """Share grid changes and mask heads across PyTorch and MLX."""
        frames = x.shape[1]
        for i, (time, freq) in enumerate(self.layers):
            factor, first = self.pool[i], self.merged_bands_from[i]
            low = _pool_time(x, factor, ops)
            if first is not None:
                high = low[:, :, first:]
                high = high.reshape(*high.shape[:2], -1, 2, high.shape[-1]).mean(3)
                low = ops.concatenate([low[:, :, :first], high], 2)
            y = axial_pair(low, lambda z: run(time, z), lambda z: run(freq, z))
            if factor != 1 or first is not None:
                y = x + _restore_grid(y - low, factor, first, frames, ops)
            if self.detail_kinds[i]:
                coarse = _restore_grid(low, factor, first, frames, ops)
                parts = {"x": x, "c": coarse, "d": x - coarse}
                features = ops.concatenate([parts[k] for k in self.detail_kinds[i]], -1)
                y = y + (features @ weight(f"w{i}") + weight(f"b{i}"))
            x = y

        bands = _pool_time(x, self.mask_pool, ops)
        vocals, backing = [], []
        for i, (mlp, split) in enumerate(zip(self.mask_estimators[0].to_freqs, self.split_estimator, strict=True)):
            band = bands[:, :, i]
            body, glu = mlp
            hidden = band
            for layer in list(body.children())[:-1]:
                hidden = run(layer, hidden)
            vocals.append(run(glu, run(body[-1], hidden)))
            backing.append(run(glu, run(split, band if self.split_hidden else hidden)))
        masks = ops.stack([ops.concatenate(vocals, -1), ops.concatenate(backing, -1)], 1)
        return mask_to_complex_shape(_repeat(masks, self.mask_pool, 2, ops)[:, :, :frames])

    def _forward_mask_core(self, selected_stft_repr):
        x = split_roformer_bands(self, selected_stft_repr)
        return self._pooled_masks(
            x, torch, lambda layer, z: layer(z), lambda key: self.detail_paths[key].to(x.dtype)
        )

    def _apply_masks(self, mix, masks, ops=torch):
        # The second mask operates on vocals, not directly on the mixture.
        vocals = mix[:, 0] * masks[:, 0]
        return ops.stack([vocals, vocals * masks[:, 1]], 1)

    @staticmethod
    def output_stems(raw_audio, waves, ops):
        vocals, backing = waves[:, 0], waves[:, 1]
        return ops.stack([vocals, backing, vocals - backing, raw_audio - vocals], 1)

    def _forward_torch(self, raw_audio):
        return self.output_stems(raw_audio, super()._forward_torch(raw_audio), torch)

    def separate(self, raw_audio, masks_dtype=None):
        if masks_dtype is None:
            stems = self.forward(raw_audio)
        else:
            with torch.autocast(raw_audio.device.type, dtype=masks_dtype):
                stems = self.forward(raw_audio)
        return {name: stems[:, i] for i, name in enumerate(self.pymss_output_stems)}
