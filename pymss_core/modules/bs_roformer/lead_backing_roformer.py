"""Pooled Mel-Band RoFormer with a lead/backing split estimator.

Adapted for pymss-core from musetric/lab at commit 6daf2f3:
  musetric_toolkit/separate_audio/roformer/pooled_mel_band_roformer.py
  musetric_toolkit/separate_audio/roformer/lead_backing_roformer.py

Copyright (c) 2025 Vladlen Popelenkov
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

Based on BS-RoFormer by Phil Wang (lucidrains), MIT License:
Copyright (c) 2023 Phil Wang

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from pymss_core.device import scatter_add_blocked
from .common import (
    RotaryEmbedding,
    istft_roformer,
    stft_roformer,
)
from .mel_band_roformer import MelBandRoformer
from .transformer import Attention
from pymss_core.vendor_shims import scatter_add_equivalent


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


def _down(x: torch.Tensor, p: int, axis: int) -> torch.Tensor:
    if p == 1:
        return x
    n = x.shape[axis]
    pad = (-n) % p
    if pad:
        tail = x.narrow(axis, n - 1, 1)
        x = torch.cat([x] + [tail] * pad, axis)
    shape = list(x.shape)
    shape[axis : axis + 1] = [shape[axis] // p, p]
    return x.reshape(shape).mean(axis + 1)


def _up(y: torch.Tensor, p: int, axis: int, n: int) -> torch.Tensor:
    return y if p == 1 else y.repeat_interleave(p, dim=axis).narrow(axis, 0, n)


def _merge_bands(x: torch.Tensor, first: int) -> torch.Tensor:
    high = x[:, :, first:]
    high = high.reshape(*high.shape[:2], high.shape[2] // 2, 2, high.shape[3]).mean(3)
    return torch.cat([x[:, :, :first], high], 2)


def _unmerge_bands(y: torch.Tensor, first: int) -> torch.Tensor:
    return torch.cat([y[:, :, :first], y[:, :, first:].repeat_interleave(2, dim=2)], 2)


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
        return positions[-seq_len:] if positions.numel() > seq_len else positions


class _LocalWindowAttention(Attention):
    def __init__(self, *args, window: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = max(1, int(window))

    def _use_mlx_attention_layer(self, x):
        return False

    def _use_mlx_sdpa(self, q):
        return False

    def _attention(self, q, k, v):
        positions = torch.arange(q.shape[-2], device=q.device)
        band = (positions[:, None] - positions[None, :]).abs() <= self.window
        return F.scaled_dot_product_attention(q, k, v, attn_mask=band)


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
                if time_heads[i] != heads or window is not None:
                    sublayer[0] = self._make_attention(
                        dim, int(time_heads[i]), dim_head, attn_dropout, flash, rotary, window
                    )
                    if time_heads[i] != heads:
                        # Upstream replaces the projection with a default-bias Linear
                        # when narrowing the attention heads.
                        sublayer[0].to_out[0] = nn.Linear(int(time_heads[i]) * dim_head, dim)
                else:
                    sublayer[0].rotary_embed = rotary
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
    def _make_attention(dim, heads, dim_head, dropout, flash, rotary, window):
        kwargs = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            rotary_embed=rotary,
            flash=flash,
        )
        if window is not None:
            kwargs["window"] = window
            return _LocalWindowAttention(**kwargs)
        return Attention(**kwargs)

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

    def set_mps_model_backend(self, backend=None, compute_dtype=None):
        if backend not in ("torch", "mlx_full"):
            raise ValueError("mps_model_backend must be 'torch' or 'mlx_full'")
        self.mps_model_backend = "torch"

    def mlx_forward_mx(self, raw_audio):
        raise NotImplementedError("LeadBackingRoformer uses the PyTorch backend")

    def _pair(self, i, x):
        time_t, band_t = self.layers[i]
        x = x.permute(0, 2, 1, 3)
        b, f, t, d = x.shape
        x = time_t(x.reshape(b * f, t, d)).reshape(b, f, t, d).permute(0, 2, 1, 3)
        b, t, f, d = x.shape
        x = band_t(x.reshape(b * t, f, d)).reshape(b, t, f, d)
        return x

    def _detail(self, i, x, coarse):
        parts = {"x": x, "c": coarse, "d": None if coarse is None else x - coarse}
        features = torch.cat([parts[kind] for kind in self.detail_kinds[i]], dim=-1)
        w, b = self.detail_paths[f"w{i}"], self.detail_paths[f"b{i}"]
        return features @ w.to(dtype=features.dtype) + b.to(dtype=features.dtype)

    def trunk(self, stft_repr):
        batch = stft_repr.shape[0]
        batch_arange = torch.arange(batch, device=stft_repr.device)[..., None]
        x = stft_repr[batch_arange, self.freq_indices.to(stft_repr.device)]
        x = x.permute(0, 2, 1, 3).reshape(batch, stft_repr.shape[2], -1)
        x = self.band_split(x)

        for i, (k, first) in enumerate(zip(self.pool, self.merged_bands_from, strict=True)):
            with_detail = bool(self.detail_kinds[i])
            if k == 1 and first is None:
                y = self._pair(i, x)
                x = y + self._detail(i, x, None) if with_detail else y
                continue
            frames = x.shape[1]
            lo = _down(x, k, 1)
            if first is not None:
                lo = _merge_bands(lo, first)
            change = self._pair(i, lo) - lo
            coarse = None
            if with_detail:
                coarse = _up(_unmerge_bands(lo, first) if first is not None else lo, k, 1, frames)
            if first is not None:
                change = _unmerge_bands(change, first)
            y = x + _up(change, k, 1, frames)
            x = y + self._detail(i, x, coarse) if with_detail else y
        return x

    def heads(self, x):
        frames = x.shape[1]
        bands = _down(x, self.mask_pool, 1).unbind(dim=-2)
        estimator = self.mask_estimators[0]
        vocals, backing = [], []
        for band, mlp, split in zip(bands, estimator.to_freqs, self.split_estimator, strict=True):
            body, glu = mlp[0], mlp[1]
            hidden = body[:-1](band)
            vocals.append(glu(body[-1](hidden)))
            backing.append(glu(split(band if self.split_hidden else hidden)))
        masks = torch.stack([torch.cat(vocals, dim=-1), torch.cat(backing, dim=-1)], dim=1)
        masks = _up(masks, self.mask_pool, 2, frames)
        return masks.reshape(masks.shape[0], masks.shape[1], masks.shape[2], -1, 2).permute(0, 1, 3, 2, 4)

    def net_forward(self, stft_repr):
        return self.heads(self.trunk(stft_repr))

    def _average_masks(self, masks, mix):
        batch, stems, _, frames, _ = masks.shape
        freq_slots = mix.shape[2]
        if mix.device.type in ("mps", "npu") or scatter_add_blocked(mix.device):
            masks_real = masks.to(dtype=mix.real.dtype).contiguous()
            summed_planes = scatter_add_equivalent(masks_real, self.freq_indices, 2, freq_slots)
            summed = torch.view_as_complex(summed_planes.contiguous())
        else:
            masks_complex = torch.view_as_complex(masks.contiguous()).to(dtype=mix.dtype)
            indices = self.freq_indices[None, None, :, None].expand(batch, stems, -1, frames)
            summed = mix.new_zeros(batch, stems, freq_slots, frames).scatter_add_(2, indices, masks_complex)
        return summed / self.num_bands_per_channel_freq.clamp(min=1e-8)

    def forward(self, raw_audio):
        stft_repr, context = stft_roformer(self, raw_audio)
        masks = self.net_forward(stft_repr)
        mix = torch.view_as_complex(stft_repr.unsqueeze(1).contiguous())
        averaged = self._average_masks(masks, mix)
        vocals = mix * averaged[:, 0:1]
        backing = vocals * averaged[:, 1:2]
        waves = istft_roformer(self, torch.cat([vocals, backing], dim=1), context, context.audio_length)
        vocals_wave, backing_wave = waves[:, 0], waves[:, 1]
        lead_wave = vocals_wave - backing_wave
        instrumental = raw_audio - vocals_wave
        return torch.stack([vocals_wave, backing_wave, lead_wave, instrumental], dim=1)

    def separate(self, raw_audio, masks_dtype=None):
        if masks_dtype is None:
            stems = self.forward(raw_audio)
        else:
            with torch.autocast(raw_audio.device.type, dtype=masks_dtype):
                stems = self.forward(raw_audio)
        return {name: stems[:, i] for i, name in enumerate(self.pymss_output_stems)}
