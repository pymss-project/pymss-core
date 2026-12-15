import torch
from torch.nn import Module
from .._dsp import mel_filterbank
from ...device import scatter_add_blocked
from ...vendor_shims import scatter_add_equivalent
from .bands import SplitEstimator
from .transformer import pool_time, repeat_axis
from .common import (MaskEstimator, RoformerRuntimeMixin, forward_roformer_mask_core, forward_spectral_roformer, ignore_roformer_training_kwargs, init_conformer_layers, init_grid_layers, init_roformer_band_modules, init_roformer_layers, init_roformer_runtime, init_roformer_stft, roformer_stft_freq_bins, roformer_transformer_kwargs)
class MelBandRoformer(RoformerRuntimeMixin, Module):
    # One class covers mel_band_roformer / mel_band_conformer: conformer=True swaps Transformer->Conformer layers
    # (identical layers.N.{0,1} state_dict layout). Corner-fill differs per variant (edge0 vs 0.25*neighbor).
    def __init__(self, dim, *, depth, stereo=False, num_stems=1, time_transformer_depth=2, freq_transformer_depth=2,
                 num_bands=60, dim_head=64, heads=8, attn_dropout=0.1, ff_dropout=0.1, flash_attn=True, sample_rate=44100,
                 stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048, stft_normalized=False, stft_window_fn=None,
                 zero_dc=True, mask_estimator_depth=1, match_input_audio_length=False, mlp_expansion_factor=4,
                 mlp_hidden_layers=None, skip_connection=False, conformer=False, ff_mult=4, conv_expansion_factor=2,
                 conv_kernel_size=31, norm_output=None, pool=None, merged_bands_from=None,
                 time_window=None, time_heads=None, ff_hidden=None, band_map=None, detail=None,
                 mask_rank=None, mask_hidden=None, mask_pool=1, split_hidden=None, **kwargs):
        super().__init__()
        ignore_roformer_training_kwargs(kwargs)
        init_roformer_runtime(self, stereo, num_stems, skip_connection=skip_connection)
        transformer_kwargs = roformer_transformer_kwargs(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout, ff_dropout=ff_dropout, flash_attn=flash_attn, norm_output=norm_output)
        # Optional per-layer grids and split masks adapted from musetric/lab (THIRD_PARTY_NOTICES.md).
        if ff_hidden is None and isinstance(ff_mult, (list, tuple)) and not conformer:
            ff_hidden = [int(dim * mult) for mult in ff_mult]
        grid = (pool, merged_bands_from, time_window, time_heads, ff_hidden, band_map, detail)
        if any(value is not None for value in grid):
            if conformer:
                raise ValueError("Per-layer grid settings require a RoFormer transformer")
            init_grid_layers(
                self, depth=depth, time_depth=time_transformer_depth, freq_depth=freq_transformer_depth,
                bands=num_bands, kwargs=transformer_kwargs, pool=pool, merged_bands_from=merged_bands_from,
                time_window=time_window, time_heads=time_heads, ff_hidden=ff_hidden, band_map=band_map, detail=detail,
            )
        elif conformer: init_conformer_layers(self, depth=depth, time_conformer_depth=time_transformer_depth, freq_conformer_depth=freq_transformer_depth, dim_head=dim_head, transformer_kwargs=transformer_kwargs, ff_mult=ff_mult, conv_expansion_factor=conv_expansion_factor, conv_kernel_size=conv_kernel_size)
        else: init_roformer_layers(self, depth=depth, time_transformer_depth=time_transformer_depth, freq_transformer_depth=freq_transformer_depth, dim_head=dim_head, transformer_kwargs=transformer_kwargs)
        self.final_norm = torch.nn.Identity()
        init_roformer_stft(self, stft_n_fft, stft_hop_length, stft_win_length, stft_normalized, stft_window_fn)
        freqs = roformer_stft_freq_bins(self, stft_n_fft)
        mel_filter_bank = torch.from_numpy(mel_filterbank(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands))
        if conformer: mel_filter_bank[0, 0], mel_filter_bank[-1, -1] = (mel_filter_bank[0, 1] * 0.25, mel_filter_bank[-1, -2] * 0.25)
        else: mel_filter_bank[0][0], mel_filter_bank[-1, -1] = (1.0, 1.0)
        freqs_per_band = mel_filter_bank > 0
        assert freqs_per_band.any(dim=0).all(), "all frequencies need to be covered by all bands for now"
        freq_indices = torch.arange(freqs).expand(num_bands, -1)[freqs_per_band]
        if stereo: freq_indices = (freq_indices[:, None] * 2 + torch.arange(2)).flatten()
        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("freqs_per_band", freqs_per_band, persistent=False)
        num_freqs_per_band, num_bands_per_freq = freqs_per_band.sum(dim=1), freqs_per_band.sum(dim=0)
        self.register_buffer("num_freqs_per_band", num_freqs_per_band, persistent=False)
        self.register_buffer("num_bands_per_freq", num_bands_per_freq, persistent=False)
        self.register_buffer("num_bands_per_channel_freq", num_bands_per_freq.repeat_interleave(self.audio_channels).view(1, 1, -1, 1), persistent=False)
        if mask_pool < 1 or (mask_rank is not None and mask_rank < 1) or (mask_hidden is not None and mask_hidden < 1):
            raise ValueError("mask_pool, mask_rank and mask_hidden must be positive")
        self.mask_pool = mask_pool
        init_roformer_band_modules(
            self, dim=dim, freqs_per_bands_with_complex=tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist()),
            num_stems=num_stems, mask_estimator_cls=MaskEstimator, mask_estimator_depth=mask_estimator_depth,
            mlp_expansion_factor=mlp_expansion_factor,
            mask_estimator_kwargs={"mlp_hidden_layers": mlp_hidden_layers, "mask_hidden": mask_hidden, "mask_rank": mask_rank},
        )
        self.split_estimator = None
        if split_hidden is not None:
            if num_stems != 1 or split_hidden < 0:
                raise ValueError("A split head requires num_stems=1 and split_hidden >= 0")
            self.split_estimator = SplitEstimator(dim, self.mask_estimators[0], split_hidden)
            self.pymss_output_stems = ("vocals", "backing", "lead", "instrumental")
            zero_dc, match_input_audio_length = False, True
        self.zero_dc, self.match_input_audio_length = zero_dc, match_input_audio_length

    def _band_masks(self, x, estimate, ops, **options):
        frames = x.shape[1]
        bands = pool_time(x, self.mask_pool, ops)
        if self.split_estimator is None:
            masks = estimate(bands)
        else:
            masks = self.split_estimator(bands, self.mask_estimators[0], ops=ops, **options)
        return repeat_axis(masks, self.mask_pool, 2, ops)[:, :, :frames]

    def _estimate_masks(self, x):
        if self.mask_pool == 1 and self.split_estimator is None:
            return super()._estimate_masks(x)
        return self._band_masks(x, super()._estimate_masks, torch)

    def _forward_mask_core(self, selected_stft_repr): return forward_roformer_mask_core(self, selected_stft_repr)
    def _mask_stft_repr(self, stft_repr, context):
        x = stft_repr[:, self.freq_indices]
        self._warm_group_cache(x)
        masks = self._forward_mask_core(x)
        stft_repr = torch.view_as_complex(stft_repr.unsqueeze(1))
        num_stems = masks.shape[1]
        b, s, f, t = context.batch, num_stems, stft_repr.shape[2], stft_repr.shape[-1]
        if stft_repr.device.type in ("mps", "npu") or scatter_add_blocked(stft_repr.device):
            # Complex scatter_add_ is unavailable on these stacks; fold the bands
            # back onto the frequency axis in real space instead.
            masks = masks.contiguous().to(dtype=stft_repr.real.dtype)
            masks_summed = scatter_add_equivalent(masks, self.freq_indices, 2, f)
            masks_summed = torch.view_as_complex(masks_summed.contiguous())
        else:
            masks = torch.view_as_complex(masks).to(dtype=stft_repr.dtype)
            scatter_indices = self.freq_indices[None, None, :, None].expand(b, s, -1, t)
            masks_summed = stft_repr.new_zeros(b, s, f, t)
            masks_summed.scatter_add_(2, scatter_indices, masks)
        averaged = masks_summed / self.num_bands_per_channel_freq.clamp(min=1e-8)
        return self._apply_masks(stft_repr, averaged)

    def _apply_masks(self, mix, masks, ops=torch):
        if self.split_estimator is None:
            return mix * masks
        # The secondary mask acts on the estimated vocals.
        vocals = mix[:, 0] * masks[:, 0]
        return ops.stack([vocals, vocals * masks[:, 1]], 1)

    def output_stems(self, raw_audio, waves, ops):
        if self.split_estimator is None:
            return waves
        vocals, backing = waves[:, 0], waves[:, 1]
        return ops.stack([vocals, backing, vocals - backing, raw_audio - vocals], 1)

    def separate(self, raw_audio, masks_dtype=None):
        """Return named waveforms when a split head provides the stem mapping."""
        if self.split_estimator is None:
            raise ValueError("Named vocal stems require a split head")
        with torch.autocast(raw_audio.device.type, dtype=masks_dtype, enabled=masks_dtype is not None):
            stems = self(raw_audio)
        return {name: stems[:, i] for i, name in enumerate(self.pymss_output_stems)}

    def forward(self, raw_audio):
        if self._use_mlx_full_forward(raw_audio):
            try:
                from .mlx_roformer import mlx_forward_roformer
                return mlx_forward_roformer(self, raw_audio, self.mps_model_compute_dtype)
            except Exception as exc:
                self._pymss_mlx_full_backend_error = repr(exc)
                self.mps_model_backend = "torch"
        waves = forward_spectral_roformer(self, raw_audio, match_input_audio_length=self.match_input_audio_length)
        return self.output_stems(raw_audio, waves, torch)
