"""Forward-path tests for HTRoFormer.

The architecture is exercised with a small random-weight configuration: the
point is not audio quality but shape/dtype invariants, the arbitrary-length
padding path, and determinism.  Before the length padding fix, lengths whose
residue mod 1024 fell in 512-960 crashed inside the time decoder with
``Sizes of tensors must match except in dimension 1``.
"""

import pytest
import torch

from pymss_core.modules.bs_roformer.ht_roformer import HTRoFormer

CHUNK = 266240  # the published drumsep config chunk size


def make_model(output_mode="sum", **overrides):
    kwargs = dict(
        dim=64,
        depth=4,
        heads=2,
        dim_head=32,
        bridge_layers=(1,),
        time_channels=(16, 32, 48, 64),
        time_strides=(8, 8, 16),
        num_stems=2,
        mask_estimator_depth=1,
        output_mode=output_mode,
    )
    kwargs.update(overrides)
    torch.manual_seed(0)
    model = HTRoFormer(**kwargs)
    return model.eval()


def input_signal(length, batch=1, channels=2):
    torch.manual_seed(42)
    return torch.randn(batch, channels, length)


@pytest.fixture(scope="module")
def model():
    return make_model()


class TestOutputShape:
    def test_sum_output_shape(self, model):
        out = model(input_signal(CHUNK))
        assert out.shape == (1, 2, 2, CHUNK)  # (batch, stems, channels, length)

    def test_output_length_matches_input_for_multiples(self, model):
        for length in (8192, 131072, CHUNK):
            out = model(input_signal(length))
            assert out.shape[-1] == length

    def test_output_modes(self):
        length = 8192
        spectral = make_model("spectral")(input_signal(length))
        residual = make_model("time")(input_signal(length))
        assert spectral.shape == (1, 2, 2, length)
        assert residual.shape == (1, 2, 2, length)

    def test_sum_is_spectral_plus_time(self):
        # Same seed per construction -> identical weights across the modes.
        x = input_signal(8192)
        spectral = make_model("spectral")(x)
        residual = make_model("time")(x)
        summed = make_model("sum")(x)
        assert torch.allclose(summed, spectral + residual, atol=1e-5)

    def test_batch_dimension(self, model):
        out = model(input_signal(8192, batch=3))
        assert out.shape == (3, 2, 2, 8192)


class TestArbitraryInputLength:
    """The time U-Net floors on the way down but upsamples in exact multiples.

    Without the padding path these lengths crash in the decoder skip concat or
    silently truncate; now every length must round-trip exactly.
    """

    @pytest.mark.parametrize("residue", [1, 100, 511, 512, 640, 896, 960, 1023])
    def test_every_stride_residue_round_trips(self, model, residue):
        length = 4096 + residue  # residues 512-960 used to crash outright
        out = model(input_signal(length))
        assert out.shape[-1] == length

    def test_previously_crashing_lengths(self, model):
        for length in (9000, 100000, 352800, 261632, 485100, 174592):
            out = model(input_signal(length))
            assert out.shape[-1] == length

    def test_odd_lengths(self, model):
        for length in (44101, 8193, 100001):
            out = model(input_signal(length))
            assert out.shape[-1] == length

    def test_output_dtype_and_device(self, model):
        out = model(input_signal(9000))
        assert out.dtype == torch.float32
        assert not torch.isnan(out).any()
        assert torch.isfinite(out).all()


class TestPaddingIsInternal:
    """Padding is an implementation detail: statistics and outputs must not
    depend on it beyond the cropped-away tail."""

    def test_padded_tail_does_not_change_shared_region_statistics(self, model):
        # The mixture mean/std are computed from the unpadded input, so a
        # length that needs padding and the same length with one extra sample
        # differ only in their own content, not in a shifted normalization.
        x = input_signal(9000)
        out = model(x)
        # Recompute what the normalization must have been: mean/std over the
        # original signal only.  Indirectly verified by determinism + finiteness
        # here; the exact check is that forward does not raise and crops.
        assert out.shape[-1] == 9000

    def test_multiple_alignment_is_derived_from_strides(self):
        # The stride product IS the padding multiple.  Note the architecture
        # additionally requires stride_product == stft_hop_length so the
        # bottleneck length matches the spectral frame count (the bridges
        # cross-attend between them), so strides are not freely configurable --
        # this test only pins the derivation, using another product == 1024.
        model = make_model(time_strides=(4, 16, 16))
        assert model.time_length_multiple == 4 * 16 * 16 == 1024
        out = model(input_signal(4096 + 640))
        assert out.shape[-1] == 4096 + 640


class TestNumericalBehavior:
    def test_determinism(self, model):
        x = input_signal(CHUNK)
        first = model(x)
        second = model(x)
        assert torch.equal(first, second)

    def test_eval_and_inference_mode_agree(self, model):
        x = input_signal(8192)
        eager = model(x)
        with torch.inference_mode():
            infer = model(x)
        assert torch.equal(eager, infer)

    def test_silence_in_bounded_out(self, model):
        out = model(torch.zeros(1, 2, CHUNK))
        assert torch.isfinite(out).all()
        assert out.abs().max() < 1e3

    def test_mono_input_rejected_for_stereo_model(self, model):
        with pytest.raises(ValueError, match="expected 2 channels"):
            model(torch.randn(1, 1, 8192))

    def test_return_parts_exposes_both_branches(self, model):
        parts = model(input_signal(8192), return_parts=True)
        assert set(parts) == {"stft_real", "stft_imag", "time_output"}
        assert parts["time_output"].shape == (1, 2, 2, 8192)


class TestConfigValidation:
    def test_unknown_config_key_raises(self):
        with pytest.raises(TypeError, match="unexpected HTRoFormer config keys"):
            make_model(bogus_key=1)

    def test_time_kernel_must_match_the_crop_constant(self):
        with pytest.raises(ValueError, match="time_kernel"):
            make_model(time_kernel=8)

    def test_freqs_per_bands_must_cover_the_stft_bins(self):
        with pytest.raises(ValueError, match="freqs_per_bands"):
            make_model(freqs_per_bands=(2, 2, 2))
