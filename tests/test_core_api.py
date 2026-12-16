from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

import pymss_core
from pymss_core import AttrDict, load_config, unwrap_state_dict
from pymss_core.modules._dsp import mel_filterbank
from pymss_core.modules.bs_roformer.common import SpectralContext, forward_roformer_mask_core, istft_roformer
from pymss_core.modules.spectrogram import SubbandSTFT


def small_roformer_config(**overrides):
    config = dict(
        dim=8, depth=2, stereo=True, num_bands=8, heads=2, dim_head=4,
        time_transformer_depth=1, freq_transformer_depth=1, sample_rate=8000,
        stft_n_fft=16, stft_win_length=16, stft_hop_length=4,
    )
    return config | overrides


def split_head_output(head):
    # split_hidden=0 builds a bare Linear; otherwise the MLP is wrapped in a Sequential.
    return head[-1] if isinstance(head, torch.nn.Sequential) else head


def test_public_api_exports_core_functions():
    assert callable(pymss_core.get_model_from_config)
    assert callable(pymss_core.load_checkpoint)
    assert callable(pymss_core.load_model_weights)
    assert not hasattr(pymss_core, "demix")


@pytest.fixture
def lead_backing_model(tmp_path):
    # Two layers exercise local attention, pooled time and merged bands.
    path = tmp_path / "kara2.yaml"
    model = small_roformer_config(
        pool=[1, 2], merged_bands_from=[None, 4], time_window=[4, None],
        time_heads=[1, 2], ff_hidden=[16, 32], band_map=[True, False],
        detail=[None, ["d"]], mask_rank=4, mask_pool=2, mask_hidden=16, split_hidden=12,
    )
    path.write_text(yaml.safe_dump({"model": model, "inference": {"dim_t": 33}}))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net, config = pymss_core.get_model_from_config("auto", path)
        assert config.inference.batch_size == 1
        # A fresh split head is zero-initialized. Exercise nonzero backing masks.
        with torch.no_grad():
            for split in net.split_estimator:
                split_head_output(split).weight.normal_(std=0.1)
            net.detail_paths["w1"].normal_(std=0.1)
        return net.eval(), torch.randn(1, 2, 128), path


def test_lead_backing_factory_and_stems(lead_backing_model):
    model, audio, path = lead_backing_model
    state = model.state_dict()
    assert "layers.0.0.layers.0.0.to_out.0.bias" in state
    assert "layers.1.0.layers.0.0.to_out.0.bias" not in state
    restored, _ = pymss_core.get_model_from_config("mel_band_roformer", path)
    restored.load_state_dict(state, strict=True)
    with torch.inference_mode():
        stems = restored.eval().separate(audio)
    assert list(stems) == ["vocals", "backing", "lead", "instrumental"]
    assert stems["backing"].abs().max() > 0
    torch.testing.assert_close(stems["lead"] + stems["backing"], stems["vocals"])
    torch.testing.assert_close(stems["vocals"] + stems["instrumental"], audio)


def test_lead_backing_mlx_matches_torch(lead_backing_model):
    mx = pytest.importorskip("mlx.core")
    model, audio, _ = lead_backing_model
    with torch.inference_mode():
        expected = model(audio).numpy()
    assert expected.shape == (1, 4, 2, 128)
    for dtype, tol in [("float32", 2e-5), ("float16", 3e-3)]:
        model.set_mps_model_backend("mlx_full", dtype)
        actual = model.mlx_forward_mx(mx.array(audio.numpy()))
        np.testing.assert_allclose(np.asarray(actual), expected, atol=tol, rtol=tol)


SMALL_ROFORMER_CASES = {
    "plain": {},
    "time_pool": {"pool": 2},
    "merge_only": {"merged_bands_from": 4},
    "mask_pool": {"mask_pool": 2},
    "widths": {"time_heads": [1, 2], "ff_hidden": [10, 12]},
    "pool_merged_bands": {"pool": [1, 2], "merged_bands_from": [None, 4]},
    "mask_rank_hidden": {"mask_rank": 4, "mask_hidden": 16},
    "time_window": {"time_window": [4, None]},
    "split_hidden": {"split_hidden": 12},
    "split_hidden_zero": {"split_hidden": 0},
    "pool_mask_rank": {"pool": [1, 2], "mask_rank": 4, "mask_hidden": 16, "mask_pool": 2},
    "band_map": {"band_map": [True, False]},
}


@pytest.mark.parametrize(
    ("case", "overrides"), list(SMALL_ROFORMER_CASES.items()), ids=list(SMALL_ROFORMER_CASES)
)
def test_small_config_forward_and_optional_mlx_parity(tmp_path, case, overrides):
    path = tmp_path / f"{case}.yaml"
    path.write_text(yaml.safe_dump({"model": small_roformer_config(**overrides)}), encoding="utf-8")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model, _ = pymss_core.get_model_from_config("auto", path)
        with torch.no_grad():
            if model.split_estimator is not None:
                for split in model.split_estimator:
                    split_head_output(split).weight.normal_(std=0.1)
        audio = torch.randn(1, 2, 128)
    model.eval()
    with torch.inference_mode():
        output = model(audio)

    stems = getattr(model, "pymss_output_stems", None)
    assert torch.isfinite(output).all()
    if "mask_rank" in overrides:
        assert model.mask_estimators[0].to_freqs[0][0][2][0].out_features == overrides["mask_rank"]
    if "time_window" in overrides:
        assert model.layers[0][0].layers[0][0].window == 4
    if "band_map" in overrides:
        assert "layers.0.1.linear.weight" in model.state_dict()
    if overrides.get("split_hidden") is not None:
        assert output.shape == (1, 4, 2, 128)
        assert output[:, 1].abs().max() > 0
        torch.testing.assert_close(output[:, 1] + output[:, 2], output[:, 0])
        assert tuple(stems) == ("vocals", "backing", "lead", "instrumental")
    else:
        assert output.shape == (1, 2, 128)
        assert stems is None

    try:
        import mlx.core as mx
    except ImportError:
        return
    model.set_mps_model_backend("mlx_full", "float32")
    actual = model.mlx_forward_mx(mx.array(audio.numpy()))
    np.testing.assert_allclose(np.asarray(actual), output.numpy(), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("overrides,field", [
    ({"pool": [2]}, "pool"),
    ({"merged_bands_from": 3}, "merged_bands_from"),
    ({"mask_pool": 0}, "mask_pool"),
    ({"split_hidden": 8, "num_stems": 2}, "num_stems"),
])
def test_invalid_mel_components(overrides, field):
    from pymss_core.modules.bs_roformer import MelBandRoformer

    with pytest.raises(ValueError, match=field):
        MelBandRoformer(**small_roformer_config(**overrides))


def test_load_config_returns_attrdict(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
audio:
  chunk_size: 1024
training:
  instruments:
    - vocals
""".strip(),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert isinstance(config, AttrDict)
    assert config.audio.chunk_size == 1024
    assert config.training.instruments == ["vocals"]


@pytest.mark.parametrize("field", ["type", "model_type", "architecture"])
@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize(("model_type", "kwargs"), [
    ("bs_roformer", {
        "dim": 8, "depth": 1, "heads": 2, "dim_head": 4, "use_pope": True,
        "freqs_per_bands": [4, 5], "stft_n_fft": 16, "stft_hop_length": 4,
        "stft_win_length": 16, "mask_estimator_depth": 1,
    }),
    ("apollo", {"sr": 16000, "win": 20, "feature_dim": 8, "layer": 1}),
])
def test_factory_preserves_architecture_metadata_without_passing_it_to_constructor(tmp_path, field, automatic, model_type, kwargs):
    model_config = {**kwargs, field: model_type}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model": model_config}), encoding="utf-8")
    original = path.read_bytes()

    model, config = pymss_core.get_model_from_config("auto" if automatic else model_type, path)

    assert isinstance(model, torch.nn.Module)
    assert config.model == model_config
    assert path.read_bytes() == original


def test_unwrap_state_dict_common_keys():
    state = {"weight": torch.ones(1)}

    assert unwrap_state_dict(state) is state
    assert unwrap_state_dict({"state": state}) is state
    assert unwrap_state_dict({"state_dict": state}) is state
    assert unwrap_state_dict({"model_state_dict": state}) is state


def test_model_internal_dsp_helpers_do_not_require_librosa():
    filters = mel_filterbank(sr=44100, n_fft=2048, n_mels=60)

    assert filters.shape == (60, 1025)


def test_roformer_istft_zero_dc(monkeypatch):
    class DummyModule:
        stft_kwargs = {}
        zero_dc = True

    captured = {}

    def fake_istft(stft_repr, **kwargs):
        captured["stft_repr"] = stft_repr.detach().clone()
        return torch.zeros(stft_repr.shape[0], kwargs["length"])

    monkeypatch.setattr(torch, "istft", fake_istft)

    context = SpectralContext(
        batch=1,
        channels=1,
        freq_bins=3,
        audio_length=4,
        stft_window=torch.ones(4),
        x_is_mps=False,
    )
    stft_repr = torch.ones(1, 1, 3, 2, dtype=torch.complex64)

    output = istft_roformer(DummyModule(), stft_repr, context, length=4)

    assert output.shape == (1, 1, 4)
    assert torch.equal(captured["stft_repr"][:, 0], torch.zeros_like(captured["stft_repr"][:, 0]))
    assert torch.equal(captured["stft_repr"][:, 1:], torch.ones_like(captured["stft_repr"][:, 1:]))


def test_roformer_mask_core_applies_configured_skip_connection():
    class AddModule(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value
            self.inputs = []

        def forward(self, x):
            self.inputs.append(x.detach().clone())
            return x + self.value

    class DummyModule:
        final_norm = torch.nn.Identity()

        def __init__(self, skip_connection):
            self.skip_connection = skip_connection
            self.band_split = lambda x: x.reshape(1, 1, 1, 1)
            self.time_0 = AddModule(10)
            self.freq_0 = AddModule(100)
            self.time_1 = AddModule(1000)
            self.freq_1 = AddModule(10000)
            self.layers = [(self.time_0, self.freq_0), (self.time_1, self.freq_1)]
            self.final_x = None

        def _estimate_masks(self, x):
            self.final_x = x.detach().clone()
            return torch.ones(1, 1, 1, 2)

    module = DummyModule(skip_connection=True)

    output = forward_roformer_mask_core(module, torch.ones(1, 1, 1, 1))

    assert output.shape == (1, 1, 1, 1, 2)
    assert module.time_1.inputs[0].item() == 222
    assert module.final_x.item() == 11222

    module = DummyModule(skip_connection=False)

    output = forward_roformer_mask_core(module, torch.ones(1, 1, 1, 1))

    assert output.shape == (1, 1, 1, 1, 2)
    assert module.time_1.inputs[0].item() == 111
    assert module.final_x.item() == 11111


def test_mlx_roformer_mask_core_applies_configured_skip_connection(monkeypatch):
    from pymss_core.modules.bs_roformer import mlx_roformer

    class AddModule:
        def __init__(self, value):
            self.value = value
            self.inputs = []

    class DummyModule:
        def __init__(self, skip_connection):
            self.skip_connection = skip_connection
            self.time_0 = AddModule(10)
            self.freq_0 = AddModule(100)
            self.time_1 = AddModule(1000)
            self.freq_1 = AddModule(10000)
            self.layers = [(self.time_0, self.freq_0), (self.time_1, self.freq_1)]
            self.final_x = None

    def fake_transformer(module, x, dtype):
        module.inputs.append(x.copy())
        return x + module.value

    def fake_estimate_masks(module, x, dtype):
        module.final_x = x.copy()
        return np.ones((1, 1, 1, 2), dtype=np.float32)

    monkeypatch.setattr(mlx_roformer, "_band_split", lambda module, x, dtype: x.reshape(1, 1, 1, 1))
    monkeypatch.setattr(mlx_roformer, "_transformer", fake_transformer)
    monkeypatch.setattr(mlx_roformer, "_final_norm", lambda module, x, dtype: x)
    monkeypatch.setattr(mlx_roformer, "_estimate_masks", fake_estimate_masks)

    module = DummyModule(skip_connection=True)

    output = mlx_roformer._forward_mask_core(module, np.ones((1, 1, 1, 1), dtype=np.float32), np.float32)

    assert output.shape == (1, 1, 1, 1, 2)
    assert module.time_1.inputs[0].item() == 222
    assert module.final_x.item() == 11222

    module = DummyModule(skip_connection=False)

    output = mlx_roformer._forward_mask_core(module, np.ones((1, 1, 1, 1), dtype=np.float32), np.float32)

    assert output.shape == (1, 1, 1, 1, 2)
    assert module.time_1.inputs[0].item() == 111
    assert module.final_x.item() == 11111


def test_roformer_constructors_preserve_skip_connection_flag():
    from pymss_core.modules.bs_roformer import BSConformer, BSRoformer, MelBandConformer, MelBandRoformer

    bs_roformer = BSRoformer(
        dim=4,
        depth=1,
        stereo=False,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        freqs_per_bands=(1,) * 9,
        heads=1,
        dim_head=4,
        stft_n_fft=16,
        stft_hop_length=4,
        stft_win_length=16,
        mask_estimator_depth=1,
        skip_connection=True,
    )
    mel_band_roformer = MelBandRoformer(
        dim=4,
        depth=1,
        stereo=False,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        heads=1,
        dim_head=4,
        mask_estimator_depth=1,
        skip_connection=True,
    )
    bs_conformer = BSConformer(
        dim=4,
        depth=1,
        stereo=False,
        num_stems=1,
        time_conformer_depth=1,
        freq_conformer_depth=1,
        freqs_per_bands=(1,) * 9,
        heads=1,
        dim_head=4,
        stft_n_fft=16,
        stft_hop_length=4,
        stft_win_length=16,
        mask_estimator_depth=1,
        conv_kernel_size=7,
        skip_connection=True,
    )
    mel_band_conformer = MelBandConformer(
        dim=4,
        depth=1,
        stereo=False,
        num_stems=1,
        time_conformer_depth=1,
        freq_conformer_depth=1,
        heads=1,
        dim_head=4,
        mask_estimator_depth=1,
        conv_kernel_size=7,
        skip_connection=True,
    )

    assert bs_roformer.skip_connection is True
    assert mel_band_roformer.skip_connection is True
    assert bs_conformer.skip_connection is True
    assert mel_band_conformer.skip_connection is True


def test_mlx_conformer_forward_matches_torch_on_mps():
    pytest = __import__("pytest")
    torch = __import__("torch")

    if not torch.backends.mps.is_available():
        pytest.skip("MPS required for MLX conformer parity check")
    try:
        import mlx.core as mx  # noqa: F401
    except ImportError:
        pytest.skip("mlx not installed")

    from pymss_core.modules.bs_roformer import BSConformer, MelBandConformer
    from pymss_core.modules.bs_roformer.mlx_roformer import mlx_forward_roformer

    bands = (2, 1, 1, 1, 1, 1, 1, 1)
    audio = torch.randn(1, 1, 64, device="mps")
    common = dict(
        dim=8,
        depth=1,
        stereo=False,
        num_stems=1,
        time_conformer_depth=1,
        freq_conformer_depth=1,
        dim_head=4,
        heads=1,
        flash_attn=False,
        stft_n_fft=16,
        stft_hop_length=4,
        stft_win_length=16,
        mask_estimator_depth=1,
        conv_kernel_size=7,
        zero_dc=True,
    )

    cases = [
        ("bs", BSConformer(freqs_per_bands=bands, **common)),
        ("mel", MelBandConformer(num_bands=4, sample_rate=16000, **common)),
    ]
    for name, model in cases:
        model = model.to("mps").eval()
        with torch.no_grad():
            cpu_model = type(model)(
                **(
                    {**common, "freqs_per_bands": bands}
                    if name == "bs"
                    else {**common, "num_bands": 4, "sample_rate": 16000}
                )
            ).eval()
            cpu_model.load_state_dict(model.state_dict())
            ref = cpu_model(audio.cpu()).float()
            out = mlx_forward_roformer(model, audio, torch.float32).float().cpu()
            model.set_mps_model_backend("mlx_full", "float32")
            fwd = model(audio).float().cpu()
            assert model.mps_model_backend == "mlx_full", getattr(model, "_pymss_mlx_full_backend_error", None)
        assert (ref - out).abs().max().item() < 5e-2, name
        assert (ref - fwd).abs().max().item() < 5e-2, name


def test_vr_network_structures_remain_importable():
    from pymss_core.modules.vocal_remover import CascadedASPPNet, CascadedNet, ModelParameters

    assert CascadedASPPNet is not None
    assert CascadedNet is not None
    assert ModelParameters is not None


def test_vr_51_low_band_networks_keep_full_lstm_capacity():
    from pymss_core.modules.vocal_remover import CascadedNet

    model = CascadedNet(n_fft=1344, nn_arch_size=56817, nout=4, nout_lstm=128)
    stage1_low = model.stg1_low_band_net[0].lstm_dec2
    stage1_high = model.stg1_high_band_net.lstm_dec2
    stage2_low = model.stg2_low_band_net[0].lstm_dec2
    stage2_high = model.stg2_high_band_net.lstm_dec2

    for low_band in (stage1_low, stage2_low):
        assert tuple(low_band.lstm.weight_ih_l0.shape) == (256, 168)
        assert tuple(low_band.lstm.weight_hh_l0.shape) == (256, 64)
        assert tuple(low_band.dense[0].weight.shape) == (168, 128)

    for high_band in (stage1_high, stage2_high):
        assert tuple(high_band.lstm.weight_ih_l0.shape) == (128, 168)
        assert tuple(high_band.lstm.weight_hh_l0.shape) == (128, 32)
        assert tuple(high_band.dense[0].weight.shape) == (168, 64)


def test_inverse_keeps_loud_half_precision_spectra_finite():
    stft = SubbandSTFT(AttrDict(n_fft=8192, hop_length=1024, dim_f=4097))
    torch.manual_seed(0)
    audio = (torch.rand(1, 2, 32768) * 2 - 1) * 10

    spectrum = stft(audio).half()
    assert torch.isfinite(spectrum).all()
    restored = stft.inverse(spectrum)

    assert restored.dtype == torch.float32
    torch.testing.assert_close(restored, audio, rtol=0, atol=2e-2)
