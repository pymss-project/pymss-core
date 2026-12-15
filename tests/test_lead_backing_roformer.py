from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from pymss_core import get_model_from_config


def _config():
    return {
        "audio": {"chunk_size": 128, "sample_rate": 8000, "num_channels": 2},
        "model": {
            "dim": 8,
            "depth": 2,
            "stereo": True,
            "num_stems": 1,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "num_bands": 8,
            "dim_head": 4,
            "heads": 2,
            "attn_dropout": 0.0,
            "ff_dropout": 0.0,
            "flash_attn": True,
            "sample_rate": 8000,
            "stft_n_fft": 16,
            "stft_hop_length": 4,
            "stft_win_length": 16,
            "stft_normalized": False,
            "mask_estimator_depth": 2,
            "pool": [1, 2],
            "merged_bands_from": [None, 4],
            "time_window": [4, None],
            "time_heads": [1, 2],
            "ff_hidden": [16, 32],
            "mask_hidden": 16,
            "band_map": [True, False],
            "detail": [None, ["d"]],
            "mask_rank": 4,
            "mask_pool": 2,
            "split_hidden": 12,
        },
        "training": {
            "instruments": ["vocals", "backing", "other"],
            "target_instrument": "vocals",
            "use_amp": False,
        },
        "inference": {"dim_t": 33},
    }


@pytest.fixture
def lead_backing_files(tmp_path):
    config = _config()
    config_path = tmp_path / "kara2.yaml"
    model_path = tmp_path / "kara2.ckpt"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    model, config = get_model_from_config("auto", config_path)
    assert config.inference.batch_size == 1
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.02, generator=generator)
    torch.save(model.state_dict(), model_path)
    return model_path, config_path


def _stereo_audio(length=640):
    wave = (np.sin(np.linspace(0, 8 * np.pi, length)) * 0.2).astype(np.float32)
    return np.stack([wave, wave * 0.5], axis=0)


def test_pooled_lead_backing_config_builds_checkpoint_layout(lead_backing_files):
    model_path, config_path = lead_backing_files
    model, _ = get_model_from_config("mel_band_roformer", config_path)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    assert type(model).__name__ == "LeadBackingRoformer"
    assert model.pymss_output_stems == ("vocals", "backing", "lead", "instrumental")
    assert model.audio_channels == 2
    assert model.zero_dc is False

    state_dict = model.state_dict()
    assert "split_estimator.0.0.weight" in state_dict
    assert "detail_paths.w1" in state_dict
    assert "layers.0.1.linear.weight" in state_dict
    assert "layers.0.0.layers.0.0.to_out.0.bias" in state_dict
    assert "layers.1.0.layers.0.0.to_out.0.bias" not in state_dict

    audio = torch.from_numpy(_stereo_audio(128))[None]
    with torch.inference_mode():
        stems = model(audio)
    assert stems.shape == (1, 4, 2, 128)
    assert torch.isfinite(stems).all()
    torch.testing.assert_close(stems[:, 0] + stems[:, 3], audio, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stems[:, 2] + stems[:, 1], stems[:, 0], atol=1e-5, rtol=1e-5)


def test_lead_backing_separate_dict_matches_author_api(lead_backing_files):
    model_path, config_path = lead_backing_files
    model, _ = get_model_from_config("mel_band_roformer", config_path)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    audio = torch.from_numpy(_stereo_audio())[None]
    with torch.inference_mode():
        stems = model.separate(audio)
    assert list(stems) == ["vocals", "backing", "lead", "instrumental"]
    for stem in stems.values():
        assert stem.shape == audio.shape
        assert torch.isfinite(stem).all()
    torch.testing.assert_close(stems["vocals"] + stems["instrumental"], audio, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stems["lead"] + stems["backing"], stems["vocals"], atol=1e-5, rtol=1e-5)
