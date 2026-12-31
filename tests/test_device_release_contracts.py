from types import SimpleNamespace
import sys

import pytest
import torch
import torch.nn.functional as F

from pymss_core import device
from pymss_core import vendor_shims as shims


@pytest.fixture(autouse=True)
def reset_state():
    device.clear_device_cache()
    shims.reset_shims()
    yield
    shims.reset_shims()
    device.clear_device_cache()


def test_musa_aliases_share_a_conservative_profile():
    profile = device.profile_for_alias('musa')
    assert profile is not None
    assert device.profile_for_alias('moore') is profile
    assert (profile.vendor, profile.device_type, profile.plugin) == ('moore', 'musa', 'torch_musa')
    assert device.device_profile('musa:0').vendor == 'moore'
    assert not profile.amp and not profile.multi_device
    assert profile.fft_dtype_shim and not profile.fft_shim
    assert not profile.scatter_add and not profile.rope_shim
    assert profile.rope_kernel_shim


def test_moore_profile_matches_the_measured_stack():
    """Pins the flags measured on MTT S70 + torch_musa 2.7.1 (rationale in device.py).

    Native on that stack: complex STFT/ISTFT, rfft/irfft, complex-by-real
    multiply/divide, complex cat/fill/copy, ``_thnn_fused_gru_cell`` and
    ``_native_multi_head_attention``.  Only the gaps are overridden.
    """
    profile = device.profile_for_alias('musa')
    assert profile.complex_fft and not profile.fft_shim
    assert profile.complex_mul and profile.complex_reshape and not profile.complex_cat
    assert profile.rnn and not profile.rnn_blocked and not profile.sdpa_shim
    # fp16 muFFT is a hardware gate below capability (2, 2); complex
    # scatter_add_/index_add_ are missing in every released torch_musa.
    assert profile.fft_dtype_shim and not profile.scatter_add
    # fp16 autocast aborts in muDNN's fused conv; no MCCL on these desktop cards.
    assert not profile.amp and not profile.multi_device
    # Acceleration only: the reference rotary path is correct without it.
    assert profile.rope_kernel_shim and not profile.rope_shim

def test_prepare_musa_imports_plugin_and_selects_current_device(monkeypatch):
    selected = []
    module = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, set_device=selected.append)
    monkeypatch.setattr(torch, 'musa', module, raising=False)
    monkeypatch.setitem(sys.modules, 'torch_musa', module)
    monkeypatch.delenv('PYMSS_DEVICE_INDEX', raising=False)
    assert device.prepare_device_alias('moore') == 'musa'
    assert selected == [0]
    assert 'fft_dtype' in shims.installed_shims()


def test_device_index_initializes_private_backend_but_leaves_cuda_selection_alone(monkeypatch):
    selected = []
    monkeypatch.delenv("PYMSS_DEVICE_BACKEND", raising=False)
    monkeypatch.setenv("PYMSS_DEVICE_INDEX", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: "Iluvatar MR-V100")
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    assert device.prepare_device_alias("iluvatar") == "cuda"
    assert selected == []

    module = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2, set_device=selected.append)
    monkeypatch.setattr(torch, "musa", module, raising=False)
    monkeypatch.setitem(sys.modules, "torch_musa", module)
    assert device.prepare_device_alias("musa") == "musa"
    assert selected == [1]


def test_unavailable_musa_does_not_install_global_shims(monkeypatch):
    module = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setattr(torch, 'musa', module, raising=False)
    monkeypatch.setitem(sys.modules, 'torch_musa', module)
    assert device.prepare_device_alias('musa') == 'musa'
    assert not shims.installed_shims()


@pytest.mark.parametrize('alias,name,expected', [
    ('iluvatar', 'Iluvatar MR-V100', {'fft_dtype'}),
    ('metax', 'MetaX C500', {'fft_dtype'}),
    ('hygon', 'Hygon DCU Z100L', {'fft_dtype'}),
    ('cuda', 'NVIDIA GeForce RTX 4090', set()),
    ('rocm', 'AMD Instinct MI250', set()),
])
def test_prepare_cuda_alias_preserves_device_and_limits_shims(monkeypatch, alias, name, expected):
    selected = []
    monkeypatch.delenv('PYMSS_DEVICE_BACKEND', raising=False)
    monkeypatch.delenv('PYMSS_DEVICE_INDEX', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda index=0: name)
    monkeypatch.setattr(torch.cuda, 'set_device', selected.append)
    monkeypatch.setattr(torch.version, 'hip', '6.0' if alias in ('rocm', 'hygon') else None, raising=False)

    assert device.prepare_device_alias(alias) == 'cuda'
    assert selected == []
    assert shims.installed_shims() == expected
    if 'fft_dtype' in expected:
        # Simulate the CUDA operand but run the promoted transform on CPU.
        half = torch.ones(4, dtype=torch.float16)
        operand = SimpleNamespace(device=torch.device('cuda:1'), dtype=half.dtype, float=half.float)
        torch.testing.assert_close(torch.fft.rfft(operand), torch.tensor([4 + 0j, 0j, 0j]))


@pytest.mark.parametrize('available', [False, True])
def test_prepare_checks_availability_on_plugin_without_torch_namespace(monkeypatch, available):
    module = SimpleNamespace(is_available=lambda: available)
    monkeypatch.delattr(torch, 'xla', raising=False)
    monkeypatch.setitem(sys.modules, 'torch_gcu', module)
    assert device.prepare_device_alias('enflame') == 'xla'
    assert bool(shims.installed_shims()) is available


def test_unknown_alias_preserves_the_public_extension_contract():
    assert device.prepare_device_alias('custom_backend') == 'custom_backend'


def test_supa_shims_preserve_cpu_keyword_calls():
    shims.install_vendor_shims('supa')
    x = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    assert torch.equal(torch.matmul(input=x, other=x), x @ x)
    assert torch.equal(torch.view_as_complex(input=x), torch.tensor([1j, 2 + 3j]))
    folded = F.fold(input=x.reshape(1, 1, 4), output_size=(2, 2), kernel_size=1)
    assert torch.equal(folded, x[None, None])


@pytest.fixture
def supa_matmul(monkeypatch):
    # Exercise both fallback branches with CPU tensors and a simulated device tag.
    class Device(str):
        type = "supa"

    class Operand(torch.Tensor):
        @property
        def device(self):
            return Device("cpu")

        def cpu(self):
            return self.as_subclass(torch.Tensor)

    native = torch.matmul

    def vendor(a, b, **kwargs):
        if a is left:
            raise RuntimeError("no valid backend: Matmul")
        return native(a, b, **kwargs)

    def operands(dtype):
        nonlocal left
        left = torch.ones(2, 2, dtype=dtype).as_subclass(Operand)
        return left, torch.ones_like(left)

    left = None
    monkeypatch.setattr(torch, "matmul", vendor)
    shims.install_matmul_guard_shim()
    return operands


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_supa_matmul_fallback_writes_supplied_output(supa_matmul, dtype):
    a, b = supa_matmul(dtype)
    expected = torch.full_like(a, 2)
    assert torch.equal(torch.matmul(a, b), expected)
    out = torch.zeros_like(a).T
    assert torch.matmul(input=a, other=b, out=out) is out
    assert torch.equal(out, expected)
    out.zero_()
    assert torch.matmul(a, b, out=out) is out
    assert torch.equal(out, expected)
    empty = a.new_empty(0)
    assert torch.matmul(a, b, out=empty) is empty
    assert torch.equal(empty, expected)


def test_supa_matmul_fallback_rejects_incompatible_output(supa_matmul):
    a, b = supa_matmul(torch.float32)
    for out in (a.new_zeros(2, 1), torch.zeros_like(a, dtype=torch.int32), torch.zeros_like(a, requires_grad=True)):
        with pytest.raises(RuntimeError):
            torch.matmul(a, b, out=out)
        assert torch.count_nonzero(out) == 0
    with pytest.raises(RuntimeError, match="Expected out"):
        torch.matmul(a, b, out=torch.empty(2, 2, device="meta"))


@pytest.mark.parametrize("device_type", ["supa", "xla"])
def test_complex_shims_preserve_cpu_mul_keywords_and_out(device_type):
    import numpy as np

    x = torch.arange(4, dtype=torch.float32)
    expected = x * 2
    out = torch.empty_like(x)
    shims.install_vendor_shims(device_type, complex_mul=False, complex_reshape=False)
    assert torch.equal(torch.mul(input=x, other=2), expected)
    assert torch.mul(x, other=2, out=out) is out
    assert torch.equal(out, expected)
    assert torch.equal(x * np.float32(2), expected)


@pytest.mark.parametrize("device_type", ["supa", "xla"])
def test_complex_shims_preserve_cpu_shape_and_dtype_overloads(device_type):
    x = torch.arange(4, dtype=torch.float32)
    z = torch.complex(x, x)
    expected = z.view(torch.float32)
    shims.install_vendor_shims(device_type, complex_mul=False, complex_reshape=False)
    assert torch.equal(x.reshape(shape=(2, 2)), x.reshape(2, 2))
    assert torch.equal(x.view(size=[2, 2]), x.view(2, 2))
    assert torch.equal(z.view(dtype=torch.float32), expected)
    assert torch.equal(z.view(torch.float32), expected)


def test_complex_device_shape_keywords_and_dtype_views():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.arange(6, dtype=torch.float32, device="cuda")
    z = torch.complex(x, x)
    expected = z.reshape(2, 3)
    planes = z.view(torch.float32)
    mask = torch.tensor([2., 3., 4.], device="cuda")
    product = expected * mask
    shims.install_complex_reshape_shim()
    shims.install_complex_mul_shim()
    assert torch.equal(z.reshape(shape=(2, 3)), expected)
    assert torch.equal(z.reshape([2, 3]), expected)
    assert torch.equal(z.view(size=expected.shape), expected)
    assert torch.equal(z.view(2, 3), expected)
    assert torch.equal(z.view(dtype=torch.float32), planes)
    assert torch.equal(z.view(torch.float32), planes)
    assert torch.equal(torch.mul(input=z, other=2), z + z)
    assert torch.equal(torch.mul(input=expected, other=mask), product)
    assert expected.T.view(size=(3, 2)).data_ptr() == expected.data_ptr()
    with pytest.raises(RuntimeError):
        expected.T.view(size=(-1,))


def test_complex_device_mul_both_orders_and_out(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    z = torch.randn(2, 3, dtype=torch.complex64, device="cuda").conj()
    mask = torch.tensor([2., 3., 4.], device="cuda")
    expected = mask * z
    view = z.view(3, 2)
    calls = []
    product = shims.complex_planes_product

    def record(a, b):
        calls.append(True)
        return product(a, b)

    monkeypatch.setattr(shims, "complex_planes_product", record)
    shims.install_complex_reshape_shim()
    shims.install_complex_mul_shim()
    assert torch.equal(z.view(size=(3, 2)), view)
    assert z.view(3, 2).data_ptr() == view.data_ptr()
    torch.testing.assert_close(mask * z, expected)
    torch.testing.assert_close(z * mask, expected)
    torch.testing.assert_close(torch.mul(input=mask, other=z, out=None), expected)
    out = torch.empty_like(expected)
    assert torch.mul(input=z, other=mask, out=out) is out
    torch.testing.assert_close(out, expected)
    assert len(calls) == 4
    torch.testing.assert_close(z * torch.tensor(0.5), z / 2)
    torch.testing.assert_close(torch.tensor(0.5) * z, z / 2)
    with pytest.raises(RuntimeError):
        torch.mul(z, mask, out=out.real)


def test_complex_scalar_cpu_and_device_promotion():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    z = torch.tensor(1.25 + 2.1j)
    mask = torch.tensor([2., 3.], device="cuda")
    scale = torch.tensor(0.25, dtype=torch.float64)
    pairs = [(z, mask), (mask, z), (z.cuda(), scale), (z, scale.cuda()), (z, mask.half())]
    expected = [a * b for a, b in pairs]
    shims.install_complex_mul_shim()
    for (a, b), result in zip(pairs, expected):
        torch.testing.assert_close(a * b, result)


def test_complex_mul_out_respects_native_storage_overlap_rules(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    z = torch.randn(4, dtype=torch.complex64, device="cuda")
    before = z.clone()
    source = z[:2]
    expected = source * 2
    native = torch.mul

    def real_mul(input, other, **kwargs):
        if input.is_complex():
            pytest.fail("unexpected call to the missing complex kernel")
        return native(input, other, **kwargs)

    monkeypatch.setattr(torch, "mul", real_mul)
    shims.install_complex_mul_shim()
    with pytest.raises(RuntimeError):
        torch.mul(source, 2, out=z[1:3])
    assert torch.equal(z, before)
    torch.mul(source, 2, out=z[2:])
    assert torch.equal(z[2:], expected)
    assert torch.mul(source, 2, out=source) is source
    assert torch.equal(source, expected)
    torch.mul(z[:2], torch.full((2,), 2., device="cuda"), out=z[:2])
    assert torch.equal(source, expected * 2)
    expected_odd = z[::2] * 3
    torch.mul(z[::2], 3, out=z[1::2])
    assert torch.equal(z[1::2], expected_odd)


def test_complex_mul_out_clones_overlapping_real_factor_and_avoids_complex_kernel(monkeypatch):
    class Device(str):
        type = "supa"

    class Operand(torch.Tensor):
        @property
        def device(self):
            return Device("cpu")

    native = torch.mul

    def real_only(input, other, **kwargs):
        if isinstance(input, torch.Tensor) and input.is_complex():
            pytest.fail("unexpected call to the missing complex kernel")
        return native(input, other, **kwargs)

    monkeypatch.setattr(torch, "mul", real_only)
    shims.install_complex_mul_shim()
    z = torch.tensor([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=torch.complex64)
    exp_r = z * z.real
    zs = z.clone().as_subclass(Operand)
    torch.mul(zs, zs.real, out=zs)
    assert torch.equal(zs, exp_r)
    zs2 = z.clone().as_subclass(Operand)
    torch.mul(zs2.real, zs2, out=zs2)
    assert torch.equal(zs2, exp_r)
    a = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64).as_subclass(Operand)
    b = torch.tensor([5 + 6j, 7 + 8j], dtype=torch.complex64).as_subclass(Operand)
    exp_ab = a * b.real
    torch.mul(a, b.real, out=b)
    assert torch.equal(b, exp_ab)
    # Complex factor and conjugated input overlapping out must stay on real planes.
    vc = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
    vs = vc.clone().as_subclass(Operand)
    torch.mul(vs, 1 + 2j, out=vs.view(2))
    assert torch.equal(vs, vc * (1 + 2j))
    vs2 = vc.clone().as_subclass(Operand)
    torch.mul(vs2.conj(), vs2, out=vs2.view(2))
    assert torch.equal(vs2, vc.conj() * vc)
    vs3 = vc.clone().as_subclass(Operand)
    torch.mul(vs3.conj(), torch.tensor([2., 3.]), out=vs3.view(2))
    assert torch.equal(vs3, vc.conj() * torch.tensor([2., 3.]))


def test_complex_mul_out_works_without_torch_overlaps(monkeypatch):
    class Device(str):
        type = "xla"

    class Operand(torch.Tensor):
        @property
        def device(self):
            return Device("cpu")

    monkeypatch.delattr(torch._C, "_overlaps", raising=False)
    shims.install_complex_mul_shim()
    z = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
    expected = z * z.real
    zs = z.clone().as_subclass(Operand)
    assert torch.mul(zs, zs.real, out=zs.view(2)) is not None
    assert torch.equal(zs, expected)


@pytest.mark.parametrize("return_complex", [False, True])
@pytest.mark.parametrize("window_arg", ["float", "half", "bfloat16", "positional"])
def test_fft_dtype_istft_preserves_promoted_result(monkeypatch, return_complex, window_arg):
    # Simulate a vendor operand while running the transform on real CPU tensors.
    window = torch.hann_window(16)
    signal = torch.linspace(-0.8, 0.8, 64)
    options = dict(n_fft=16, hop_length=4, window=window, onesided=False)
    spectrum = torch.stft(signal, **options, return_complex=True)
    planes = torch.view_as_real(spectrum).half()
    if window_arg == "bfloat16":
        window = window.bfloat16()
    elif window_arg != "float":
        window = window.half()
    expected = torch.istft(torch.view_as_complex(planes.float()), 16, 4, window=window.float(),
                           onesided=False, return_complex=return_complex)
    operand = SimpleNamespace(device=torch.device("cuda:1"), dtype=torch.complex32, is_complex=lambda: True)
    operand.resolve_conj = lambda: operand
    view_as_real = torch.view_as_real
    monkeypatch.setattr(torch, "view_as_real", lambda x: planes if x is operand else view_as_real(x))
    shims.install_fft_dtype_shim("cuda")
    if window_arg == "positional":
        actual = torch.istft(operand, 16, 4, None, window, onesided=False, return_complex=return_complex)
    else:
        actual = torch.istft(input=operand, n_fft=16, hop_length=4, window=window,
                             onesided=False, return_complex=return_complex)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fft_dtype_round_trip_promotes_low_precision_window(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    signal = torch.linspace(-0.8, 0.8, 256, device="cuda").to(dtype)
    window = torch.hann_window(32, device="cuda").to(dtype)
    ref = torch.stft(signal.float(), 32, 8, window=window.float(), return_complex=True)
    expected = torch.istft(ref, 32, 8, window=window.float())
    shims.install_fft_dtype_shim("cuda")
    spectrum = torch.stft(signal, 32, 8, None, window, return_complex=True)
    actual = torch.istft(spectrum, 32, 8, window=window)
    torch.testing.assert_close(spectrum, ref)
    torch.testing.assert_close(actual, expected)


def test_fft_dtype_promotes_conjugated_spectrum():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    window = torch.hann_window(16, device="cuda")
    planes = torch.randn(9, 12, 2, device="cuda", dtype=torch.float16)
    spec = torch.view_as_complex(planes).conj()
    expected = torch.istft(torch.view_as_complex(planes.float()).conj(), 16, 4, window=window)
    shims.install_fft_dtype_shim("cuda")
    torch.testing.assert_close(torch.istft(spec, 16, 4, window=window), expected)


def test_scnet_amp_with_fft_dtype_returns_real_waveforms(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from pymss_core.modules.scnet.scnet import SCNet

    monkeypatch.setenv("PYMSS_DEVICE_BACKEND", "iluvatar")
    device.prepare_device_alias("iluvatar")
    model = SCNet(sources=["vocals"], num_dplayer=2).eval().to("cuda")
    audio = torch.randn(1, 2, 16384, device="cuda") * 0.1
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model(audio)
    assert output.shape == (1, 1, 2, 16384)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("op", ["stft", "istft"])
def test_fft_dtype_leaves_unregistered_inputs_untouched(monkeypatch, op):
    operand = torch.ones(4, dtype=torch.float16)
    monkeypatch.setattr(operand, "float", lambda: pytest.fail("unexpected promotion of a CPU tensor"))
    monkeypatch.setattr(torch, op, lambda input: input)
    shims.install_fft_dtype_shim("cuda")
    assert getattr(torch, op)(input=operand) is operand


def test_fft_dtype_shim_only_promotes_registered_backends(monkeypatch):
    calls = []

    class Operand:
        def __init__(self, kind, dtype=torch.float16):
            self.device = SimpleNamespace(type=kind)
            self.dtype = dtype

        def float(self):
            return Operand(self.device.type, torch.float32)

        def is_complex(self):
            return False

        def is_floating_point(self):
            return True

        def to(self, dtype):
            return Operand(self.device.type, dtype)

    def native(operand, *args, **kwargs):
        calls.append((operand.device.type, operand.dtype))
        return operand

    monkeypatch.setattr(torch.fft, 'rfft', native)
    shims.install_fft_dtype_shim('musa')
    wrapper = torch.fft.rfft
    wrapper(Operand('cuda'))
    wrapper(Operand('musa'))
    assert calls == [('cuda', torch.float16), ('musa', torch.float32)]
    shims.install_fft_dtype_shim('cuda')
    assert torch.fft.rfft is wrapper
    wrapper(Operand('cuda'))
    assert calls[-1] == ('cuda', torch.float32)


@pytest.mark.parametrize('installer', [
    shims.install_complex_mul_shim,
    shims.install_window_shim,
    shims.install_glu_shim,
    shims.install_complex_reshape_shim,
    shims.install_group_norm_shim,
    shims.install_interpolate_shim,
    shims.install_conv1d_shim,
    shims.install_complex_cat_shim,
    shims.install_fft_shim,
    shims.install_sdpa_shim,
    shims.install_cpu_shim,
    shims.install_std_shim,
    shims.install_fft_dtype_shim,
    shims.install_embedding_shim,
    shims.install_matmul_guard_shim,
    shims.install_conv_transpose1d_shim,
    shims.install_layernorm_module_shim,
    shims.install_layer_norm_shim,
    shims.install_linear_dtype_shim,
    shims.install_fold_shim,
    shims.install_complex_view_shim,
    lambda: shims.install_as_strided_shim('supa'),
    lambda: shims.install_unfold_shim('supa'),
    shims.install_rope_kernel_shim,
])
def test_reset_restores_all_patched_targets(installer):
    missing = object()
    targets = [(torch.Tensor, n) for n in ('__mul__', '__rmul__', 'reshape', 'view', 'std', 'cpu', 'as_strided', 'unfold')]
    targets += [(torch, n) for n in ('mul', 'hann_window', 'hamming_window', 'blackman_window', 'bartlett_window',
                                   'cat', 'matmul', 'as_strided', 'view_as_complex', 'stft', 'istft', 'scaled_dot_product_attention')]
    targets += [(F, n) for n in ('glu', 'group_norm', 'interpolate', 'conv1d', 'scaled_dot_product_attention',
                                'embedding', 'conv_transpose1d', 'layer_norm', 'linear', 'fold', 'col2im')]
    targets += [(torch.nn.LayerNorm, 'forward')]
    targets += [(torch.fft, n) for n in ('rfft', 'irfft', 'fft', 'ifft', 'hfft', 'ihfft')]
    originals = [getattr(obj, name, missing) for obj, name in targets]
    for _ in range(2):
        installer()
        shims.reset_shims()
        assert not shims.installed_shims()
        for (obj, name), original in zip(targets, originals):
            assert getattr(obj, name, missing) is original, name


def test_reset_preserves_a_replacement_installed_by_another_library(monkeypatch):
    original = F.interpolate
    shims.install_interpolate_shim()

    def foreign(*args, **kwargs):
        return original(*args, **kwargs)

    foreign._pymss_original = original
    monkeypatch.setattr(F, 'interpolate', foreign)
    shims.reset_shims()
    assert F.interpolate is foreign
