"""Numerical and layout regressions for the Hygon small-kernel paths."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon kernels"
)


@pytest.mark.bmm
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize(
    "shape",
    [
        (7, 1, 3, 10),
        (33, 3, 10, 2),
        (129, 1, 16, 48),
        (3, 5, 3, 128),
        (2, 1, 48, 7),
        (4, 8, 128, 1),
        (3, 1, 0, 4),
        (0, 1, 3, 7),
    ],
)
def test_hygon_small_bmm(dtype, shape):
    batch, m, k, n = shape
    torch.manual_seed(2301)
    a = torch.randn(batch, k, m, dtype=dtype).transpose(1, 2)
    b = torch.randn(batch, n, k, dtype=dtype).transpose(1, 2)
    reference = (
        torch.bmm(a.float(), b.float()).to(dtype)
        if dtype in (torch.float16, torch.bfloat16)
        else torch.bmm(a, b)
    )
    result = flag_gems.bmm(a.to(flag_gems.device), b.to(flag_gems.device)).cpu()
    torch.testing.assert_close(result, reference)


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape",
    [
        (3, 33, 16, 41),
        (3, 101, 16, 101),
        (3, 101, 101, 16),
        (2, 65, 3, 67),
        (3, 300, 3, 300),
        (2, 129, 8, 257),
    ],
)
@pytest.mark.parametrize("strided_output", [False, True])
def test_hygon_short_matrix_bmm_out(shape, strided_output):
    batch, m, k, n = shape
    a = torch.randn(batch, k, m).transpose(1, 2)
    b = torch.randn(batch, n, k).transpose(1, 2)
    expected = torch.bmm(a, b)
    if strided_output:
        out = torch.empty(batch, n, m, device=flag_gems.device).transpose(1, 2)
    else:
        out = torch.empty(batch, m, n, device=flag_gems.device)
    result = flag_gems.bmm_out(a.to(flag_gems.device), b.to(flag_gems.device), out)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out.cpu(), expected)


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape", [(7, 32, 32), (115, 48, 48), (17, 63, 57), (3, 64, 64)]
)
@pytest.mark.parametrize("layout", ["plain", "strided_input", "strided_output"])
def test_hygon_single_row_bmm(shape, layout):
    batch, k, n = shape
    generator = torch.Generator().manual_seed(6701)
    a_base = torch.randn(batch, 1, 2 * k + 1, generator=generator) * 0.25
    b_base = torch.randn(batch, k, n + 3, generator=generator) * 0.25
    if layout == "strided_input":
        a, b = a_base[:, :, 1::2], b_base[:, :, 1 : n + 1]
        ag_base, bg_base = a_base.to(flag_gems.device), b_base.to(flag_gems.device)
        ag, bg = ag_base[:, :, 1::2], bg_base[:, :, 1 : n + 1]
    else:
        a, b = a_base[:, :, :k].contiguous(), b_base[:, :, :n].contiguous()
        ag, bg = a.to(flag_gems.device), b.to(flag_gems.device)
    expected = torch.bmm(a, b)
    if layout == "strided_output":
        out = torch.empty(batch, 1, 2 * n, device=flag_gems.device)[:, :, ::2]
        actual = flag_gems.bmm_out(ag, bg, out)
        assert actual.data_ptr() == out.data_ptr()
    else:
        actual = flag_gems.bmm(ag, bg)
    torch.testing.assert_close(actual.cpu(), expected)


"""Regression coverage for expanded Hygon layouts and precise reductions."""


pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon kernels"
)


@pytest.mark.bmm
def test_hygon_bmm_uses_specialized_export():
    from flag_gems.runtime.backend._hygon.ops.bmm_specialized import bmm

    # Vendor registration imports _hygon.ops; a fully qualified import can
    # create a second function object from the same sealed source file.
    actual = getattr(flag_gems, "bmm")
    assert (
        Path(actual.__code__.co_filename).resolve()
        == Path(bmm.__code__.co_filename).resolve()
    )
    assert actual.__code__.co_firstlineno == bmm.__code__.co_firstlineno


@pytest.mark.bmm
def test_hygon_bmm_out_overlap_uses_upstream_copy():
    a = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) / 16
    b = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4) / 16
    expected = torch.bmm(a, b)
    ad, bd = a.to(flag_gems.device), b.to(flag_gems.device)
    result = flag_gems.bmm_out(ad, bd, out=ad)
    assert result is ad
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.bmm
@pytest.mark.parametrize("kind", ["interleaved", "narrow_single_row"])
@pytest.mark.parametrize("out_variant", [False, True])
def test_hygon_bmm_specialized_layouts(monkeypatch, kind, out_variant):
    import importlib

    # Use the module actually registered by the backend, avoiding import aliases.
    provider = importlib.import_module(flag_gems.bmm.__module__)

    launch = Mock(wraps=provider._launch)
    monkeypatch.setattr(provider, "_launch", launch)
    batch, m, k, n = (3, 33, 33, 16) if kind == "interleaved" else (33, 1, 48, 2)
    generator = torch.Generator().manual_seed(6701)
    a = torch.randn(batch, m, k, generator=generator) * 0.25
    backing = torch.randn(k, batch, n, generator=generator) * 0.25
    b = (
        backing.permute(1, 0, 2)
        if kind == "interleaved"
        else backing.permute(1, 0, 2).contiguous()
    )
    expected = torch.bmm(a, b)
    ad = a.to(flag_gems.device)
    bg = backing.to(flag_gems.device)
    bd = (
        bg.permute(1, 0, 2)
        if kind == "interleaved"
        else bg.permute(1, 0, 2).contiguous()
    )
    if out_variant:
        out = torch.empty(batch, m, n, device=flag_gems.device)
        actual = flag_gems.bmm_out(ad, bd, out)
        assert actual is out
    else:
        actual = flag_gems.bmm(ad, bd)
    launch.assert_called_once()
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 2, 7),
        (16, 32, 16, 32),
        (30, 384, 30, 91),
        (60, 384, 60, 181),
        (60, 128, 60, 15),
        (60, 128, 60, 17),
        (60, 128, 60, 24),
        (64, 127, 65, 193),
        (120, 384, 120, 120),
        (120, 384, 361, 120),
        (120, 384, 120, 361),
        (120, 255, 120, 361),
        (2, 384, 240, 721),
    ],
)
def test_hygon_sfno_real_generalized(shape):
    import importlib
    from unittest.mock import patch

    from flag_gems.runtime.backend._hygon.arch import get_hygon_arch

    if get_hygon_arch(torch.device(flag_gems.device)) != "gfx938":
        pytest.skip("Generalized SFNO real BMM requires gfx938")

    batch, m, n, k = shape
    gen = torch.Generator().manual_seed(2026)
    a_phys = torch.randn((m, batch, k), generator=gen, dtype=torch.float32) * 0.1
    b_phys = torch.randn((batch, n, k), generator=gen, dtype=torch.float32) * 0.1
    expected = torch.bmm(a_phys.permute(1, 0, 2), b_phys.permute(0, 2, 1))
    ad = a_phys.to(flag_gems.device).permute(1, 0, 2)
    bd = b_phys.to(flag_gems.device).permute(0, 2, 1)

    bmm_mod = importlib.import_module(flag_gems.bmm.__module__)
    expect_small = bmm_mod.sfno.is_small_real(batch, m, n, k)
    with (
        patch.object(
            bmm_mod.sfno_fp32, "real_bmm", wraps=bmm_mod.sfno_fp32.real_bmm
        ) as real_tiled,
        patch.object(
            bmm_mod.sfno, "_launch_small_bmm", wraps=bmm_mod.sfno._launch_small_bmm
        ) as small,
    ):
        actual = flag_gems.bmm(ad, bd)
    assert real_tiled.call_count == (0 if expect_small else 1)
    assert small.call_count == (1 if expect_small else 0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape",
    [
        (3, 5, 3, 5),
        (16, 32, 16, 32),
        (30, 64, 30, 64),
        (45, 77, 45, 77),
        (60, 128, 60, 128),
        (120, 255, 120, 255),
        (120, 384, 120, 384),
        (1, 384, 120, 384),
    ],
)
def test_hygon_sfno_complex_generalized(shape):
    import importlib
    from unittest.mock import patch

    from flag_gems.runtime.backend._hygon.arch import get_hygon_arch

    if get_hygon_arch(torch.device(flag_gems.device)) != "gfx938":
        pytest.skip("Generalized SFNO complex BMM requires gfx938")

    batch, m, n, k = shape
    gen = torch.Generator().manual_seed(2027)
    a_phys = torch.complex(
        torch.randn((k, m, batch), generator=gen, dtype=torch.float32) * 0.1,
        torch.randn((k, m, batch), generator=gen, dtype=torch.float32) * 0.1,
    )
    b_phys = torch.complex(
        torch.randn((k, batch, n), generator=gen, dtype=torch.float32) * 0.1,
        torch.randn((k, batch, n), generator=gen, dtype=torch.float32) * 0.1,
    )
    expected = torch.bmm(a_phys.permute(2, 1, 0), b_phys.permute(1, 0, 2))
    ad = a_phys.to(flag_gems.device).permute(2, 1, 0)
    bd = b_phys.to(flag_gems.device).permute(1, 0, 2)

    bmm_mod = importlib.import_module(flag_gems.bmm.__module__)
    expect_small = bmm_mod.sfno.is_small_complex(batch, m, n, k)
    with (
        patch.object(
            bmm_mod.sfno_tiled, "complex_bmm", wraps=bmm_mod.sfno_tiled.complex_bmm
        ) as cplx_tiled,
        patch.object(
            bmm_mod.sfno, "_launch_small_bmm", wraps=bmm_mod.sfno._launch_small_bmm
        ) as small,
    ):
        actual = flag_gems.bmm(ad, bd)
    assert cplx_tiled.call_count == (0 if expect_small else 1)
    assert small.call_count == (1 if expect_small else 0)
    torch.testing.assert_close(
        torch.view_as_real(actual.cpu()),
        torch.view_as_real(expected),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape",
    [
        (120, 384, 240, 384),
        (60, 128, 120, 128),
        (45, 77, 90, 77),
    ],
)
def test_hygon_sfno_complex_contiguous_rhs(shape):
    """Multi-batch (B>=2) SFNO SpectralConv emits contiguous RHS b.stride==(K*N, N, 1)."""
    import importlib
    from unittest.mock import patch

    from flag_gems.runtime.backend._hygon.arch import get_hygon_arch

    if get_hygon_arch(torch.device(flag_gems.device)) != "gfx938":
        pytest.skip("Generalized SFNO complex BMM requires gfx938")

    batch, m, n, k = shape
    gen = torch.Generator().manual_seed(2029)
    a_phys = torch.complex(
        torch.randn((k, m, batch), generator=gen, dtype=torch.float32) * 0.1,
        torch.randn((k, m, batch), generator=gen, dtype=torch.float32) * 0.1,
    )
    b_cpu = torch.complex(
        torch.randn((batch, k, n), generator=gen, dtype=torch.float32) * 0.1,
        torch.randn((batch, k, n), generator=gen, dtype=torch.float32) * 0.1,
    )
    expected = torch.bmm(a_phys.permute(2, 1, 0), b_cpu)
    ad = a_phys.to(flag_gems.device).permute(2, 1, 0)
    bd = b_cpu.to(flag_gems.device)

    bmm_mod = importlib.import_module(flag_gems.bmm.__module__)
    with patch.object(
        bmm_mod.sfno_tiled, "complex_bmm", wraps=bmm_mod.sfno_tiled.complex_bmm
    ) as cplx_tiled:
        actual = flag_gems.bmm(ad, bd)
    cplx_tiled.assert_called_once()
    torch.testing.assert_close(
        torch.view_as_real(actual.cpu()),
        torch.view_as_real(expected),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape",
    [
        (120, 240, 384, 384),
        (60, 120, 256, 256),
        (45, 77, 93, 77),
    ],
)
def test_hygon_sfno_complex_pack_b(shape):
    """Multi-batch (B>=2) SFNO SpectralConv swapped layout: A contig, B=(1, N*X, X)."""
    import importlib
    from unittest.mock import patch

    from flag_gems.runtime.backend._hygon.arch import get_hygon_arch

    if get_hygon_arch(torch.device(flag_gems.device)) != "gfx938":
        pytest.skip("Generalized SFNO complex BMM requires gfx938")

    batch, m, n, k = shape
    gen = torch.Generator().manual_seed(2030)
    a_cpu = torch.complex(
        torch.randn((batch, m, k), generator=gen, dtype=torch.float32) * 0.1,
        torch.randn((batch, m, k), generator=gen, dtype=torch.float32) * 0.1,
    )
    b_phys = torch.complex(
        torch.randn((k, n, batch), generator=gen, dtype=torch.float32) * 0.1,
        torch.randn((k, n, batch), generator=gen, dtype=torch.float32) * 0.1,
    )
    expected = torch.bmm(a_cpu, b_phys.permute(2, 0, 1))
    ad = a_cpu.to(flag_gems.device)
    bd = b_phys.to(flag_gems.device).permute(2, 0, 1)

    bmm_mod = importlib.import_module(flag_gems.bmm.__module__)
    with patch.object(
        bmm_mod.sfno_tiled,
        "complex_bmm_pack_b",
        wraps=bmm_mod.sfno_tiled.complex_bmm_pack_b,
    ) as cplx_pack_b:
        actual = flag_gems.bmm(ad, bd)
    cplx_pack_b.assert_called_once()
    torch.testing.assert_close(
        torch.view_as_real(actual.cpu()),
        torch.view_as_real(expected),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.bmm
@pytest.mark.parametrize(
    "shape,layout",
    [
        ((12, 256, 256, 64), "contig_nt"),
        ((12, 256, 64, 256), "contig_nn"),
        ((16, 127, 131, 65), "contig_nt"),
        ((16, 127, 131, 65), "contig_tn"),
        ((16, 127, 131, 65), "contig_tt"),
        ((64, 128, 128, 128), "batch_inner_out"),
        ((196, 128, 128, 128), "batch_inner_in"),
        ((64, 193, 193, 193), "batch_inner_out"),
    ],
)
def test_hygon_strided_fp32_generalized(shape, layout):
    import importlib
    from unittest.mock import patch

    from flag_gems.runtime.backend._hygon.arch import get_hygon_arch

    if get_hygon_arch(torch.device(flag_gems.device)) != "gfx938":
        pytest.skip("Generalized strided FP32 BMM requires gfx938")

    batch, m, n, k = shape
    gen = torch.Generator().manual_seed(2028)
    if layout == "contig_nn":
        ap = torch.randn((batch, m, k), generator=gen) * 0.1
        bp = torch.randn((batch, k, n), generator=gen) * 0.1
        a, b = ap, bp
        ad, bd = ap.to(flag_gems.device), bp.to(flag_gems.device)
    elif layout == "contig_nt":
        ap = torch.randn((batch, m, k), generator=gen) * 0.1
        bp = torch.randn((batch, n, k), generator=gen) * 0.1
        a, b = ap, bp.transpose(1, 2)
        ad, bd = ap.to(flag_gems.device), bp.to(flag_gems.device).transpose(1, 2)
    elif layout == "contig_tn":
        ap = torch.randn((batch, k, m), generator=gen) * 0.1
        bp = torch.randn((batch, k, n), generator=gen) * 0.1
        a, b = ap.transpose(1, 2), bp
        ad, bd = ap.to(flag_gems.device).transpose(1, 2), bp.to(flag_gems.device)
    elif layout == "contig_tt":
        ap = torch.randn((batch, k, m), generator=gen) * 0.1
        bp = torch.randn((batch, n, k), generator=gen) * 0.1
        a, b = ap.transpose(1, 2), bp.transpose(1, 2)
        ad, bd = (
            ap.to(flag_gems.device).transpose(1, 2),
            bp.to(flag_gems.device).transpose(1, 2),
        )
    elif layout == "batch_inner_out":
        ap = torch.randn((m, k, batch), generator=gen) * 0.1
        bp = torch.randn((n, k, batch), generator=gen) * 0.1
        a, b = ap.permute(2, 0, 1), bp.permute(2, 1, 0)
        ad, bd = (
            ap.to(flag_gems.device).permute(2, 0, 1),
            bp.to(flag_gems.device).permute(2, 1, 0),
        )
    elif layout == "batch_inner_in":
        ap = torch.randn((k, m, batch), generator=gen) * 0.1
        bp = torch.randn((k, n, batch), generator=gen) * 0.1
        a, b = ap.permute(2, 1, 0), bp.permute(2, 0, 1)
        ad, bd = (
            ap.to(flag_gems.device).permute(2, 1, 0),
            bp.to(flag_gems.device).permute(2, 0, 1),
        )
    else:
        raise ValueError(layout)

    expected = torch.bmm(a, b)
    bmm_mod = importlib.import_module(flag_gems.bmm.__module__)
    strided_mod = importlib.import_module(bmm_mod.try_strided_fp32_bmm.__module__)
    with patch.object(
        strided_mod, "_launch_strided_fp32", wraps=strided_mod._launch_strided_fp32
    ) as launch:
        actual = flag_gems.bmm(ad, bd)
    launch.assert_called_once()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)
