#!/usr/bin/env python3

from __future__ import annotations

from functools import reduce
from operator import mul
from typing import NamedTuple

import pytest

from pixutils.formats.pixelformats import PixelColorEncoding, PixelFormat, PixelFormats


class FormatTestData(NamedTuple):
    format: PixelFormat
    width: int
    height: int
    strides: list[int]
    sizes: list[int]


TEST_DATA = [
    FormatTestData(
        format=PixelFormats.XRGB8888,
        width=1920,
        height=1080,
        strides=[1920 * 4],
        sizes=[1920 * 4 * 1080],
    ),
    FormatTestData(
        format=PixelFormats.YUYV,
        width=1920,
        height=1080,
        strides=[1920 * 2],
        sizes=[1920 * 2 * 1080],
    ),
    FormatTestData(
        format=PixelFormats.NV12,
        width=1920,
        height=1080,
        strides=[1920 * 1, 1920 * 2 // 2],
        sizes=[1920 * 1 * 1080, 1920 * 2 // 2 * 1080 // 2],
    ),
    FormatTestData(
        format=PixelFormats.NV16,
        width=1920,
        height=1080,
        strides=[1920 * 1, 1920 * 2 // 2],
        sizes=[1920 * 1 * 1080, 1920 * 2 // 2 * 1080 // 1],
    ),
    FormatTestData(
        format=PixelFormats.P030,
        width=1920,
        height=1080,
        strides=[1920 // 3 * 4, 1920 // 3 * 8 // 2],
        sizes=[1920 // 3 * 4 * 1080, 1920 // 3 * 8 // 2 * 1080 // 2],
    ),
    FormatTestData(
        format=PixelFormats.P230,
        width=1920,
        height=1080,
        strides=[1920 // 3 * 4, 1920 // 3 * 8 // 2],
        sizes=[1920 // 3 * 4 * 1080, 1920 // 3 * 8 // 2 * 1080 // 1],
    ),
    FormatTestData(
        format=PixelFormats.SBGGR8,
        width=1920,
        height=1080,
        strides=[1920 * 1],
        sizes=[1920 * 1 * 1080],
    ),
    FormatTestData(
        format=PixelFormats.SRGGB10,
        width=1920,
        height=1080,
        strides=[1920 * 2],
        sizes=[1920 * 2 * 1080],
    ),
    FormatTestData(
        format=PixelFormats.SRGGB10P,
        width=1920,
        height=1080,
        strides=[1920 * 5 // 4],
        sizes=[1920 * 5 // 4 * 1080],
    ),
    # A row of 2028 pixels takes 254 blocks of 8 bytes, the last one half used.
    FormatTestData(
        format=PixelFormats.PISP_COMP1_RGGB,
        width=2028,
        height=1520,
        strides=[2032],
        sizes=[2032 * 1520],
    ),
    FormatTestData(
        format=PixelFormats.PISP_COMP2_MONO,
        width=1920,
        height=1080,
        strides=[1920 * 1],
        sizes=[1920 * 1 * 1080],
    ),
]


@pytest.mark.parametrize('data', TEST_DATA, ids=lambda d: d.format.name)
def test_plane_strides_and_sizes(data: FormatTestData):
    fmt = data.format
    for idx, _ in enumerate(fmt.planes):
        stride = fmt.stride(data.width, idx)
        size = fmt.planesize(stride, data.height, idx)
        assert stride == data.strides[idx], f'stride failed for {fmt}'
        assert size == data.sizes[idx], f'size failed for {fmt}'

        dumb_size = reduce(mul, fmt.dumb_size(data.width, data.height, idx)) // 8
        assert size == dumb_size, f'dumb size failed for {fmt}'


_MULTIPLANE_FORMATS = [f for f in PixelFormats.get_formats() if len(f.planes) >= 2]


@pytest.mark.parametrize('fmt', _MULTIPLANE_FORMATS)
def test_extrapolate_matches_natural_stride(fmt: PixelFormat):
    # For every planar/semi-planar format, extrapolating from plane-0's
    # natural stride must reproduce the natural stride of every other plane.
    width = 1920
    s0 = fmt.stride(width, 0)
    for i in range(len(fmt.planes)):
        assert fmt.extrapolate_stride(s0, i) == fmt.stride(width, i), (
            f'extrapolation mismatch for {fmt.name} plane {i}'
        )


def test_extrapolate_preserves_padding_ratio():
    # NV12: chroma stride equals luma stride (ratio 1), padding carries over.
    nv12 = PixelFormats.NV12
    assert nv12.extrapolate_stride(1920, 1) == 1920
    assert nv12.extrapolate_stride(2048, 1) == 2048

    # YUV420: chroma stride is half of luma stride; even padding halves.
    yuv420 = PixelFormats.YUV420
    assert yuv420.extrapolate_stride(1920, 1) == 960
    assert yuv420.extrapolate_stride(2048, 1) == 1024
    assert yuv420.extrapolate_stride(2048, 2) == 1024


def test_extrapolate_plane_zero_returns_input():
    assert PixelFormats.NV12.extrapolate_stride(1921, 0) == 1921


def test_extrapolate_raises_on_non_integer_result():
    # YUV420 chroma has hsub=2, so an odd plane-0 stride cannot be halved.
    with pytest.raises(ValueError):
        PixelFormats.YUV420.extrapolate_stride(1921, 1)


def test_extrapolate_raises_on_invalid_plane_index():
    with pytest.raises(RuntimeError):
        PixelFormats.NV12.extrapolate_stride(1920, 2)


@pytest.mark.parametrize('name', ['YUYV', 'Y210', 'Y212', 'Y216'])
def test_packed_422_width_aligns_to_two(name: str):
    # One block holds two pixels that share a chroma sample, so there is no
    # odd width.
    fmt = PixelFormats.find_by_name(name)
    assert fmt.align_pixels(21, 3) == (22, 3)


# A format that stores a row in blocks of 8 pixels, but whose frames only need
# an even width. None of the defined formats is like that.
_BLOCK_FORMAT = PixelFormat(
    'TESTBLOCK', None, None, None, PixelColorEncoding.RAW, False, (2, 2), ((8, 8),)
)


@pytest.mark.parametrize(
    ('width', 'stride'),
    [(2, 8), (8, 8), (10, 16), (2028, 2032), (2032, 2032)],
)
def test_stride_rounds_up_to_whole_blocks(width: int, stride: int):
    assert _BLOCK_FORMAT.stride(width) == stride
    assert _BLOCK_FORMAT.framesize(width, 4) == stride * 4
    assert _BLOCK_FORMAT.dumb_size(width, 4) == (stride // 8, 4, 64)


def test_stride_rounds_up_to_blocks_before_align():
    assert _BLOCK_FORMAT.stride(2028, align=16) == 2032
    assert _BLOCK_FORMAT.stride(2034, align=16) == 2048


def test_stride_still_asserts_on_pixel_align():
    with pytest.raises(AssertionError):
        _BLOCK_FORMAT.stride(2027)
    with pytest.raises(AssertionError):
        PixelFormats.YUYV.stride(21)
    with pytest.raises(AssertionError):
        PixelFormats.SRGGB10P.stride(2030)


PISP_PHASES = ['RGGB', 'GRBG', 'GBRG', 'BGGR']


@pytest.mark.parametrize('comp', [1, 2])
@pytest.mark.parametrize('phase', PISP_PHASES)
def test_pisp_bayer_properties(comp: int, phase: str):
    fmt = PixelFormats.find_by_name(f'PISP_COMP{comp}_{phase}')
    assert fmt.pisp_compressed
    assert fmt.bayer_pattern == phase
    assert fmt.raw_bitspp == 16
    assert not fmt.csi2_packed


@pytest.mark.parametrize('comp', [1, 2])
def test_pisp_mono_properties(comp: int):
    fmt = PixelFormats.find_by_name(f'PISP_COMP{comp}_MONO')
    assert fmt.pisp_compressed
    assert fmt.bayer_pattern is None


def test_pisp_compressed_is_false_for_other_formats():
    others = [f for f in PixelFormats.get_formats() if not f.name.startswith('PISP_')]
    assert others
    assert not any(f.pisp_compressed for f in others)


def test_pisp_width_need_not_fill_a_block():
    # The Bayer formats need whole 2x2 cells and the grey ones nothing, like
    # the uncompressed formats. The block of 8 pixels only shows in the stride.
    assert PixelFormats.PISP_COMP1_RGGB.align_pixels(2027, 1519) == (2028, 1520)
    assert PixelFormats.PISP_COMP1_MONO.align_pixels(2027, 1519) == (2027, 1519)
    assert PixelFormats.PISP_COMP1_RGGB.stride(2028) == 2032
    assert PixelFormats.PISP_COMP1_MONO.stride(2027) == 2032
