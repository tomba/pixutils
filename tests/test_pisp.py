# SPDX-License-Identifier: LGPL-3.0-only

"""Conversion of the Raspberry Pi PiSP compressed raw formats.

Only the pixpat backend decodes them. pixpat's own tests cover the
bitstream; these check that pixutils hands the right format to it.
"""

import numpy as np
import pytest

from pixutils.conv import to_bgr888
from pixutils.formats import PixelFormats

WIDTH = 64
HEIGHT = 32

# A width that ends inside the last block of a row. The row still takes
# WIDTH bytes.
PART_WIDTH = 60

PHASES = ['RGGB', 'GRBG', 'GBRG', 'BGGR']


def _pixpat():
    """pixpat, when it is installed and knows the PiSP formats."""
    pixpat = pytest.importorskip('pixpat')
    if not pixpat.is_supported('PISP_COMP1_RGGB'):
        pytest.skip('pixpat has no PiSP compressed formats')
    return pixpat


def _draw(pixpat, name: str, bytes_per_pixel: int) -> np.ndarray:
    buf = np.zeros(WIDTH * bytes_per_pixel * HEIGHT, dtype=np.uint8)
    stride = WIDTH * bytes_per_pixel
    pixpat.draw_pattern(pixpat.Buffer([buf], name, WIDTH, HEIGHT, [stride]), 'smpte')
    return buf


@pytest.mark.parametrize('comp', [1, 2])
@pytest.mark.parametrize('phase', PHASES)
def test_bayer_matches_unpacked(comp, phase):
    """A compressed frame must convert like the same samples unpacked to the
    16-bit format of the same Bayer phase."""
    pixpat = _pixpat()
    packed = PixelFormats.find_by_name(f'PISP_COMP{comp}_{phase}')
    unpacked = PixelFormats.find_by_name(f'S{phase}16')

    src = _draw(pixpat, packed.name, 1)
    samples = np.zeros(WIDTH * 2 * HEIGHT, dtype=np.uint8)
    pixpat.convert(
        pixpat.Buffer([samples], unpacked.name, WIDTH, HEIGHT, [WIDTH * 2]),
        pixpat.Buffer([src], packed.name, WIDTH, HEIGHT, [WIDTH]),
    )

    opts = {'backends': ['pixpat']}
    out = to_bgr888(packed, WIDTH, HEIGHT, 0, src, opts)
    assert out.shape == (HEIGHT, WIDTH, 3)
    # The colour bars: not a grey image, which a wrong phase would not show
    # by itself, but which rules out a decode that lost the colour.
    assert not np.array_equal(out[..., 0], out[..., 2])
    assert np.array_equal(out, to_bgr888(unpacked, WIDTH, HEIGHT, 0, samples, opts))


@pytest.mark.parametrize('comp', [1, 2])
def test_mono_matches_unpacked(comp):
    pixpat = _pixpat()
    packed = PixelFormats.find_by_name(f'PISP_COMP{comp}_MONO')

    src = _draw(pixpat, packed.name, 1)
    samples = np.zeros(WIDTH * 2 * HEIGHT, dtype=np.uint8)
    pixpat.convert(
        pixpat.Buffer([samples], 'Y16', WIDTH, HEIGHT, [WIDTH * 2]),
        pixpat.Buffer([src], packed.name, WIDTH, HEIGHT, [WIDTH]),
    )
    grey = np.zeros(WIDTH * 3 * HEIGHT, dtype=np.uint8)
    y16 = pixpat.Buffer([samples], 'Y16', WIDTH, HEIGHT, [WIDTH * 2])
    y16.rec = pixpat.Rec.BT709
    y16.color_range = pixpat.Range.FULL
    pixpat.convert(pixpat.Buffer([grey], 'BGR888', WIDTH, HEIGHT, [WIDTH * 3]), y16)

    opts = {'backends': ['pixpat'], 'range': 'full', 'encoding': 'bt709'}
    out = to_bgr888(packed, WIDTH, HEIGHT, 0, src, opts)
    assert out.any()
    assert np.array_equal(out, grey.reshape(HEIGHT, WIDTH, 3))


@pytest.mark.parametrize('comp', [1, 2])
@pytest.mark.parametrize('phase', PHASES)
def test_bayer_width_inside_a_block(comp, phase):
    """A frame may end inside the last block of a row. It must convert like
    the unpacked samples of a frame of the same width."""
    pixpat = _pixpat()
    packed = PixelFormats.find_by_name(f'PISP_COMP{comp}_{phase}')
    unpacked = PixelFormats.find_by_name(f'S{phase}16')

    # pixpat only writes whole blocks, so draw and unpack the whole rows.
    src = _draw(pixpat, packed.name, 1)
    samples = np.zeros(WIDTH * 2 * HEIGHT, dtype=np.uint8)
    pixpat.convert(
        pixpat.Buffer([samples], unpacked.name, WIDTH, HEIGHT, [WIDTH * 2]),
        pixpat.Buffer([src], packed.name, WIDTH, HEIGHT, [WIDTH]),
    )

    opts = {'backends': ['pixpat']}
    # No stride given: the natural one covers the whole last block.
    out = to_bgr888(packed, PART_WIDTH, HEIGHT, 0, src, opts)
    assert out.shape == (HEIGHT, PART_WIDTH, 3)
    assert not np.array_equal(out[..., 0], out[..., 2])
    assert np.array_equal(out, to_bgr888(unpacked, PART_WIDTH, HEIGHT, WIDTH * 2, samples, opts))


@pytest.mark.parametrize('comp', [1, 2])
def test_mono_width_inside_a_block(comp):
    pixpat = _pixpat()
    packed = PixelFormats.find_by_name(f'PISP_COMP{comp}_MONO')
    # The grey formats take an odd width, too.
    width = PART_WIDTH - 1

    src = _draw(pixpat, packed.name, 1)
    opts = {'backends': ['pixpat'], 'range': 'full', 'encoding': 'bt709'}
    out = to_bgr888(packed, width, HEIGHT, 0, src, opts)
    assert out.shape == (HEIGHT, width, 3)
    assert out.any()
    # There is no neighbour to interpolate from, so the frame is the left
    # part of the frame of whole blocks.
    assert np.array_equal(out, to_bgr888(packed, WIDTH, HEIGHT, 0, src, opts)[:, :width])


@pytest.mark.parametrize('backend', ['opencv', 'numpy'])
@pytest.mark.parametrize('name', ['PISP_COMP1_RGGB', 'PISP_COMP2_BGGR', 'PISP_COMP1_MONO'])
def test_other_backends_decline(backend, name):
    fmt = PixelFormats.find_by_name(name)
    buf = np.zeros(fmt.framesize(WIDTH, HEIGHT), dtype=np.uint8)
    with pytest.raises(NotImplementedError):
        to_bgr888(fmt, WIDTH, HEIGHT, 0, buf, {'backends': [backend]})


@pytest.mark.parametrize('method', ['3x3', 'mosaic', 'opencv'])
def test_no_other_demosaic(method):
    """The demosaic methods of the other backends cannot be had, as those
    backends cannot decode the format."""
    fmt = PixelFormats.PISP_COMP1_RGGB
    buf = np.zeros(fmt.framesize(WIDTH, HEIGHT), dtype=np.uint8)
    with pytest.raises(NotImplementedError):
        to_bgr888(fmt, WIDTH, HEIGHT, 0, buf, {'demosaic_method': method})
