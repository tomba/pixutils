# SPDX-License-Identifier: LGPL-3.0-only

"""The file name parsing of the tools."""

import pytest

from pixutils.tools.filename import parse_filename_heuristics


@pytest.mark.parametrize(
    'name, expected',
    [
        ('frame-640x480-NV12.raw', (640, 480, 'NV12', None, None)),
        ('frame_640x480_NV12.raw', (640, 480, 'NV12', None, None)),
        ('/some/dir-YUYV/NV12-640x480.bin.gz', (640, 480, 'NV12', None, None)),
        ('640x480-NV12-bt709-full.raw', (640, 480, 'NV12', 'bt709', 'full')),
        ('640x480-NV12-BT2020-Limited.raw', (640, 480, 'NV12', 'bt2020', 'limited')),
        # A format name with a '_' of its own, next to either separator.
        ('frame-640x480-XVYU12_16161616.raw', (640, 480, 'XVYU12_16161616', None, None)),
        (
            'frame_640x480_XVYU12_16161616_bt709_limited.raw.gz',
            (640, 480, 'XVYU12_16161616', 'bt709', 'limited'),
        ),
        ('XVYU12_16161616_640x480', (640, 480, 'XVYU12_16161616', None, None)),
        # The first format wins, and what follows it is still parsed.
        ('NV12-YUYV-640x480-full.raw', (640, 480, 'NV12', None, 'full')),
        ('XVYU12_16161616-NV12-640x480.raw', (640, 480, 'XVYU12_16161616', None, None)),
    ],
)
def test_parse(name, expected):
    parsed = parse_filename_heuristics(name)
    assert parsed is not None
    assert (
        parsed['width'],
        parsed['height'],
        parsed['format'].name,
        parsed.get('encoding'),
        parsed.get('range'),
    ) == expected


@pytest.mark.parametrize(
    'name',
    [
        # No format, or no size.
        'frame-640x480.raw',
        'frame-NV12.raw',
        'NV12-640.raw',
        '',
        # A format name is matched as it is spelled.
        'frame-640x480-nv12.raw',
        # It has to be written whole: with its own '_', and not as a part of
        # a longer word.
        'frame-640x480-XVYU12-16161616.raw',
        'frame-640x480-XVYU12_16161616x.raw',
        'XNV12-640x480.raw',
        'NV12x-640x480.raw',
    ],
)
def test_parse_fails(name):
    assert parse_filename_heuristics(name) is None
