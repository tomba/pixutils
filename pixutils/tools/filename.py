# SPDX-License-Identifier: LGPL-3.0-only
# Copyright (C) 2026, Tomi Valkeinen <tomi.valkeinen@ideasonboard.com>

from __future__ import annotations

import functools
import os
import re

from pixutils.formats import PixelFormats

__all__ = ['parse_filename_heuristics']


@functools.cache
def _format_re() -> re.Pattern[str]:
    """A pattern that finds a format name standing between separators or the
    ends of a file name.

    The alternatives go longest first, so that a name which starts with
    another one is not cut short.
    """
    names = sorted((f.name for f in PixelFormats.get_formats()), key=len, reverse=True)
    alternatives = '|'.join(re.escape(n) for n in names)
    return re.compile(rf'(?<![^-_])(?:{alternatives})(?![^-_])')


def parse_filename_heuristics(filename):
    """Try to parse width, height, format, range and encoding from filename

    The name, without a '.gz' suffix and one more extension, is split on '-'
    and '_'. A format name has to be written whole and as it is spelled,
    between separators or the ends of the name; the leftmost one wins.
    """
    basename = os.path.basename(filename)
    if basename.endswith('.gz'):
        basename = os.path.splitext(basename)[0]

    basename_no_ext = os.path.splitext(basename)[0]

    # A format name can hold '_' itself (XVYU12_16161616), so the split would
    # cut it apart. Look for it in the whole name first and take it out.
    m = _format_re().search(basename_no_ext)
    if not m:
        return None

    fmt = PixelFormats.find_by_name(m[0])
    basename_no_ext = basename_no_ext[: m.start()] + basename_no_ext[m.end() :]

    parts = re.split(r'[-_]', basename_no_ext)
    parts = [p for p in parts if p]

    encoding_options = {'bt601', 'bt709', 'bt2020'}
    range_options = {'full', 'limited'}

    result: dict = {'format': fmt}

    remaining_parts = parts[:]

    for part in parts:
        part_lower = part.lower()
        if part_lower in encoding_options:
            result['encoding'] = part_lower
            remaining_parts.remove(part)
        elif part_lower in range_options:
            result['range'] = part_lower
            remaining_parts.remove(part)

    for part in remaining_parts:
        if 'x' in part:
            try:
                w, h = part.split('x', 1)
                result['width'] = int(w)
                result['height'] = int(h)
                break
            except (ValueError, IndexError):
                continue

    if 'width' not in result or 'height' not in result:
        return None

    return result
