# SPDX-License-Identifier: LGPL-3.0-only
# Copyright (C) 2026, Tomi Valkeinen <tomi.valkeinen@ideasonboard.com>

from __future__ import annotations

import os
import re

from pixutils.formats import PixelFormats

__all__ = ['parse_filename_heuristics']


def parse_filename_heuristics(filename):
    """Try to parse width, height, format, range and encoding from filename"""
    basename = os.path.basename(filename)
    if basename.endswith('.gz'):
        basename = os.path.splitext(basename)[0]

    basename_no_ext = os.path.splitext(basename)[0]

    parts = re.split(r'[-_]', basename_no_ext)
    parts = [p for p in parts if p]

    if not parts:
        return None

    encoding_options = {'bt601', 'bt709', 'bt2020'}
    range_options = {'full', 'limited'}

    result = {}

    remaining_parts = parts[:]

    for part in parts:
        part_lower = part.lower()
        if part_lower in encoding_options:
            result['encoding'] = part_lower
            remaining_parts.remove(part)
        elif part_lower in range_options:
            result['range'] = part_lower
            remaining_parts.remove(part)

    for part in remaining_parts[:]:
        try:
            result['format'] = PixelFormats.find_by_name(part)
            remaining_parts.remove(part)
            break
        except StopIteration:
            continue

    if 'format' not in result:
        return None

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
