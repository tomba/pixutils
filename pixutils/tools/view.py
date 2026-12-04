# SPDX-License-Identifier: LGPL-3.0-only
# Copyright (C) 2024, Tomi Valkeinen <tomi.valkeinen@ideasonboard.com>

# Qt methods give false positives about incompatible overrides
# pyright: reportIncompatibleMethodOverride=false

from __future__ import annotations

import argparse
import gzip
import os
import re
import sys
import typing

from pixutils.formats import PixelFormats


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

    # A format name can hold underscores itself (PISP_COMP1_RGGB), so look at
    # runs of consecutive parts, the longest first.
    for count in range(len(remaining_parts), 0, -1):
        for first in range(len(remaining_parts) - count + 1):
            name = '_'.join(remaining_parts[first : first + count])
            try:
                result['format'] = PixelFormats.find_by_name(name)
            except StopIteration:
                continue
            del remaining_parts[first : first + count]
            break
        if 'format' in result:
            break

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file')
    parser.add_argument(
        'width', nargs='?', help='Width in pixels (optional if filename contains heuristics)'
    )
    parser.add_argument(
        'height', nargs='?', help='Height in pixels (optional if filename contains heuristics)'
    )
    parser.add_argument(
        'format', nargs='?', help='Pixel format (optional if filename contains heuristics)'
    )
    parser.add_argument('--range', choices=['full', 'limited'], help='Color range')
    parser.add_argument('--encoding', choices=['bt601', 'bt709', 'bt2020'], help='Color encoding')
    parser.add_argument('--demosaic', choices=['3x3', 'mosaic'], help='Demosaic method')
    parser.add_argument(
        '--backends',
        type=str,
        default=None,
        help='Comma-separated list of backends in priority order',
    )
    args = parser.parse_args()

    try:
        import numpy as np
        from PyQt6 import QtCore, QtWidgets

        from pixutils.qt import ImageViewerWidget
    except ModuleNotFoundError as e:
        sys.exit(
            f"{parser.prog}: cannot import '{e.name}'; "
            "install pixutils with the 'tools' extra (pixutils[tools])"
        )

    if args.width and args.height and args.format:
        format = PixelFormats.find_by_name(args.format)
        w = int(args.width)
        h = int(args.height)
        detected_encoding = args.encoding
        detected_range = args.range
    else:
        parsed = parse_filename_heuristics(args.file)
        if parsed is None:
            if not args.width or not args.height or not args.format:
                parser.error(
                    'Could not detect parameters from filename. Please provide width, height, and format arguments.'
                )
            format = PixelFormats.find_by_name(args.format)
            w = int(args.width)
            h = int(args.height)
            detected_encoding = args.encoding
            detected_range = args.range
        else:
            format = parsed['format']
            w = parsed['width']
            h = parsed['height']
            detected_encoding = parsed.get('encoding')
            detected_range = parsed.get('range')

    if args.file == '-':
        buf = np.frombuffer(sys.stdin.buffer.read(), dtype=np.uint8)
    elif args.file.endswith('.gz'):
        with gzip.open(args.file, 'rb') as f:
            data = typing.cast(bytes, f.read())
            buf = np.frombuffer(data, dtype=np.uint8)
    else:
        with open(args.file, 'rb') as f:
            buf = np.frombuffer(f.read(), dtype=np.uint8)

    qapp = QtWidgets.QApplication(sys.argv)

    options = {}
    final_range = args.range if args.range else detected_range
    final_encoding = args.encoding if args.encoding else detected_encoding

    if final_range:
        options['range'] = final_range
    if final_encoding:
        options['encoding'] = final_encoding
    if args.demosaic:
        options['demosaic_method'] = args.demosaic
    if args.backends:
        options['backends'] = [b.strip() for b in args.backends.split(',')]

    # Handle stdin case: args.file can be '-' or None
    filename = args.file if args.file and args.file != '-' else None

    viewer = ImageViewerWidget(options)
    viewer.setNumStreams(1)

    window = QtWidgets.QMainWindow()
    window.setCentralWidget(viewer)
    window.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    window.setWindowTitle(f'View {filename}')
    window.resize(1600, 1000)
    window.show()

    viewer.set_frame(0, w, h, format, buf)

    qapp.exec()


if __name__ == '__main__':
    main()
