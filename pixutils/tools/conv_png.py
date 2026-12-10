# SPDX-License-Identifier: LGPL-3.0-only
# Copyright (C) 2026, Tomi Valkeinen <tomi.valkeinen@ideasonboard.com>

from __future__ import annotations

import argparse
import gzip
import sys
import typing

from pixutils.formats import PixelFormats

from .filename import parse_filename_heuristics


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
        '--backends', type=str, help='Comma-separated list of backends in priority order'
    )
    parser.add_argument('--output', '-o', required=True, help='Output PNG filename')
    args = parser.parse_args()

    try:
        import numpy as np
        from PIL import Image

        from pixutils.conv import buffer_to_bgr888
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

    bgr = buffer_to_bgr888(format, w, h, 0, buf, options)

    img = Image.fromarray(bgr)
    img.save(args.output)


if __name__ == '__main__':
    main()
