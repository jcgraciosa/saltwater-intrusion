#!/usr/bin/env python3
"""
gif_maker.py — assemble a GIF from timestep screenshot PNGs.

Usage:
    python src/gif_maker.py <frames_dir>
    python src/gif_maker.py <frames_dir> --duration 150 --output my.gif
    python src/gif_maker.py --list          # show available output directories

Examples:
    python src/gif_maker.py output/Elder_res32_Cdeg3_Pdeg1_Vdeg2_order1_Ctarg2.0
    python src/gif_maker.py output/Island_res16_Cdeg3_Hdeg2_Vdeg2_order1_Ctarg5.0 -d 80
"""
import argparse
import glob
import os
import sys

OUTPUT_ROOT = os.path.join(os.path.dirname(__file__), "..", "output")


def list_dirs():
    output_root = os.path.abspath(OUTPUT_ROOT)
    if not os.path.isdir(output_root):
        print(f"No output directory found at {output_root}")
        return
    dirs = sorted(d for d in os.listdir(output_root)
                  if os.path.isdir(os.path.join(output_root, d)))
    if not dirs:
        print("No output directories found.")
        return
    print(f"Available output directories ({output_root}):")
    for d in dirs:
        frames = glob.glob(os.path.join(output_root, d, "gif_frame_*.png"))
        print(f"  {d}  ({len(frames)} frames)")


def make_gif(frames_dir, output_path, pattern, duration, loop):
    try:
        from PIL import Image
    except ImportError:
        print("Pillow is required: pip install Pillow")
        sys.exit(1)

    frame_paths = sorted(glob.glob(os.path.join(frames_dir, pattern)))

    if not frame_paths:
        print(f"No frames found matching pattern '{pattern}' in: {frames_dir}")
        sys.exit(1)

    print(f"Found {len(frame_paths)} frames in {frames_dir}")
    imgs = []
    for f in frame_paths:
        with Image.open(f) as im:
            imgs.append(im.copy())
    imgs[0].save(
        output_path,
        save_all=True,
        append_images=imgs[1:],
        duration=duration,
        loop=loop,
    )
    print(f"GIF saved: {output_path}  ({len(imgs)} frames, {duration} ms/frame)")


def main():
    parser = argparse.ArgumentParser(
        description="Assemble a GIF from timestep screenshot PNGs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("frames_dir", nargs="?",
                        help="Directory containing gif_frame_*.png files")
    parser.add_argument("--list", action="store_true",
                        help="List available output directories and frame counts")
    parser.add_argument("--output", "-o", default=None,
                        help="Output GIF path (default: <frames_dir>/animation.gif)")
    parser.add_argument("--pattern", "-p", default="gif_frame_[0-9]*.png",
                        help="Glob pattern for input frames (default: gif_frame_[0-9]*.png)")
    parser.add_argument("--duration", "-d", type=int, default=100,
                        help="Milliseconds per frame (default: 100)")
    parser.add_argument("--loop", "-l", type=int, default=0,
                        help="Loop count, 0 = infinite (default: 0)")
    args = parser.parse_args()

    if args.list:
        list_dirs()
        return

    if not args.frames_dir:
        parser.print_help()
        sys.exit(1)

    frames_dir = args.frames_dir
    if not os.path.isdir(frames_dir):
        # Try relative to output root
        candidate = os.path.join(os.path.abspath(OUTPUT_ROOT), frames_dir)
        if os.path.isdir(candidate):
            frames_dir = candidate
        else:
            print(f"Error: directory not found: {args.frames_dir}")
            sys.exit(1)

    output_path = args.output or os.path.join(frames_dir, "animation.gif")
    make_gif(frames_dir, output_path, args.pattern, args.duration, args.loop)


if __name__ == "__main__":
    main()
