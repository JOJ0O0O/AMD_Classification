"""Check images/combined for images with identical decoded pixel content."""

import hashlib
from pathlib import Path

from PIL import Image, ImageOps


def main() -> int:
    """
    Check for duplicate images based on their decoded pixel content.

    Date: 2026-12-07.
    Written by: Chat-GPT 6.2 Luna.
    Level: 3, the function was writtten by AI, augmented and verified by me. -JS
    """
    image_folder = Path(__file__).resolve().parent.parent / "images" / "combined"
    if not image_folder.is_dir():
        print(f"ERROR: Image folder does not exist: {image_folder}")
        return 2

    files = sorted(path for path in image_folder.rglob("*") if path.is_file())
    if not files:
        print(f"ERROR: No files found in {image_folder}")
        return 2

    images_by_content: dict[tuple[tuple[int, int], bytes], list[Path]] = {}
    errors: list[tuple[Path, str]] = []

    for path in files:
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                content_key = (
                    image.size,
                    hashlib.sha256(image.tobytes()).digest(),
                )
            images_by_content.setdefault(content_key, []).append(path)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            errors.append((path, str(error)))

    duplicate_groups = [
        paths for paths in images_by_content.values() if len(paths) > 1
    ]
    duplicate_copies = sum(len(paths) - 1 for paths in duplicate_groups)
    checked_count = sum(len(paths) for paths in images_by_content.values())

    print(f"Checked {checked_count} readable images in {image_folder}.")
    print(f"Unique decoded images: {len(images_by_content)}.")

    if duplicate_groups:
        print(
            f"Found {duplicate_copies} duplicate image(s) "
            f"in {len(duplicate_groups)} group(s):"
        )
        for paths in duplicate_groups:
            print("  Identical image:")
            for path in paths:
                print(f"    {path.relative_to(image_folder)}")
    else:
        print("No pixel-identical duplicates found.")

    if errors:
        print(f"Could not read {len(errors)} file(s):")
        for path, error in errors:
            print(f"  {path.relative_to(image_folder)}: {error}")
        return 2

    return 1 if duplicate_groups else 0


if __name__ == "__main__":
    raise SystemExit(main())