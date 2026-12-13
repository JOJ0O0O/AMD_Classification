from pathlib import Path
from PIL import Image

'''
AI Declaration: Usage Level 0, the code was written from scratch. No debugging was needed.
'''

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "images" / "combined"
OUTPUT_DIR = PROJECT_ROOT / "results" / "random_forest" / "downscaled_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_NAMES = ["39.jpg", "55_right.jpg", "1072_left.jpg"]

for name in IMAGE_NAMES:
    matches = list(DATA_DIR.rglob(name))

    if len(matches) != 1:
        raise ValueError(f"Expected one match for {name}, found {len(matches)}")

    image_path = matches[0]
    disease = image_path.parent.name

    with Image.open(image_path) as image:
        resized = image.convert("RGB").resize((128, 128))

    filename = f"{disease}_{image_path.stem}_128x128.pdf"
    resized.save(OUTPUT_DIR / filename)

    print(f"Saved: {filename}")