from PIL import Image
from pathlib import Path


def extract_frames(gif_file, output_dir, days, days_per_frame=0.1):
    gif = Image.open(gif_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for day in days:
        frame_number = round(day / days_per_frame)
        gif.seek(frame_number)

        gif.convert("RGB").save(output_dir / f"day_{day:g}.png")


days = [0, 0.5, 1, 3, 5]

extract_frames("dynamic_initial_N1_new_N3.gif", "figures/N1_to_N3", days)

extract_frames("dynamic_initial_N3_new_N1.gif", "figures/N3_to_N1", days)
