import json
from pathlib import Path

import fire
from matplotlib import pyplot as plt

from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects, extract_track_info


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    karts = extract_kart_objects(info_path, view_index, img_width, img_height)
    ego = next((k for k in karts if k["is_center_kart"]), None)
    if ego is None:
        return []

    captions = [
        f"{ego['kart_name']} is the ego car.",
        f"There are {len(karts)} karts in the scene.",
        f"The track is {extract_track_info(info_path)}.",
    ]
    ex, ey = ego["center"]
    for kart in karts:
        if kart is ego:
            continue
        x, y = kart["center"]
        captions.append(f"{kart['kart_name']} is {'left' if x < ex else 'right'} of the ego car.")
        captions.append(f"{kart['kart_name']} is {'in front of' if y < ey else 'behind'} the ego car.")
    return captions


def generate_dataset(data_dir: str = "data", split: str = "train", output_name: str = "generated_captions.json"):
    """
    Write captions for every view in data_dir/split to data_dir/split/<output_name>.
    """
    split_dir = Path(data_dir) / split
    all_captions = []
    for info_file in sorted(split_dir.glob("*_info.json")):
        base_name = info_file.stem.replace("_info", "")
        with open(info_file) as f:
            num_views = len(json.load(f)["detections"])
        for view_index in range(num_views):
            image_name = f"{base_name}_{view_index:02d}_im.jpg"
            if not (split_dir / image_name).exists():
                continue
            for caption in generate_caption(str(info_file), view_index):
                all_captions.append({"image_file": f"{split}/{image_name}", "caption": caption})

    out_path = split_dir / output_name
    with open(out_path, "w") as f:
        json.dump(all_captions, f)
    print(f"Wrote {len(all_captions)} captions to {out_path}")


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    fire.Fire({"check": check_caption, "generate": generate_dataset})


if __name__ == "__main__":
    main()
