import json, os, shutil

def convert_to_yolo_pose(json_path, output_dir):
    with open(json_path, "r") as f:
        data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    for img in data["images"]:
        img_name = img["file_name"]
        height, width = img["height"], img["width"]
        annotations = [ann for ann in data["annotations"] if ann["image_id"] == img["id"]]
        label_path = os.path.join(output_dir, os.path.splitext(img_name)[0] + ".txt")

        with open(label_path, "w") as f_label:
            for ann in annotations:
                keypoints = ann["keypoints"]
                x_center = ann["bbox"][0] / width + ann["bbox"][2] / (2 * width)
                y_center = ann["bbox"][1] / height + ann["bbox"][3] / (2 * height)
                width_n = ann["bbox"][2] / width
                height_n = ann["bbox"][3] / height
                keypoints_str = " ".join([str(round(k / width if i%3==0 else k / height, 6)) for i, k in enumerate(keypoints)])
                f_label.write(f"0 {x_center:.6f} {y_center:.6f} {width_n:.6f} {height_n:.6f} {keypoints_str}\n")

if __name__ == "__main__":
    convert_to_yolo_pose("dataset/annotations.json", "data/labels/train")
