import matplotlib.pyplot as plt
import cv2
import numpy as np

def draw_keypoints(image, keypoints, skeleton, color=(0, 255, 0)):
    img = image.copy()
    for i in range(0, len(keypoints), 3):
        x, y, v = keypoints[i : i + 3]
        if v > 0:
            cv2.circle(img, (int(x), int(y)), 4, color, -1)
    for bone in skeleton:
        p1, p2 = bone
        x1, y1, v1 = keypoints[p1 * 3 : p1 * 3 + 3]
        x2, y2, v2 = keypoints[p2 * 3 : p2 * 3 + 3]
        if v1 > 0 and v2 > 0:
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
    return img
