import cv2, numpy as np, random

def random_flip(img, keypoints):
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        keypoints[::3] = 1 - keypoints[::3]
    return img, keypoints

def random_brightness(img):
    factor = random.uniform(0.7, 1.3)
    return cv2.convertScaleAbs(img, alpha=factor, beta=0)
