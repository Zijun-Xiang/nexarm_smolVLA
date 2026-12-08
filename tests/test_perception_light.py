"""Exposure drift, shadows and glare must not look like a new cube."""

import cv2
import numpy as np

from nexarm_agent.perception import change_mask, cube_like


def scene():
    img = np.full((240, 320, 3), (60, 60, 55), np.uint8)  # dark mat
    img[:, 250:] = (70, 120, 190)  # wooden table on the right
    cv2.circle(img, (40, 40), 12, (255, 255, 255), -1)  # a lamp reflection that stays
    return img


def blobs(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cube_like(c)]


def test_only_the_cube_is_new():
    ref = scene()
    img = scene()
    img = np.clip(img.astype(np.float32) * (1.12, 1.10, 1.06), 0, 255).astype(np.uint8)  # exposure drift
    img[100:140, 60:130] = (img[100:140, 60:130] * 0.55).astype(np.uint8)  # a shadow on the mat
    img[150:190, 260:300] = (img[150:190, 260:300] * 0.6).astype(np.uint8)  # a shadow on the table
    img[60:85, 160:185] = (240, 200, 170)  # the light-blue cube
    found = blobs(change_mask(img, ref))
    assert len(found) == 1
    x, y, w, h = cv2.boundingRect(found[0])
    assert abs(x + w / 2 - 172) < 4 and abs(y + h / 2 - 72) < 4


def test_same_picture_has_nothing_new():
    assert not blobs(change_mask(scene(), scene()))
