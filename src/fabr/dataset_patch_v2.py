from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_rgb(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def read_mask(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("L")
    if image.size != (size, size):
        image = image.resize((size, size), Image.NEAREST)
    return (np.asarray(image) > 0).astype(np.float32)


def disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def boundary_band(mask: np.ndarray, radius: int = 4) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    dilated = cv2.dilate(binary, disk(radius))
    eroded = cv2.erode(binary, disk(radius))
    return ((dilated - eroded) > 0).astype(np.float32)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    return (cv2.dilate(binary, disk(radius)) > 0).astype(np.float32)


def gap_risk_from_box(box: np.ndarray) -> np.ndarray:
    binary = (box > 0).astype(np.uint8)
    output = np.zeros_like(binary)
    for radius in (5, 9, 15):
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, disk(radius))
        output[(closed > 0) & (binary == 0)] = 1
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for index, item in enumerate(hierarchy[0]):
            if item[3] != -1:
                cv2.drawContours(output, contours, index, 1, thickness=-1)
    return output.astype(np.float32)
