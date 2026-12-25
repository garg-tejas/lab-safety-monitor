"""Drawing of masks, boxes and labels."""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any


# Color scheme (BGR format for OpenCV)
COLORS = {
    "person": (255, 0, 0),  # Blue
    "safety goggles": (0, 255, 0),  # Green
    "face mask": (0, 255, 255),  # Yellow
    "lab coat": (255, 255, 0),  # Cyan
    "gloves": (255, 0, 255),  # Magenta
    "safety shoes": (0, 165, 255),  # Orange
    "violation": (0, 0, 255),  # Red
    "tentative": (0, 255, 255),  # Yellow
    "default": (128, 128, 128),  # Gray
}


def get_color(label: str, is_violation: bool = False) -> Tuple[int, int, int]:
    """BGR colour of a label."""
    if is_violation:
        return COLORS["violation"]

    label_lower = label.lower()
    return COLORS.get(label_lower, COLORS["default"])


def draw_mask_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int],
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend an (H, W) mask over a BGR frame. Alpha 1 is opaque."""
    # Ensure mask matches frame size
    if mask.shape[:2] != frame.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]))

    overlay = frame.copy()
    mask_bool = mask > 0

    overlay[mask_bool] = color

    result = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    result[~mask_bool] = frame[~mask_bool]

    return result


def draw_violation_indicator(
    frame: np.ndarray,
    person_box: List[float],
    missing_ppe: List[str],
) -> np.ndarray:
    """Violation warning below a person box."""
    if not missing_ppe:
        return frame

    result = frame.copy()
    x1, y1, x2, y2 = [int(c) for c in person_box]

    short_names = []
    for ppe in missing_ppe:
        short = ppe.replace("safety ", "").replace("protective ", "")
        short_names.append(short)

    warning_text = "MISSING: " + ", ".join(short_names)

    (text_w, text_h), _ = cv2.getTextSize(
        warning_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )

    bg_y1 = y2 + 5
    bg_y2 = y2 + text_h + 15
    cv2.rectangle(
        result, (x1, bg_y1), (x1 + text_w + 8, bg_y2), COLORS["violation"], -1
    )

    cv2.putText(
        result,
        warning_text,
        (x1 + 4, bg_y2 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    return result


def draw_person_with_ppe(
    frame: np.ndarray,
    person: Dict[str, Any],
    ppe_detections: List[Dict[str, Any]],
    show_masks: bool = True,
    mask_alpha: float = 0.4,
) -> np.ndarray:
    """A person with their PPE detections."""
    result = frame.copy()

    is_violation = person.get("stable_violation", False)
    track_state = person.get("track_state", "confirmed")
    track_id = person.get("track_id", "?")

    if track_state == "tentative":
        base_color = COLORS["tentative"]
    elif is_violation:
        base_color = COLORS["violation"]
    else:
        base_color = COLORS["person"]

    person_mask = person.get("mask")
    if show_masks and person_mask is not None:
        result = draw_mask_overlay(result, person_mask, base_color, mask_alpha)

    person_box = person.get("box", [0, 0, 100, 100])
    x1, y1, x2, y2 = [int(c) for c in person_box]
    thickness = 3 if is_violation else 2
    cv2.rectangle(result, (x1, y1), (x2, y2), base_color, thickness)

    for ppe in ppe_detections:
        ppe_label = ppe.get("label", "ppe")
        ppe_box = ppe.get("box", [0, 0, 0, 0])
        is_violation_ppe = ppe.get("is_violation", False)

        ppe_color = get_color(ppe_label, is_violation_ppe)

        px1, py1, px2, py2 = [int(c) for c in ppe_box]
        thickness = 2 if is_violation_ppe else 1
        cv2.rectangle(result, (px1, py1), (px2, py2), ppe_color, thickness)

        if is_violation_ppe:
            label = ppe.get("caption", f"Missing: {ppe_label}")
            cv2.putText(
                result,
                label,
                (px1, py1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

    label = f"T{track_id}"
    if track_state == "tentative":
        label = f"{label} (detecting...)"

    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(result, (x1, y1 - text_h - 10), (x1 + text_w + 4, y1), base_color, -1)
    cv2.putText(
        result,
        label,
        (x1 + 2, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    if is_violation:
        result = draw_violation_indicator(result, person_box, person.get("stable_missing_ppe", []))

    return result


def draw_frame_info(
    frame: np.ndarray,
    frame_number: int,
    num_tracks: int,
    num_violations: int = 0,
) -> np.ndarray:
    """Frame information overlay."""
    result = frame.copy()

    info_text = f"Frame: {frame_number} | Tracks: {num_tracks}"
    if num_violations > 0:
        info_text += f" | Violations: {num_violations}"

    cv2.putText(
        result,
        info_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    return result
