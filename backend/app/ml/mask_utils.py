"""
Mask Utilities

Utility functions for mask operations and visualization.
Used by the hybrid YOLO + SAM 2/3 pipeline.
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Dict, Any

logger = logging.getLogger(__name__)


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
    """
    Get color for a given label.

    Args:
        label: Detection label (e.g., "person", "safety goggles")
        is_violation: Whether this is a violation

    Returns:
        BGR color tuple
    """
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
    """
    Draw a semi-transparent mask overlay on a frame.

    Args:
        frame: BGR image (H, W, 3)
        mask: Binary mask (H, W)
        color: BGR color tuple
        alpha: Transparency (0 = transparent, 1 = opaque)

    Returns:
        Frame with mask overlay
    """
    if mask is None or mask.size == 0:
        logger.debug("[MaskUtils] draw_mask_overlay: mask is None or empty")
        return frame

    mask_pixels = int(np.sum(mask > 0))
    logger.debug(
        f"[MaskUtils] draw_mask_overlay: mask_pixels={mask_pixels}, shape={mask.shape}, color={color}, alpha={alpha}"
    )

    # Ensure mask matches frame size
    if mask.shape[:2] != frame.shape[:2]:
        logger.debug(
            f"[MaskUtils] Resizing mask from {mask.shape[:2]} to {frame.shape[:2]}"
        )
        mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]))

    # Create colored overlay
    overlay = frame.copy()
    mask_bool = mask > 0

    # Apply color to masked region
    overlay[mask_bool] = color

    # Blend with original frame
    result = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Keep non-masked regions unchanged
    result[~mask_bool] = frame[~mask_bool]

    return result


def draw_violation_indicator(
    frame: np.ndarray,
    person_box: List[float],
    missing_ppe: List[str],
) -> np.ndarray:
    """
    Draw a violation warning indicator below a person box.

    Args:
        frame: BGR image
        person_box: Person bounding box [x1, y1, x2, y2]
        missing_ppe: List of missing PPE items

    Returns:
        Annotated frame
    """
    if not missing_ppe:
        return frame

    result = frame.copy()
    x1, y1, x2, y2 = [int(c) for c in person_box]

    # Shorten PPE names
    short_names = []
    for ppe in missing_ppe:
        short = ppe.replace("safety ", "").replace("protective ", "")
        short_names.append(short)

    warning_text = "MISSING: " + ", ".join(short_names)

    # Draw warning below the box
    (text_w, text_h), _ = cv2.getTextSize(
        warning_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )

    # Warning background
    bg_y1 = y2 + 5
    bg_y2 = y2 + text_h + 15
    cv2.rectangle(
        result, (x1, bg_y1), (x1 + text_w + 8, bg_y2), COLORS["violation"], -1
    )

    # Warning text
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
    """
    Draw a person with their associated PPE detections.

    Args:
        frame: BGR image
        person: Person detection dict with box, mask, track_id, etc.
        ppe_detections: List of PPE detections associated with this person
        show_masks: Whether to draw mask overlays
        mask_alpha: Mask transparency

    Returns:
        Annotated frame
    """
    result = frame.copy()

    # Determine if person has violations
    is_violation = person.get("stable_violation", False)
    track_state = person.get("track_state", "confirmed")
    track_id = person.get("track_id", "?")

    # Choose base color
    if track_state == "tentative":
        base_color = COLORS["tentative"]
    elif is_violation:
        base_color = COLORS["violation"]
    else:
        base_color = COLORS["person"]

    # Draw person mask
    person_mask = person.get("mask")
    if show_masks and person_mask is not None:
        mask_pixels = int(np.sum(person_mask > 0))
        logger.debug(
            f"[MaskUtils] Drawing person mask for track {track_id}: {mask_pixels} pixels, shape={person_mask.shape}"
        )
        result = draw_mask_overlay(result, person_mask, base_color, mask_alpha)
    else:
        if show_masks:
            logger.debug(
                f"[MaskUtils] No mask for track {track_id} (show_masks={show_masks}, mask={person_mask is not None})"
            )

    # Draw person box
    person_box = person.get("box", [0, 0, 100, 100])
    x1, y1, x2, y2 = [int(c) for c in person_box]
    thickness = 3 if is_violation else 2
    cv2.rectangle(result, (x1, y1), (x2, y2), base_color, thickness)

    # Draw PPE detections
    for ppe in ppe_detections:
        ppe_label = ppe.get("label", "ppe")
        ppe_box = ppe.get("box", [0, 0, 0, 0])
        ppe_mask = ppe.get("mask")
        is_violation_ppe = ppe.get("is_violation", False)

        # Use red color for violation PPE boxes
        if is_violation_ppe:
            ppe_color = (0, 0, 255)  # Red for violations
        else:
            ppe_color = get_color(ppe_label)

        # Draw PPE mask
        if show_masks and ppe_mask is not None:
            result = draw_mask_overlay(result, ppe_mask, ppe_color, mask_alpha * 0.8)

        # Draw PPE box (thicker for violations)
        px1, py1, px2, py2 = [int(c) for c in ppe_box]
        thickness = 2 if is_violation_ppe else 1
        cv2.rectangle(result, (px1, py1), (px2, py2), ppe_color, thickness)

        # Add label for violations
        if is_violation_ppe:
            display_name = ppe.get("display_name", ppe_label)
            label = ppe.get("caption", f"Missing: {display_name}")
            cv2.putText(
                result,
                label,
                (px1, py1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

    # Build label
    label = f"T{track_id}"
    if track_state == "tentative":
        label = f"{label} (detecting...)"

    # Draw label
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

    # Draw violation indicator
    if is_violation:
        result = draw_violation_indicator(result, person_box, person.get("stable_missing_ppe", []))

    return result


def draw_frame_info(
    frame: np.ndarray,
    frame_number: int,
    num_tracks: int,
    num_violations: int = 0,
) -> np.ndarray:
    """
    Draw frame information overlay.

    Args:
        frame: BGR image
        frame_number: Current frame number
        num_tracks: Number of active tracks
        num_violations: Number of current violations

    Returns:
        Annotated frame
    """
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
