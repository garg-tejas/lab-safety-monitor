"""Assigns PPE, violation and action detections to people.

Each detection belongs to at most one person: the one it overlaps best. With person
masks the overlap is the share of the detection that lies on the person's silhouette;
without them it is the share inside the person's box.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

TIE_MARGIN = 0.05


def box_containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Share of `inner` that lies inside `outer`."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return float(width * height / area)


def mask_containment(inner: np.ndarray, outer: np.ndarray) -> float:
    """Share of `inner`'s pixels that are also set in `outer`."""
    if inner.shape != outer.shape:
        return 0.0
    inner = inner > 0
    area = int(inner.sum())
    return float((inner & (outer > 0)).sum() / area) if area else 0.0


def box_on_mask(box: Sequence[float], mask: np.ndarray) -> float:
    """Share of a box that is covered by a mask."""
    h, w = mask.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((mask[y1:y2, x1:x2] > 0).mean())


def _overlap(detection: Dict[str, Any], person: Dict[str, Any], use_masks: bool) -> float:
    if not use_masks:
        return box_containment(detection["box"], person["box"])
    if detection.get("mask") is not None:
        return mask_containment(detection["mask"], person["mask"])
    return box_on_mask(detection["box"], person["mask"])


def _centre_distance(detection: Dict[str, Any], person: Dict[str, Any]) -> float:
    box, body = detection["box"], person["box"]
    return abs((box[0] + box[2]) - (body[0] + body[2])) / max(body[2] - body[0], 1e-6)


def best_person(detection: Dict[str, Any], persons: List[Dict[str, Any]], threshold: float) -> Optional[int]:
    """Index of the person this detection belongs to, or None below `threshold`.

    Overlaps within TIE_MARGIN go to the horizontally closest person. Masks are used
    only when every person overlapping the detection has one, so scores stay comparable.
    """
    candidates = [i for i, p in enumerate(persons) if box_containment(detection["box"], p["box"]) > 0]
    if not candidates:
        return None
    use_masks = all(persons[i].get("mask") is not None for i in candidates)
    scores = {i: _overlap(detection, persons[i], use_masks) for i in candidates}
    top = max(scores.values())
    if top < threshold:
        return None
    tied = [i for i, score in scores.items() if top - score <= TIE_MARGIN]
    return min(tied, key=lambda i: _centre_distance(detection, persons[i]))


def associate(
    persons: List[Dict[str, Any]],
    ppe_detections: Dict[str, List[Dict[str, Any]]],
    violation_detections: Optional[Dict[str, List[Dict[str, Any]]]],
    action_violations: Optional[List[Dict[str, Any]]],
    required_ppe: Iterable[str],
    threshold: float = 0.3,
    absence_is_missing: bool = False,
) -> List[Dict[str, Any]]:
    """Attach PPE, missing PPE and actions to `persons` in place.

    `no_<item>` confidence is recorded for explicit violation detections. If the same
    person also has a positive detection of that item, the stronger of the two is kept.
    `absence_is_missing` is for detectors without violation classes: there, a required
    item that was not detected counts as missing.
    """
    required = set(required_ppe)
    for person in persons:
        person.update(
            detected_ppe=[], missing_ppe=[], action_violations=[], detection_confidence={}, ppe_detections=[]
        )

    def assign(groups: Dict[str, List[Dict[str, Any]]], is_violation: bool) -> None:
        for name, detections in groups.items():
            for detection in detections:
                index = best_person(detection, persons, threshold)
                if index is None:
                    continue
                person, score = persons[index], float(detection.get("score", 0.0))
                key = f"no_{name}" if is_violation else name
                if not is_violation or name in required:
                    confidence = person["detection_confidence"]
                    confidence[key] = max(confidence.get(key, 0.0), score)
                person["ppe_detections"].append(
                    {
                        "label": name,
                        "display_name": name,
                        "box": detection["box"],
                        "score": score,
                        "is_violation": is_violation,
                    }
                )

    assign(ppe_detections, False)
    assign(violation_detections or {}, True)
    for action in action_violations or []:
        index = best_person(action, persons, threshold)
        if index is not None:
            person, name, score = persons[index], action["action"], float(action.get("score", 0.0))
            person["action_violations"].append({"action": name, "score": score})
            person["ppe_detections"].append(
                {
                    "label": name,
                    "display_name": name,
                    "caption": f"Action: {name}",
                    "box": action["box"],
                    "score": score,
                    "is_violation": True,
                }
            )

    for person in persons:
        confidence = person["detection_confidence"]
        for name in required:
            if name in confidence and f"no_{name}" in confidence:
                weaker = f"no_{name}" if confidence[name] > confidence[f"no_{name}"] else name
                del confidence[weaker]
        person["detected_ppe"] = [k for k in confidence if not k.startswith("no_")]
        person["missing_ppe"] = [k[3:] for k in confidence if k.startswith("no_")]
        if absence_is_missing:
            person["missing_ppe"] = sorted(required - set(person["detected_ppe"]))
        person["is_violation"] = bool(person["missing_ppe"] or person["action_violations"])
    return persons
