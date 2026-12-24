import numpy as np
import pytest

from app.ml.association import associate, box_containment, box_on_mask, mask_containment

REQUIRED = ["safety goggles", "face mask"]
LEFT, RIGHT = [100, 50, 340, 400], [290, 50, 450, 400]  # adjacent people whose boxes overlap


def mask(x1, y1, x2, y2):
    out = np.zeros((480, 640), np.uint8)
    out[y1:y2, x1:x2] = 1
    return out


def people(*boxes, masks=None):
    return [{"box": list(b), "mask": masks[i] if masks else None} for i, b in enumerate(boxes)]


def det(box, score=0.8, **extra):
    return {"box": list(box), "score": score, "mask": None, **extra}


def missing(persons):
    return [p["missing_ppe"] for p in persons]


def test_violation_goes_to_one_person_only():
    persons = associate(people(LEFT, RIGHT), {}, {"safety goggles": [det([360, 60, 410, 110])]}, [], REQUIRED)
    assert missing(persons) == [[], ["safety goggles"]]


@pytest.mark.parametrize("with_ppe_mask", [False, True])
def test_person_mask_decides_when_boxes_overlap(with_ppe_mask):
    """The detection lies inside both boxes, but only on the right person's silhouette."""
    region = [300, 60, 335, 110]
    persons = people(LEFT, RIGHT, masks=[mask(100, 50, 295, 400), mask(296, 50, 450, 400)])
    detection = det(region)
    if with_ppe_mask:
        detection["mask"] = mask(*region)
    associate(persons, {}, {"safety goggles": [detection]}, [], REQUIRED)
    assert missing(persons) == [[], ["safety goggles"]]


def test_equal_overlap_goes_to_the_closest_person():
    persons = associate(people([0, 0, 200, 400], [100, 0, 300, 400]), {}, {"face mask": [det([170, 20, 198, 60])]}, [], REQUIRED)
    assert missing(persons) == [[], ["face mask"]]


def test_two_people_can_miss_the_same_item():
    detections = [det([150, 60, 200, 110]), det([360, 60, 410, 110])]
    persons = associate(people(LEFT, RIGHT), {}, {"safety goggles": detections}, [], REQUIRED)
    assert missing(persons) == [["safety goggles"]] * 2


@pytest.mark.parametrize("worn,absent,expected", [(0.95, 0.42, []), (0.5, 0.9, ["safety goggles"])])
def test_contradicting_detections_keep_the_stronger_one(worn, absent, expected):
    box = [150, 60, 200, 110]
    [person] = associate(
        people(LEFT), {"safety goggles": [det(box, worn)]}, {"safety goggles": [det(box, absent)]}, [], REQUIRED
    )
    assert person["missing_ppe"] == expected
    assert person["detected_ppe"] == ([] if expected else ["safety goggles"])


def test_items_that_are_not_required_are_never_missing():
    [person] = associate(people(LEFT), {}, {"gloves": [det([150, 200, 200, 250])]}, [], REQUIRED)
    assert person["missing_ppe"] == [] and not person["is_violation"]


def test_unrelated_and_actions():
    [person] = associate(
        people(LEFT),
        {},
        {"face mask": [det([500, 60, 550, 110])]},
        [det([150, 100, 200, 150], 0.7, action="drinking")],
        REQUIRED,
    )
    assert person["missing_ppe"] == []
    assert person["action_violations"] == [{"action": "drinking", "score": 0.7}]


def test_absence_counts_only_for_detectors_without_violation_classes():
    worn = {"safety goggles": [det([150, 60, 200, 110])]}
    [person] = associate(people(LEFT), worn, {}, [], REQUIRED, absence_is_missing=True)
    assert person["missing_ppe"] == ["face mask"]
    [person] = associate(people(LEFT), worn, {}, [], REQUIRED)
    assert person["missing_ppe"] == []


def test_overlap_measures():
    assert box_containment([0, 0, 10, 10], [5, 0, 20, 10]) == 0.5
    assert box_containment([0, 0, 10, 10], [10, 0, 20, 10]) == 0
    assert mask_containment(mask(0, 0, 10, 10), mask(5, 0, 20, 10)) == 0.5
    assert mask_containment(mask(0, 0, 0, 0), mask(0, 0, 10, 10)) == 0
    assert box_on_mask([0, 0, 10, 10], mask(5, 0, 20, 10)) == 0.5
    assert box_on_mask([700, 0, 710, 10], mask(0, 0, 10, 10)) == 0
