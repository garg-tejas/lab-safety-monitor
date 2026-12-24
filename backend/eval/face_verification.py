"""Face verification on Labeled Faces in the Wild (LFW) with the app's own recognizer.

Same or different person, for the 1000 pairs of LFW's DevTest split (as fetched by
scikit-learn). Pairs where no face is found count as "different", as they would in the app.
LFW is press photos of public figures, so a lab camera with masks and goggles is harder.

    pip install scikit-learn pillow
    python -m eval.face_verification --output eval/results/face_verification.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.ml.face_recognition import FaceRecognizer


def verification_rates(similarities, same, threshold):
    """Share of same-person pairs accepted, of different-person pairs accepted, and accuracy."""
    accepted = np.asarray(similarities) >= threshold
    same = np.asarray(same, dtype=bool)
    return {
        "threshold": threshold,
        "true_accept_rate": round(float(accepted[same].mean()), 4),
        "false_accept_rate": round(float(accepted[~same].mean()), 4),
        "accuracy": round(float((accepted == same).mean()), 4),
    }


def main():
    from sklearn.datasets import fetch_lfw_pairs

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-home", type=Path, help="Where scikit-learn stores LFW")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = fetch_lfw_pairs(subset="test", color=True, resize=1.0, slice_=None, data_home=args.data_home)
    recognizer = FaceRecognizer()
    recognizer.initialize()

    def embed(image):
        faces = recognizer.detect_faces((image[:, :, ::-1] * 255).round().astype(np.uint8))
        centre = np.array(image.shape[1::-1]) / 2
        # LFW centres the named person; others can be in the background.
        faces.sort(key=lambda f: np.linalg.norm((np.array(f["box"][:2]) + f["box"][2:]) / 2 - centre))
        return faces[0]["embedding"] if faces else None

    similarities, missing = [], 0
    for first, second in data.pairs:
        embeddings = embed(first), embed(second)
        missing += sum(e is None for e in embeddings)
        similarities.append(recognizer.compare_embeddings(*embeddings))
    default = Settings(_env_file=None).FACE_RECOGNITION_THRESHOLD
    report = {
        "dataset": "LFW DevTest, 1000 pairs, funneled images",
        "model": "InsightFace buffalo_l",
        "images_without_a_face": missing,
        "configured_threshold": default,
        "note": "The configured threshold was chosen after seeing this table.",
        "rates": [verification_rates(similarities, data.target, t) for t in (0.3, 0.4, 0.5, 0.6, 0.7)],
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
