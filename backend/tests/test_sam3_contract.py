"""SAM3Segmenter against the real Transformers classes, with a tiny untrained model.

facebook/sam3 is gated, so CI cannot load it. This checks our calls into the library:
shapes, mask order and that several boxes work in one call. It says nothing about mask
quality. Skipped unless torch, torchvision and transformers are installed.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5.0")
pytest.importorskip("torchvision")

from app.core.config import settings  # noqa: E402
from app.ml.sam3_segmenter import SAM3Segmenter  # noqa: E402

BOXES = [[100, 50, 300, 400], [150, 60, 250, 110], [400, 100, 600, 450]]


@pytest.fixture(scope="module")
def segmenter():
    torch.manual_seed(0)
    config = transformers.Sam3TrackerVideoConfig()
    backbone = config.vision_config.backbone_config
    backbone.hidden_size = backbone.intermediate_size = 64
    backbone.num_hidden_layers, backbone.num_attention_heads, backbone.global_attn_indexes = 1, 2, [0]
    segmenter = SAM3Segmenter()
    segmenter.model = transformers.Sam3TrackerVideoModel(config).eval()
    with torch.no_grad():  # an untrained score head may say "no object", which blanks the mask
        segmenter.model.mask_decoder.pred_obj_score_head.proj_out.bias.fill_(100.0)
    segmenter.processor = transformers.Sam3TrackerVideoProcessor(
        transformers.Sam3ImageProcessor(), transformers.Sam2VideoVideoProcessor()
    )
    segmenter.dtype = torch.float32
    return segmenter


def test_each_box_gets_its_own_mask_in_order(segmenter, monkeypatch):
    monkeypatch.setattr(settings, "MASK_DENSITY_THRESHOLD", 0.0)
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    together = segmenter.segment_boxes(frame, BOXES)
    alone = [segmenter.segment_boxes(frame, [box])[0] for box in BOXES]
    assert [m.shape for m in together] == [(480, 640)] * 3
    for i, mask in enumerate(together):
        agreement = [float((mask == other).mean()) for other in alone]
        assert agreement[i] > 0.999
        assert all(value < 0.95 for j, value in enumerate(agreement) if j != i)


def test_no_boxes_means_no_model_call():
    assert SAM3Segmenter().segment_boxes(np.zeros((10, 10, 3), np.uint8), []) == []


def test_a_local_copy_is_used_without_the_network(segmenter, tmp_path, monkeypatch):
    segmenter.model.save_pretrained(tmp_path)
    segmenter.processor.save_pretrained(tmp_path)
    monkeypatch.setattr(settings, "SAM3_MODEL_PATH", tmp_path)
    monkeypatch.setattr(settings, "SAM3_MODEL_ID", "does-not/exist")
    monkeypatch.setattr(settings, "MASK_DENSITY_THRESHOLD", 0.0)
    local = SAM3Segmenter()
    local.initialize()
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    if local.device == "cpu":
        for ours, original in zip(local.segment_boxes(frame, BOXES), segmenter.segment_boxes(frame, BOXES)):
            assert np.array_equal(ours, original)
