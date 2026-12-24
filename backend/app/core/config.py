"""Application settings with environment variable support."""

import json
from pathlib import Path
from typing import Annotated, List, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # App settings
    APP_NAME: str = "Lab Safety"
    DEBUG: bool = False

    # Access: clients must send this key; when unset only this machine can use the API
    API_KEY: Optional[str] = None
    # Origins of the dashboard
    CORS_ORIGINS: Annotated[List[str], NoDecode] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./sentinelvision.db"

    # Detector settings
    DETECTOR_TYPE: str = Field(default="hybrid")
    DETECTION_CONFIDENCE_THRESHOLD: float = 0.5
    VIOLATION_CONFIDENCE_THRESHOLD: float = 0.3

    # Face recognition stores biometric data: turn it on only with consent
    ENABLE_FACE_RECOGNITION: bool = False
    FACE_RECOGNITION_THRESHOLD: float = 0.5  # cosine similarity; see eval/results/face_verification.json
    FACE_RECOGNITION_INTERVAL: int = Field(default=3, ge=1)  # look for faces on every nth frame
    FACE_MIN_SAMPLES: int = Field(default=3, ge=1)  # faces averaged before a track is identified
    FACE_MIN_SCORE: float = 0.6
    FACE_MIN_SIZE: int = 40  # pixels, face height

    # HuggingFace authentication (required for gated models like SAM3)
    HF_TOKEN: Optional[str] = Field(default=None)

    # SAM3 settings
    SAM3_MODEL: str = "facebook/sam3"
    SAM3_MODEL_ID: str = "facebook/sam3"  # Real SAM3 model on HuggingFace
    SAM3_MODEL_PATH: Optional[Path] = None  # local copy of the model repository, used if present
    USE_SAM3: bool = Field(default=True)

    # SAM2 settings
    SAM2_MODEL_TYPE: str = Field(default="sam2.1_hiera_base_plus")
    SAM2_MODEL_PATH: Optional[Path] = None
    USE_SAM2: bool = Field(default=True)  # fallback when SAM3 is off or cannot load; installed separately

    # Mask settings
    MASK_DENSITY_THRESHOLD: float = Field(default=0.1)
    ASSOCIATION_THRESHOLD: float = Field(default=0.3)  # min overlap to give a detection to a person
    SHOW_MASKS: bool = Field(default=True)
    MASK_ALPHA: float = Field(default=0.4)

    # Mock mode
    USE_MOCK_DETECTOR: bool = False
    USE_MOCK_FACE: bool = False

    # Temporal filtering
    FRAME_SAMPLE_RATE: int = 10
    TRACK_IDLE_FRAMES: int = Field(default=30, ge=1)  # frames before a vanished track's event is closed
    TRACK_MIN_HITS: int = Field(default=3, ge=1)  # detections before a track can raise a violation

    # Uploads and jobs
    MAX_UPLOAD_MB: int = Field(default=500, ge=1)
    MAX_RETAINED_JOBS: int = Field(default=100, ge=1)
    TEMPORAL_BUFFER_SIZE: int = 3
    TEMPORAL_VIOLATION_MIN_FRAMES: int = 2
    TEMPORAL_VIOLATION_MIN_FRAMES_CLEAR: int = (
        3  # Frames without violation to clear (hysteresis)
    )
    TEMPORAL_FUSION_STRATEGY: str = Field(default="ema")
    TEMPORAL_EMA_ALPHA: float = Field(default=0.7)
    TEMPORAL_CONFIDENCE_THRESHOLD: float = Field(default=0.4)

    # Live stream settings
    LIVE_STREAM_DISPLAY_FPS: int = Field(default=30)  # Display frame rate
    LIVE_STREAM_PROCESS_FPS: int = Field(
        default=3
    )  # ML processing rate (lower = faster)
    LIVE_STREAM_QUEUE_SIZE: int = Field(default=2)  # Max queued frames for processing

    # Multi-scale detection
    MULTI_SCALE_ENABLED: bool = Field(default=True)  # runs the PPE model once per factor
    MULTI_SCALE_FACTORS: List[float] = Field(default=[1.0, 1.5, 2.0])  # multiples of the input size
    MULTI_SCALE_NMS_THRESHOLD: float = Field(default=0.5)

    # PPE configuration
    PPE_PROMPTS: List[str] = Field(
        default=["safety goggles", "face mask", "lab coat", "gloves", "head mask"]
    )
    REQUIRED_PPE: List[str] = Field(default=["safety goggles", "face mask", "lab coat"])

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    WEIGHTS_DIR: Optional[Path] = None
    DATA_DIR: Optional[Path] = None
    VIDEOS_DIR: Optional[Path] = None
    SNAPSHOTS_DIR: Optional[Path] = None
    PROCESSED_DIR: Optional[Path] = None
    ENABLE_SNAPSHOT_CAPTURE: bool = True
    YOLOV11_MODEL_PATH: Optional[Path] = None

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def split_origins(cls, value):
        """Accept both `a,b` and a JSON list, as either is natural in a .env file."""
        if not isinstance(value, str):
            return value
        if value.lstrip().startswith("["):
            return json.loads(value)
        return [origin.strip() for origin in value.split(",") if origin.strip()]

    @model_validator(mode="after")
    def set_derived_paths(self):
        """Set derived paths after initialization."""
        if self.WEIGHTS_DIR is None:
            object.__setattr__(self, "WEIGHTS_DIR", self.BASE_DIR / "weights")

        if self.DATA_DIR is None:
            object.__setattr__(self, "DATA_DIR", self.BASE_DIR.parent / "data")

        if self.VIDEOS_DIR is None:
            object.__setattr__(self, "VIDEOS_DIR", self.DATA_DIR / "videos")

        if self.SNAPSHOTS_DIR is None:
            object.__setattr__(self, "SNAPSHOTS_DIR", self.DATA_DIR / "snapshots")

        if self.PROCESSED_DIR is None:
            object.__setattr__(self, "PROCESSED_DIR", self.DATA_DIR / "processed")

        if self.SAM2_MODEL_PATH is None:
            object.__setattr__(
                self,
                "SAM2_MODEL_PATH",
                self.WEIGHTS_DIR / "sam2" / "sam2.1_hiera_base_plus.pt",
            )

        if self.SAM3_MODEL_PATH is None:
            object.__setattr__(self, "SAM3_MODEL_PATH", self.WEIGHTS_DIR / "sam3")

        # Set YOLOv11 model path (prefer .pt over .onnx)
        if self.YOLOV11_MODEL_PATH is None:
            pt_path = self.WEIGHTS_DIR / "ppe_detector" / "best.pt"
            onnx_path = self.WEIGHTS_DIR / "ppe_detector" / "best.onnx"

            if pt_path.exists():
                object.__setattr__(self, "YOLOV11_MODEL_PATH", pt_path)
            elif onnx_path.exists():
                object.__setattr__(self, "YOLOV11_MODEL_PATH", onnx_path)
            else:
                object.__setattr__(self, "YOLOV11_MODEL_PATH", pt_path)

        return self

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
