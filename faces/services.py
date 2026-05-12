import cv2
import numpy as np
from pathlib import Path

_MODELS_DIR = Path(__file__).parent / "models"
_DETECTOR_PATH = str(_MODELS_DIR / "face_detection_yunet_2023mar.onnx")
_RECOGNIZER_PATH = str(_MODELS_DIR / "face_recognition_sface_2021dec.onnx")

_detector = None
_recognizer = None


def _get_detector():
    global _detector
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(
            model=_DETECTOR_PATH,
            config="",
            input_size=(320, 320),
            score_threshold=0.7,
            nms_threshold=0.3,
            top_k=5000,
        )
    return _detector


def _get_recognizer():
    global _recognizer
    if _recognizer is None:
        _recognizer = cv2.FaceRecognizerSF.create(
            model=_RECOGNIZER_PATH,
            config="",
        )
    return _recognizer


def get_face_embedding(image_bytes: bytes) -> np.ndarray | None:
    """Detecta rosto de maior confiança e retorna embedding 128-d. None se não detectar."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    detector = _get_detector()
    recognizer = _get_recognizer()

    h, w = img.shape[:2]
    detector.setInputSize((w, h))

    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None

    best_face = faces[np.argmax(faces[:, -1])]
    aligned = recognizer.alignCrop(img, best_face)
    return recognizer.feature(aligned)


def faces_match(
    emb1: np.ndarray,
    emb2: np.ndarray,
    threshold: float = 0.363,
) -> tuple[bool, float]:
    """Compara dois embeddings via cosine similarity. Threshold 0.363 = recomendado SFace."""
    score = _get_recognizer().match(emb1, emb2, cv2.FaceRecognizerSF_FR_COSINE)
    return score >= threshold, round(float(score), 4)
