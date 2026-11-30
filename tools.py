import cv2
import numpy as np
from typing import Dict, Any
from langchain_core.tools import tool


@tool
def process_image_vision_metrics(image_path: str) -> Dict[str, Any]:
    """Tool used by Agent 1 to perform image quality and geometric analysis."""
    img = cv2.imread(image_path)
    if img is None:
        return {"passed": False, "reason": "Image file unreadable or not found."}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))

    if laplacian_var < 45.0:
        return {"passed": False, "reason": f"Image blur score too low ({laplacian_var:.1f}). Focus camera and retake."}
    if mean_brightness < 30.0:
        return {"passed": False, "reason": f"Image too dark ({mean_brightness:.1f}/255). Improve lighting."}
    if mean_brightness > 235.0:
        return {"passed": False, "reason": f"Image overexposed ({mean_brightness:.1f}/255). Avoid flash glare."}

    # K-Means Color Quantization
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, _ = cv2.kmeans(pixels, 4, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    _, counts = np.unique(labels, return_counts=True)
    color_clusters = int(sum(1 for c in counts if (c / len(pixels)) > 0.05))

    # Border Irregularity
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_irregular = False
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if area > 0 and ((perimeter ** 2) / (4 * np.pi * area)) > 2.2:
            border_irregular = True

    return {
        "passed": True,
        "blur_score": laplacian_var,
        "brightness": mean_brightness,
        "color_cluster_count": color_clusters,
        "border_irregular": border_irregular
    }


@tool
def run_cnn_classifier_tool(image_path: str) -> Dict[str, float]:
    """Tool used by Agent 2 to infer HAM10000 diagnostic probabilities.

    Placeholder output until model.py's SkinSightCNN is trained and
    loaded here (see train/train_ham10000.py in the companion backend
    project). Swap this stub for real inference before relying on it
    for anything beyond a UI/pipeline demo.
    """
    return {
        "melanoma": 0.38,
        "basal_cell_carcinoma": 0.12,
        "nevus": 0.30,
        "benign_keratosis": 0.20
    }
