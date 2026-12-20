"""Display source pixels independently of the analysis resolution."""
import cv2
import numpy as np


def compose_preview(source, analysis_base, annotated):
    if source.shape == annotated.shape:
        return annotated
    size = (source.shape[1], source.shape[0])
    # Only copy rendered UI pixels. Untouched camera pixels remain full quality.
    mask = np.any(annotated != analysis_base, axis=2).astype(np.uint8)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay = cv2.resize(annotated, size, interpolation=cv2.INTER_LINEAR)
    output = source.copy()
    output[mask] = overlay[mask]
    return output
