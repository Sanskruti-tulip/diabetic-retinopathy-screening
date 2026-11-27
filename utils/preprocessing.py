
import cv2
import numpy as np

def preprocess_retinal_image(image):
    """
    Preprocess a retinal image using the same
    CLAHE pipeline used during model training.
    """

    image = np.array(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Please upload a valid RGB retinal image.")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    mask = gray > 10

    if np.any(mask):
        coords = np.argwhere(mask)

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0) + 1

        image = image[y_min:y_max, x_min:x_max]

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced_lab = cv2.merge((l, a, b))

    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    enhanced = cv2.resize(
        enhanced,
        (224, 224)
    )

    return enhanced
