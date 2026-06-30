import cv2
import numpy as np
from PIL import Image
import random

def analyze_image(image_path):
    # Load the image
    img = cv2.imread(image_path)

    # Basic pixel-level analysis
    variance = np.var(img)
    mean_brightness = np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    # Simple random score logic (for mini demo)
    authenticity_score = 60 + random.randint(-20, 20)

    verdict = "Authentic ✅" if authenticity_score > 50 else "Manipulated ❌"
    return authenticity_score, verdict, variance, mean_brightness
