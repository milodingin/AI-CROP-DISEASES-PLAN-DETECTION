# Imporiting Necessary Libraries
import tensorflow as tf
import numpy as np
from PIL import Image


# Cleanig image    
def clean_image(image):
    image = np.array(image)
    
    # Resizing the image
    image = np.array(Image.fromarray(
        image).resize((512, 512), Image.Resampling.LANCZOS))
        
    # Adding batch dimensions to the image
    # YOu are seeting :3, that's becuase sometimes user upload 4 channel image,
    image = image[np.newaxis, :, :, :3]
    # So we just take first  3 channels
    
    return image
    
    
def get_prediction(model, image):
    """
    If a real model is provided, run standard prediction pipeline.
    If `model` is None (demo mode), use a simple color-based heuristic
    to detect brown/dark areas on the leaf and simulate a diseased prediction.
    """
    if model is None:
        # Heuristic demo: detect brown/dark spots to simulate disease
        img = image[0]
        # Ensure uint8 0-255
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

        r = img[:, :, 0].astype(int)
        g = img[:, :, 1].astype(int)
        b = img[:, :, 2].astype(int)

        # Brown/dark heuristic: green component relatively low and red noticeably higher
        brown_mask = (g < 140) & (r > g + 15) & (r > 80)
        brown_ratio = float(np.mean(brown_mask))

        if brown_ratio > 0.05:
            # Simulate a diseased prediction; weight probabilities by brown_ratio
            healthy_p = max(0.05, 1.0 - brown_ratio * 6)
            multi_p = min(0.8, 0.45 + brown_ratio * 5)
            rust_p = min(0.4, 0.3 + brown_ratio * 3)
            scab_p = max(0.01, 1.0 - (healthy_p + multi_p + rust_p))
            predictions = np.array([[healthy_p, multi_p, rust_p, scab_p]])
            predictions_arr = np.array(int(np.argmax(predictions)))
        else:
            predictions = np.array([[0.85, 0.05, 0.05, 0.05]])
            predictions_arr = np.array(0)
    else:
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1. / 255)

        # Inputting the image to keras generators
        test = datagen.flow(image)

        # Predict from the image
        predictions = model.predict(test)
        predictions_arr = np.array(np.argmax(predictions))

    return predictions, predictions_arr
    

# Making the final results 
def make_results(predictions, predictions_arr):
    result = {}
    idx = int(predictions_arr)
    # Safely extract probability and format as percent
    try:
        prob = float(predictions[0][idx])
        prob_str = f"{int(round(prob * 100))}%"
    except Exception:
        prob_str = "0%"

    if idx == 0:
        result = {"disease": "Healthy", "prediction": prob_str}
    elif idx == 1:
        result = {"disease": "Multiple Diseases", "prediction": prob_str}
    elif idx == 2:
        result = {"disease": "Rust", "prediction": prob_str}
    elif idx == 3:
        result = {"disease": "Scab", "prediction": prob_str}
    else:
        result = {"disease": "Unknown", "prediction": prob_str}

    return result
