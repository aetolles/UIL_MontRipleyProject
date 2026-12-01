#This python file uses the model from svm_model_train.ipynb to predict on images captured every 3 seconds on the bridge live stream


import cv2
import numpy as np
import joblib
import time
from PIL import Image
from skimage.feature import hog
# Load the trained model
model = joblib.load("svm_bridge_classifier.joblib")

# Live webcam stream
stream_url = "https://streamingwebcams.mtu.edu:1935/rtplive/camera011.stream/playlist.m3u8"

# Image dimensions used during training
image_size = (1080, 1080)

# Connect to webcam
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Could not connect to webcam stream.")
    exit()

print("Connected to webcam!")
print("Press Q to stop.")

last_prediction_time = 0
prediction_interval = 3

while True:

    # Read a frame from the live stream
    ret, frame = cap.read()

    if not ret:
        print("Could not read frame. Retrying...")
        time.sleep(1)
        continue

    current_time = time.time()

    # Predict every 3 seconds
    if current_time - last_prediction_time >= prediction_interval:

        # Convert OpenCV image (BGR) to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert to grayscale
        image = Image.fromarray(frame_rgb).convert("L")

        # Resize to training dimensions
        image = image.resize(image_size)

        image = np.array(image)

        # Extract HOG features
        features = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        # Reshape for prediction
        features = features.reshape(1, -1)

        # Predict bridge position
        prediction = model.predict(features)[0]

        # Display prediction
        if prediction == 1:
            label = "BRIDGE UP"
            color = (0, 255, 0)
        else:
            label = "BRIDGE DOWN"
            color = (0, 0, 255)

        print(time.strftime("%H:%M:%S"), "-", label)

        last_prediction_time = current_time

    # Display live video
    cv2.imshow("MTU Bridge Live Prediction", frame)

    # Stop when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
