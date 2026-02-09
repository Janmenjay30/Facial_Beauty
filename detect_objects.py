import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
from model import create_classification_model
import time

def preprocess_frame(frame):
    # Resize to ResNet50 input size (224, 224)
    img = cv2.resize(frame, (224, 224))
    # Convert BGR (OpenCV) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Expand dims to create batch of size 1
    img = np.expand_dims(img, axis=0)
    # Preprocess input (scaling/normalization)
    img = preprocess_input(img)
    return img

def main():
    # 1. Load the classification model
    print("Loading object classification model (ResNet50)...")
    model = create_classification_model()
    
    # 2. Setup Webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam loop. Press 'q' to quit.")
    
    # Variables for framerate control
    prev_frame_time = 0
    new_frame_time = 0
    
    current_prediction = "Waiting..."
    confidence = 0.0

    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Calculate FPS
        new_frame_time = time.time()
        fps = 1/(new_frame_time-prev_frame_time)
        prev_frame_time = new_frame_time

        # Run prediction every 5 frames to keep the UI smooth
        if frame_count % 5 == 0:
            # Preprocess
            processed_img = preprocess_frame(frame)
            
            # Predict
            preds = model.predict(processed_img, verbose=0)
            
            # Decode predictions (Top 1)
            # decode_predictions returns a list of lists of tuples (class_id, class_name, score)
            decoded = decode_predictions(preds, top=1)[0][0]
            current_prediction = decoded[1]
            confidence = decoded[2] * 100

        frame_count += 1
        
        # Display Results
        display_frame = frame.copy()
        
        # Draw a semi-transparent overlay at the bottom
        h, w, _ = display_frame.shape
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, h-60), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)

        # Text format
        label = f"Object: {current_prediction} ({confidence:.1f}%)"
        cv2.putText(display_frame, label, (20, h-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Show FPS in corner
        cv2.putText(display_frame, f"FPS: {int(fps)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show the frame
        cv2.imshow('Object Detection (ResNet50)', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
