import cv2
import numpy as np
import tensorflow as tf
from model import create_rating_model

def preprocess_image(frame):
    # Resize to ResNet50 input size
    img = cv2.resize(frame, (224, 224))
    # Convert BGR (OpenCV) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Expand dims to create batch of size 1
    img = np.expand_dims(img, axis=0)
    # Preprocess input suitable for ResNet50 (scaling usually provided by keras utility)
    img = tf.keras.applications.resnet50.preprocess_input(img)
    return img

def main():
    # 1. Load the architecture
    print("Loading model...")
    model = create_rating_model()
    
    # NOTE: The model currently has random weights in the top layers. 
    # To get meaningful ratings, you would need to train this model on a dataset 
    # of faces with associated scores (e.g., SCUT-FBP5500 dataset).
    # model.load_weights('path_to_your_trained_weights.h5') 

    # 2. Setup Webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Load a simple face detector to crop faces (Optional but recommended)
    # This helps the model focus on the face rather than the background
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print("Starting webcam loop. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Create a copy for display
        display_frame = frame.copy()
        
        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            for (x, y, w, h) in faces:
                # Crop the face
                face_img = frame[y:y+h, x:x+w]
                
                # Preprocess
                processed_img = preprocess_image(face_img)
                
                # Predict
                score = model.predict(processed_img, verbose=0)
                rating = score[0][0]
                
                # Draw box and score
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Setup labelling
                label = f"Score: {rating:.2f}"
                cv2.putText(display_frame, label, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            # If no face detected, run on the whole frame or center?
            # Running on whole frame is often noisy for ResNet trained on centered objects.
            cv2.putText(display_frame, "No face detected", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Show the frame
        cv2.imshow('Face Rating', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
