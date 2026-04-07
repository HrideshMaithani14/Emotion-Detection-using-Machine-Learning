import cv2
from keras.models import model_from_json
import numpy as np
import os

print("Initializing Real-Time Emotion Detector...")

# 1. Load the Model Architecture
try:
    with open('emotiondetection.json', 'r') as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json)
    print("Model architecture loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR: Could not load emotiondetection.json. Make sure the file is in this folder. Details: {e}")
    exit()

# 2. Load the Model Weights
try:
    model.load_weights('Emotiondetection.h5')
    print("Model weights loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR: Could not load Emotiondetection.h5. Make sure the file is in this folder. Details: {e}")
    exit()

# 3. Load the Haar Cascade for Face Detection (Using the robust OS path method)
try:
    haar_file = os.path.join(os.path.dirname(cv2.__file__), 'data', 'haarcascade_frontalface_default.xml')
    face_cascade = cv2.CascadeClassifier(haar_file)
    if face_cascade.empty():
        print("Failed to load cascade from:", haar_file)
        exit()
    print("Face detection logic loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR: Could not load the Haar Cascade. Details: {e}")
    exit()

# 4. Define the Feature Extractor
def feature_extractor(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

# 5. Initialize the Webcam
camera_index = 1 
webcam = cv2.VideoCapture(camera_index)

labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

print(f"Connecting to webcam (Index {camera_index})...")
print("Press the 'Esc' key while on the video window to close the program.")

# 6. The Real-Time Processing Loop
while True:
    success, im = webcam.read()
    
    # Safety Check: Did the webcam return an image?
    if not success:
        print("CRITICAL ERROR: Python cannot access the webcam! It is blocked by another app or Windows Privacy Settings.")
        break

    # Convert to grayscale to speed up face detection
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (p, q, r, s) in faces:
        # Crop the face from the grayscale image
        image = gray[q:q+s, p:p+r]
        
        # Draw a blue rectangle around the face on the color image
        cv2.rectangle(im, (p, q), (p+r, q+s), (255, 0, 0), 2)
        
        # Resize to 48x48 as required by the model
        image = cv2.resize(image, (48, 48))
        img = feature_extractor(image)
        
        # Predict the emotion (Optimized for real-time CPU execution)
        pred = model(img, training=False) 
        predict_labels = labels[np.argmax(pred.numpy())]
        
        # Write the emotion text above the face
        cv2.putText(im, '% s' % (predict_labels), (p-10, q-10), cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, (0, 0, 255))
        
    # Show the final image
    cv2.imshow('Real-Time Emotion Detection', im)
    
    # Wait 1 millisecond for key presses. If 'Esc' (27) is pressed, exit.
    if cv2.waitKey(2) & 0xFF == 27:
        print("Esc pressed. Closing camera...")
        break

# 7. Clean up hardware resources properly
webcam.release()
cv2.destroyAllWindows()
print("Program terminated safely.")