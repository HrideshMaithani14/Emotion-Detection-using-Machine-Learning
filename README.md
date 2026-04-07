# Emotion Detection using Convolutional Neural Networks (CNN)

This project implements a Deep Learning model to identify human emotions from facial expressions in real-time. Built with **TensorFlow** and **OpenCV**, it classifies faces into categories such as Happy, Sad, Angry, Surprised, Neutral, and Fear.

## 🚀 Project Overview
Emotion detection is a critical component in Human-Computer Interaction (HCI). This repository features a custom CNN architecture optimized for the **FER2013 dataset**, capable of processing both static images and live video feeds via webcam.

## 🧠 Model Architecture
The model utilizes a sequential CNN design to extract spatial features from $48 \times 48$ grayscale images:
* **Convolutional Layers:** To detect edges, textures, and facial landmarks.
* **Batch Normalization:** To accelerate training and provide regularization.
* **Max Pooling:** To reduce spatial dimensions and computational load.
* **Dropout ($0.5$):** To prevent overfitting by randomly deactivating neurons during training.
* **Softmax Output:** To provide probability scores for each emotion class.

The loss function is calculated using **Categorical Cross-Entropy**:
$$L = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)$$

## 🛠️ Tech Stack
* **Language:** Python
* **Deep Learning:** TensorFlow, Keras
* **Computer Vision:** OpenCV
* **Data Analysis:** NumPy, Pandas
* **Visualization:** Matplotlib, Seaborn

## 📂 Repository Structure
* `expression_cnn.ipynb`: The main notebook containing data preprocessing, model training, and evaluation.
* `model.h5`: The serialized pre-trained model (if uploaded).
* `haarcascade_frontalface_default.xml`: OpenCV's face detection weights.
* `test_images/`: Sample images for inference testing.

## 📈 Performance
The model achieves high precision on distinct emotions like **Happy** and **Surprised**.
* **Training Accuracy:** ~XX% (Fill this based on your notebook result)
* **Validation Accuracy:** ~XX% 

## 💻 How to Run
1. **Clone the repo:**
   ```bash
   git clone [https://github.com/HrideshMaithani14/Emotion-Detection-using-Machine-Learning.git](https://github.com/HrideshMaithani14/Emotion-Detection-using-Machine-Learning.git)
Install dependencies:

Bash
pip install tensorflow opencv-python numpy matplotlib
Run Inference:
Open the Jupyter Notebook or run the detection script to start the webcam feed.

👤 Author
Hridesh Maithani BCA Student | Aspiring Data Scientist GitHub | LinkedIn


---

### How to add this to your GitHub:
1. Create a new file in your local folder called `README.md`.
2. Paste the code above into it.
3. In your terminal, run:
   ```powershell
   git add README.md
   git commit -m "Added professional README"
   git push origin main
