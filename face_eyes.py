import cv2
import numpy as np
import pywt
import os
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def w2d(img, mode='haar', level=1):
    imArray = img
    imArray = cv2.cvtColor(imArray, cv2.COLOR_RGB2GRAY)
    imArray = np.float32(imArray)
    imArray /= 255
    coeffs = pywt.wavedec2(imArray, mode, level=level)
    coeffs_H = list(coeffs)
    coeffs_H[0] *= 0
    imArray_H = pywt.waverec2(coeffs_H, mode)
    imArray_H *= 255
    imArray_H = np.uint8(imArray_H)
    return imArray_H

# =========================
# Train the model ONCE
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "dataset")  # Adjust your dataset path

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
model = None
class_dict = {}

def train_model():
    global model, class_dict
    X = []
    y = []
    class_id = 0

    for cname in os.listdir(dataset_path):
        class_dict[class_id] = cname
        subject_dir = os.path.join(dataset_path, cname)

        for img_name in os.listdir(subject_dir):
            img_path = os.path.join(subject_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y0, w, h) in faces:
                roi_color = img[y0:y0+h, x:x+w]
                scalled_raw_img = cv2.resize(roi_color, (32, 32))
                img_har = w2d(roi_color, 'db1', 5)
                scalled_img_har = cv2.resize(img_har, (32, 32))
                combined_img = np.vstack((scalled_raw_img.reshape(32*32*3,1), scalled_img_har.reshape(32*32,1)))
                X.append(combined_img)
                y.append(class_id)

        class_id += 1

    X = np.array(X).reshape(len(X), -1)
    y = np.array(y)

    # Train SVM pipeline
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', C=10, probability=True))
    ])
    pipeline.fit(X_train, y_train)
    model = pipeline
    print("✅ Model trained successfully with accuracy:", pipeline.score(X_test, y_test))

def predict_image(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return "No face detected"
    for (x, y, w, h) in faces:
        roi_color = img[y:y+h, x:x+w]
        scalled_raw_img = cv2.resize(roi_color, (32, 32))
        img_har = w2d(roi_color, 'db1', 5)
        scalled_img_har = cv2.resize(img_har, (32, 32))
        combined_img = np.vstack((scalled_raw_img.reshape(32*32*3,1), scalled_img_har.reshape(32*32,1)))
        combined_img = combined_img.reshape(1, -1)
        prediction = model.predict(combined_img)[0]
        confidence = None
        threshold = 50 
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(combined_img)
            confidence = np.max(proba) * 100  # percentage confidence

        if confidence < threshold:
            return "Unknown Politician", confidence
        else:
            return class_dict[prediction], confidence
train_model()
