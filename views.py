import os
import uuid
from django.shortcuts import render
from django.conf import settings
from .face_eyes import predict_image  # your face recognition function

def home(request):
    prediction = None
    confidence = None

    if request.method == "POST" and request.FILES.get("image"):
        print("POST received")
        if "image" in request.FILES:
            print("Image found in request.FILES")
            image = request.FILES["image"]
            print(f"Uploaded file name: {image.name}")
        else:
            print("No image found in request.FILES")

        # Save file with unique name to avoid overwrite
        ext = os.path.splitext(image.name)[1]
        unique_name = f"{uuid.uuid4().hex}{ext}"
        file_path = os.path.join(settings.MEDIA_ROOT, unique_name)

        with open(file_path, "wb+") as f:
            for chunk in image.chunks():
                f.write(chunk)

        try:
            # Make sure predict_image returns (name, confidence)
            prediction, confidence = predict_image(file_path)
            print(f"Prediction: {prediction}, Confidence: {confidence}")
        except Exception as e:
            print(f"Prediction error: {e}")
            prediction = None
            confidence = None
            # Optionally pass error message to template or log it

        # Clean up uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)

    return render(request, "detector/index.html", {
        "prediction": prediction,
        "confidence": confidence,
    })
