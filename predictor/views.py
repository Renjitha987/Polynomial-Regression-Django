import os
import pickle
import numpy as np
from django.shortcuts import render
from django.conf import settings

# Load model
model_path = os.path.join(settings.BASE_DIR, "logistic_project", "performance_model.pkl")

model = pickle.load(open(model_path, "rb"))

def home(request):
    return render(request, "index.html")


def predict(request):

    if request.method == "POST":

        usage = float(request.POST["usage"])

        features = np.array([[usage]])

        prediction = model.predict(features)

        if prediction[0] == 1:
            result = "Yes"
        else:
            result = "No"

        return render(request, "index.html", {"prediction": result})

    return render(request, "index.html")