import os
import pickle
import numpy as np
from django.shortcuts import render
from django.conf import settings

model_path = os.path.join(settings.BASE_DIR, "logistic_project", "poly_model.pkl")
poly_path = os.path.join(settings.BASE_DIR, "logistic_project", "poly_transform.pkl")

model = pickle.load(open(model_path, "rb"))
poly = pickle.load(open(poly_path, "rb"))

def home(request):
    return render(request, "index.html")

def predict(request):

    if request.method == "POST":

        usage = float(request.POST["usage"])

        features = np.array([[usage]])

        features_poly = poly.transform(features)

        prediction = model.predict(features_poly)

        return render(request, "index.html", {"prediction": round(prediction[0],2)})

    return render(request, "index.html")