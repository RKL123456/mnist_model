import os
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import io
from tensorflow.keras.models import load_model
from tensorflow.image import rgb_to_grayscale

model = load_model("mnist_cnn_model.keras")
app = FastAPI()



def preprocess_image(image: Image.Image):
    image = image.convert('L') #convert to grayscale
    image = image.resize((28,28)) #Resize to 28x28
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = image_array.reshape(1,28,28,1) #reshape to match model input
    return image_array

@app.post("/predict/") #prediction endpoint
async def predict(file: UploadFile = File(...)):
    contents = await file.read() #read the file contents
    image = Image.open(io.BytesIO(contents))
    image_array = preprocess_image(image) #calls the prepocess function
    prediction = model.predict(image_array) #make predictions
    predicted_digit = int(np.argmax(prediction[0])) #get the digit
    return JSONResponse(content={"digit": predicted_digit})

@app.get("/") #root endpoint
async def root():
    return {"message": "Welcome to the MNIST image classification API. Upload an image to get predictions at /predict/"}