# fastapi_serving/app.py

from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
import pandas as pd
from fastapi_serving.logger import log_prediction
from fastapi_serving.predictor import Predictor
from fastapi_serving.schemas import PredictionRequest, PredictionResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- ARRANQUE: se ejecuta UNA vez al iniciar el servidor ---
    predictor = Predictor()
    predictor.start_polling(interval=60)
    app.state.predictor = predictor  # Carga el modelo desde MLflow
    print('API iniciada. Modelo listo.')
    yield
    # --- APAGADO: se ejecuta al detener el servidor ---
    print('API apagada.')

app = FastAPI(title='Churn Prediction API', lifespan=lifespan)

@app.post('/predict', response_model=PredictionResponse)
async def predict(request: Request, body: PredictionRequest):
    df = pd.DataFrame([body.model_dump()])
    prediction = request.app.state.predictor.predict(df)
    
    log_prediction(
        timestamp=pd.Timestamp.now(),
        input_data=body.model_dump(),
        prediction=prediction[0],
        model_version=request.app.state.predictor.model_uri
    )
    
    return PredictionResponse(prediction=prediction[0])

@app.get('/health')
async def health(request: Request):
    return {'status': 'ok', 'model_loaded': request.app.state.predictor.model is not None}

@app.get('/model-info')
async def model_info(request: Request):
    return {
        'model_uri': request.app.state.predictor.model_uri,
        'app_version': '0.1.0'
    }