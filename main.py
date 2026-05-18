import uvicorn
from fastapi import FastAPI
import joblib
from pydantic import BaseModel


dsbank_app = FastAPI(title='Dsbank Credit')

model = joblib.load('dsbank_model.pkl')
scaler = joblib.load('dsbank_scaler.pkl')

class DsbankCredit(BaseModel):
    person_age: int
    person_income: int
    person_emp_exp: int
    loan_amnt: int
    loan_int_rate: int
    credit_score: int
    person_home_ownership: str

home_labels = ['OTHER','OWN','RENT']

@dsbank_app.post('/predict',response_model=dict)
async def predict(data: DsbankCredit):
    new_data = data.dict()
    new_home_ownership = new_data.pop('person_home_ownership')
    home_1_0 = [1 if i == new_home_ownership else 0 for i in home_labels]

    features = list(new_data.values()) + home_1_0
    scaled_data = scaler.transform([features])
    y_pred = int(model.predict(scaled_data)[0])
    return {'prediction': y_pred}

if __name__ == '__main__':
    uvicorn.run(dsbank_app, host= '127.0.0.1',port=8000)
