from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

app = FastAPI()

# Загружаем модель и скейлер
model = joblib.load('modelka.pkl')
scaler = joblib.load('scalerka.pkl')


# Схема для входных данных
class BankPredictSchema(BaseModel):
    person_age: int
    person_gender: str
    person_education: str
    person_income: int
    person_exp: int
    person_home_ownership: str
    loan_amnt: int
    loan_intent: str
    loan_int_rate: int
    loan_percent_income: int
    credit_score: int
    previous_loan_defaults_on_file: str
    cb_person_cred_hist_length: int


@app.post("/predict/")
async def predict(bank: BankPredictSchema):
    data = bank.dict()

    # One-hot кодирование категориальных переменных
    gender = 1 if data.pop("person_gender") == "male" else 0

    education = data.pop("person_education")
    education_onehot = [
        1 if education == "Bachelor" else 0,
        1 if education == "Doctorate" else 0,
        1 if education == "High School" else 0,
        1 if education == "Master" else 0,
    ]

    home = data.pop("person_home_ownership")
    home_onehot = [
        1 if home == "OTHER" else 0,
        1 if home == "OWN" else 0,
        1 if home == "RENT" else 0,
    ]

    intent = data.pop("loan_intent")
    intent_onehot = [
        1 if intent == "EDUCATION" else 0,
        1 if intent == "HOMEIMPROVEMENT" else 0,
        1 if intent == "MEDICAL" else 0,
        1 if intent == "PERSONAL" else 0,
        1 if intent == "VENTURE" else 0,
    ]

    previous_loan = 1 if data.pop("previous_loan_defaults_on_file") == "Yes" else 0

    # Составляем массив для модели в правильном порядке
    features = list(data.values()) + [gender] + education_onehot + home_onehot + intent_onehot + [previous_loan]

    # Скейлим
    scaled_data = scaler.transform([features])

    # Предсказываем
    pred = float(model.predict(scaled_data)[0])

    return {"predict": round(pred, 2)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
