import pickle
import re
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

app = FastAPI(title="Hate Speech Detection")

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

binary_model = pickle.load(open("hs_binary_model.pkl", "rb"))
multi_model = pickle.load(open("hs_multilabel_model.pkl", "rb"))

label_cols = [
    "Race",
    "Religion",
    "Gender",
    "Physical",
    "Group",
    "Individual"
]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.get("/klasifikasi", response_class=HTMLResponse)
def klasifikasi(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )

class TextRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(req: TextRequest):
    text = clean_text(req.text)

    is_hate = binary_model.predict([text])[0]

    if is_hate == 0:
        return {
            "label": "Non-Hate",
            "types": []
        }

    preds = multi_model.predict([text])[0]
    types = [label_cols[i] for i, v in enumerate(preds) if v == 1]

    return {
        "label": "Hate Speech",
        "types": types
    }