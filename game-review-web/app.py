from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

app = Flask(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", "/app/game-review-model")
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "256"))

if not os.path.isdir(MODEL_DIR):
    raise RuntimeError(f"Model directory not found: {MODEL_DIR}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def readable_label(label_id):
    labels = model.config.id2label
    label = labels.get(label_id, labels.get(str(label_id), str(label_id)))
    return str(label).strip().upper()

@app.route("/", methods=["GET", "POST"])
def index():
    review = ""
    result = None
    confidence = None
    error = None

    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            error = "Please enter a review before classifying."
        else:
            try:
                inputs = tokenizer(
                    review, return_tensors="pt",
                    truncation=True, max_length=MAX_LENGTH, padding=True
                )
                # DistilBERT does not accept token_type_ids.
                inputs.pop("token_type_ids", None)
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = model(**inputs)
                    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

                predicted_id = int(torch.argmax(probabilities).item())
                result = readable_label(predicted_id)
                confidence = float(probabilities[predicted_id].item()) * 100

                if result.startswith("LABEL_"):
                    error = (
                        "The model config uses generic labels (LABEL_0, LABEL_1...). "
                        "We need to check its id2label mapping."
                    )
                    result = None
                    confidence = None
            except Exception as exc:
                error = f"Could not classify this review: {exc}"

    return render_template(
        "index.html", review=review, result=result,
        confidence=confidence, error=error
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
