import os
import joblib
import pandas as pd
import json
import xgboost as xgb
import traceback
import time


from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai

app = Flask(__name__)

# ==========================================
# GEMINI AI CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR, ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = None

if GEMINI_API_KEY:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    print("Gemini AI berhasil diinisialisasi!")
else:
    print("GEMINI_API_KEY tidak ditemukan!")

# ==========================================
# LOAD MACHINE LEARNING MODELS
# ==========================================

MODEL_DIR = os.path.join(BASE_DIR, "model")

models = {
    "KNN": joblib.load(os.path.join(MODEL_DIR, "knn.pkl")),

    "Decision Tree": joblib.load(
        os.path.join(MODEL_DIR, "decision_tree.pkl")
    ),

    "Random Forest": joblib.load(
        os.path.join(MODEL_DIR, "random_forest.pkl")
    )
}

# ==========================================
# LOAD XGBOOST MODEL
# ==========================================

XGBOOST_DIR = os.path.join(BASE_DIR, "xgboost_model")

xgb_preprocessor = joblib.load(
    os.path.join(XGBOOST_DIR, "xgb_preprocessor.pkl")
)

xgb_model = xgb.XGBClassifier()

xgb_model.load_model(
    os.path.join(XGBOOST_DIR, "xgb_model.json")
)

models["XGBoost"] = xgb_model

print("XGBoost berhasil dimuat!")
print("Model berhasil dimuat:", list(models.keys()))


# Membaca hasil evaluasi model
EVALUATION_FILE = os.path.join(BASE_DIR, "model_evaluation.json")

try:
    with open(EVALUATION_FILE, "r") as file:
        evaluation_data = json.load(file)

    print("Data evaluasi berhasil dimuat!")

except FileNotFoundError:
    evaluation_data = {}
    print("File evaluasi belum ditemukan.")

# Memilih 4 model untuk ditampilkan
selected_models = [
    "Decision Tree",
    "KNN",
    "Random Forest",
    "XGBoost"
]

evaluation_data = {
    name: evaluation_data[name]
    for name in selected_models
    if name in evaluation_data
}


# ==========================================
# CONFUSION MATRIX DATA
# ==========================================

confusion_matrices = {
    "KNN": {
        "tn": 789,
        "fp": 183,
        "fn": 27,
        "tp": 23
    },

    "Decision Tree": {
        "tn": 717,
        "fp": 255,
        "fn": 10,
        "tp": 40
    },

    "Random Forest": {
        "tn": 867,
        "fp": 105,
        "fn": 33,
        "tp": 17
    },

    "XGBoost": {
        "tn": 786,
        "fp": 186,
        "fn": 16,
        "tp": 34
    }
}


# ==========================================
# METRICS PER CLASS
# ==========================================

class_metrics = {}

for model_name, cm in confusion_matrices.items():

    tn = cm["tn"]
    fp = cm["fp"]
    fn = cm["fn"]
    tp = cm["tp"]

    # Menghitung metrik kelas Non-Stroke
    precision_0 = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_0 = tn / (tn + fp) if (tn + fp) > 0 else 0

    f1_0 = (
        2 * precision_0 * recall_0 / (precision_0 + recall_0)
        if (precision_0 + recall_0) > 0 else 0
    )

    # Menghitung metrik kelas Stroke
    precision_1 = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_1 = tp / (tp + fn) if (tp + fn) > 0 else 0

    f1_1 = (
        2 * precision_1 * recall_1 / (precision_1 + recall_1)
        if (precision_1 + recall_1) > 0 else 0
    )

    class_metrics[model_name] = {
        "Non-Stroke": {
            "precision": precision_0,
            "recall": recall_0,
            "f1_score": f1_0,
            "support": tn + fp
        },
        "Stroke": {
            "precision": precision_1,
            "recall": recall_1,
            "f1_score": f1_1,
            "support": fn + tp
        }
    }



# Membaca distribusi dataset
DISTRIBUTION_FILE = os.path.join(
    BASE_DIR, "dataset_distribution.json"
)

try:
    with open(DISTRIBUTION_FILE, "r") as file:
        dataset_distribution = json.load(file)

    print("Distribusi dataset berhasil dimuat!")

except FileNotFoundError:
    dataset_distribution = {}
    print("File distribusi dataset belum ditemukan.")

# ==========================================
# LOAD ORIGINAL STROKE DATASET
# ==========================================

DATASET_FILE = os.path.join(
    BASE_DIR,
    "healthcare-dataset-stroke-data.csv"
)

try:
    dataset_df = pd.read_csv(DATASET_FILE)

    # Total data dan atribut
    total_records = len(dataset_df)
    total_attributes = len(dataset_df.columns)

    # Menghitung distribusi kelas
    stroke_counts = dataset_df["stroke"].value_counts()

    non_stroke_count = int(stroke_counts.get(0, 0))
    stroke_count = int(stroke_counts.get(1, 0))

    # Mengambil 10 baris pertama untuk preview
    dataset_preview = (
        dataset_df.head(10)
        .fillna("")
        .to_dict(orient="records")
    )

    dataset_columns = dataset_df.columns.tolist()

    print("Dataset asli berhasil dimuat!")
    print("Total records:", total_records)
    print("Total attributes:", total_attributes)

except FileNotFoundError:
    dataset_df = pd.DataFrame()
    total_records = 0
    total_attributes = 0
    non_stroke_count = 0
    stroke_count = 0
    dataset_preview = []
    dataset_columns = []

    print("File dataset tidak ditemukan!")


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/")
def index():

      # Mencari model dengan Accuracy tertinggi
    best_model_name = None
    best_metrics = {}

    if evaluation_data:
        best_model_name = max(
            evaluation_data,
            key=lambda name: evaluation_data[name]["accuracy"]
        )

        best_metrics = evaluation_data[best_model_name]

    return render_template(
        "index.html",
        evaluation_data=evaluation_data,
        best_model_name=best_model_name,
        best_metrics=best_metrics,
        dataset_distribution=dataset_distribution
    )

# ==========================================
# LOAD FEATURE IMPORTANCE
# ==========================================

FEATURE_IMPORTANCE_PATH = os.path.join(
    XGBOOST_DIR,
    "feature_importance.json"
)

with open(FEATURE_IMPORTANCE_PATH, "r") as file:
    feature_importance = json.load(file)


# ==========================================
# PREDICTION
# ==========================================

@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    if request.method == "POST":

        try:
            # Mengambil model yang dipilih
            model_name = request.form.get("model_name")

            if model_name not in models:
                return "Model tidak valid!", 400

            # Mengambil data dari form
            input_data = {
                "gender": request.form.get("gender"),
                "age": float(request.form.get("age")),
                "hypertension": int(request.form.get("hypertension")),
                "heart_disease": int(request.form.get("heart_disease")),
                "ever_married": request.form.get("ever_married"),
                "work_type": request.form.get("work_type"),
                "Residence_type": request.form.get("Residence_type"),
                "avg_glucose_level": float(request.form.get("avg_glucose_level")),
                "bmi": float(request.form.get("bmi")),
                "smoking_status": request.form.get("smoking_status")
            }

            # Mengubah input menjadi DataFrame
            input_df = pd.DataFrame([input_data])

           # Menjalankan prediksi
            selected_model = models[model_name]

            if model_name == "XGBoost":

                # Melakukan preprocessing data
                processed_data = xgb_preprocessor.transform(input_df)

                # Melakukan prediksi menggunakan XGBoost
                prediction_result = selected_model.predict(processed_data)[0]

            else:

                # Prediksi untuk model lainnya
                prediction_result = selected_model.predict(input_df)[0]

            # Menyiapkan hasil prediksi
            result = {
                "model_name": model_name,
                "prediction": int(prediction_result)
            }

            return render_template(
                "result.html",
                result=result,
                input_data=input_data
            )

        except (ValueError, TypeError):
            return "Input tidak valid. Periksa kembali data yang dimasukkan.", 400

    return render_template("prediction.html")



# ==========================================
# STROKECARE SMART ASSISTANT
# ==========================================

def get_chatbot_response(message):

    message = message.lower().strip()

    # 1. Kondisi yang membutuhkan bantuan medis segera
    emergency_keywords = [
        "wajah mencong",
        "mulut mencong",
        "bicara pelo",
        "tiba-tiba sulit bicara",
        "tiba tiba sulit bicara",
        "tiba-tiba lumpuh",
        "tiba tiba lumpuh",
        "tiba-tiba lemah sebelah",
        "tiba tiba lemah sebelah"
    ]

    if any(keyword in message for keyword in emergency_keywords):
        return (
            "Gejala seperti wajah mencong, gangguan bicara mendadak, "
            "atau kelemahan mendadak pada satu sisi tubuh dapat menjadi "
            "tanda stroke. Segera cari pertolongan medis darurat atau "
            "bawa orang tersebut ke IGD. Jangan menunggu gejala membaik."
        )

    # 2. Sapaan
    if any(word in message for word in ["halo", "hai", "hello", "hi"]):
        return (
            "Halo! Selamat datang di StrokeCare. "
            "Saya Smart Assistant yang siap membantu menjelaskan "
            "informasi seputar stroke dan fitur website ini. "
            "Apa yang ingin kamu ketahui?"
        )

    # 3. Pengertian stroke
    elif "apa itu stroke" in message or "pengertian stroke" in message:
        return (
            "Stroke adalah kondisi ketika aliran darah ke bagian otak "
            "terganggu sehingga sel-sel otak tidak mendapatkan oksigen "
            "dan nutrisi yang cukup. Stroke merupakan kondisi medis "
            "serius yang membutuhkan penanganan segera."
        )

    # 4. Gejala stroke
    elif any(word in message for word in ["gejala stroke", "ciri-ciri stroke", "ciri stroke"]):
        return (
            "Beberapa tanda stroke antara lain wajah tiba-tiba tidak simetris, "
            "kelemahan mendadak pada satu sisi tubuh, dan kesulitan berbicara "
            "secara mendadak. Jika tanda tersebut muncul, segera cari "
            "pertolongan medis darurat."
        )

    # 5. Faktor risiko
    elif any(word in message for word in ["faktor risiko", "penyebab stroke", "risiko stroke"]):
        return (
            "Beberapa faktor yang berkaitan dengan risiko stroke antara lain "
            "hipertensi, penyakit jantung, diabetes, kebiasaan merokok, "
            "usia, dan faktor gaya hidup. Memiliki faktor risiko tidak "
            "berarti seseorang pasti mengalami stroke."
        )

    # 6. Pencegahan
    elif any(word in message for word in ["mencegah stroke", "pencegahan stroke", "cara mencegah"]):
        return (
            "Upaya menjaga kesehatan antara lain menerapkan pola makan "
            "seimbang, melakukan aktivitas fisik secara teratur, tidak "
            "merokok, serta memeriksakan tekanan darah dan kondisi kesehatan "
            "secara berkala. Konsultasikan kebutuhan kesehatan kepada tenaga medis."
        )

    # 7. Prediksi stroke
    elif any(word in message for word in ["prediksi", "hasil prediksi", "risiko pasien"]):
        return (
            "StrokeCare menyediakan fitur prediksi menggunakan model "
            "Machine Learning, yaitu KNN, Decision Tree, Random Forest, "
            "dan XGBoost. Hasilnya merupakan klasifikasi dari model "
            "penelitian dan bukan diagnosis medis."
        )

    # 8. Informasi algoritma
    elif any(word in message for word in ["algoritma", "model machine learning", "model ml"]):
        return (
            "StrokeCare menggunakan empat algoritma Machine Learning: "
            "K-Nearest Neighbor (KNN), Decision Tree, Random Forest, "
            "dan XGBoost. Keempat model tersebut dibandingkan berdasarkan "
            "metrik evaluasi seperti Accuracy, Precision, Recall, dan F1-Score."
        )

    # 9. Metrik evaluasi
    elif any(word in message for word in ["accuracy", "akurasi", "precision", "recall", "f1-score", "f1 score"]):
        return (
            "Accuracy mengukur proporsi prediksi yang benar. Precision "
            "mengukur ketepatan prediksi positif. Recall mengukur kemampuan "
            "model menemukan data positif. F1-Score merupakan gabungan "
            "Precision dan Recall."
        )

    # 10. Informasi dataset
    elif "dataset" in message or "data penelitian" in message:
        return (
            "Penelitian StrokeCare menggunakan dataset kesehatan yang "
            "memuat atribut seperti gender, usia, hipertensi, penyakit "
            "jantung, kadar glukosa, BMI, status merokok, dan label stroke."
        )

    # 11. Bantuan website
    elif any(word in message for word in ["cara menggunakan", "panduan", "fitur website", "cara pakai"]):
        return (
            "Kamu dapat menggunakan menu Dashboard untuk melihat ringkasan, "
            "Prediction untuk mencoba klasifikasi model, Model Evaluation "
            "untuk melihat perbandingan performa, Dataset untuk melihat "
            "data penelitian, dan About Research untuk membaca informasi penelitian."
        )

    # 12. Terima kasih
    elif any(word in message for word in ["terima kasih", "makasih", "thanks"]):
        return (
            "Sama-sama! Semoga informasi dari StrokeCare bermanfaat. "
            "Silakan tanyakan hal lain seputar stroke atau website ini."
        )

    # 13. Pertanyaan yang belum dikenali
    else:
        return (
            "Maaf, saya belum memahami pertanyaan tersebut. "
            "Kamu bisa bertanya tentang pengertian stroke, gejala, "
            "faktor risiko, pencegahan, algoritma Machine Learning, "
            "atau penggunaan website StrokeCare."
        )


# Endpoint untuk menerima pesan chatbot
@app.route("/chatbot", methods=["POST"])
def chatbot():

    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str):
        return jsonify({
            "reply": "Format pesan tidak valid."
        }), 400

    message = message.strip()

    if not message:
        return jsonify({
            "reply": "Silakan tuliskan pertanyaan terlebih dahulu."
        }), 400

    if len(message) > 1000:
        return jsonify({
            "reply": "Pesan terlalu panjang. Maksimal 1000 karakter."
        }), 400

    response = get_chatbot_response(message)

    return jsonify({
        "reply": response
    })



# ==========================================
# OTHER PAGES
# ==========================================

@app.route("/ai-studio")
def ai_studio():
    return render_template("ai_studio.html")


# ==========================================
# STROKECARE AI AGENT - GEMINI
# ==========================================

@app.route("/ai-chat", methods=["POST"])
def ai_chat():

    if gemini_client is None:
        return jsonify({
            "reply": "Gemini API belum dikonfigurasi. Periksa file .env."
        }), 500

    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str):
        return jsonify({
            "reply": "Format pesan tidak valid."
        }), 400

    message = message.strip()

    if not message:
        return jsonify({
            "reply": "Silakan tuliskan pertanyaan terlebih dahulu."
        }), 400

    if len(message) > 2000:
        return jsonify({
            "reply": "Pesan terlalu panjang. Maksimal 2000 karakter."
        }), 400

    # Menyiapkan konteks penelitian
    research_context = f"""
Kamu adalah StrokeCare AI, asisten penelitian
untuk proyek klasifikasi penyakit stroke.

Tugasmu adalah membantu pengguna memahami:
1. Dataset penelitian stroke.
2. Algoritma Machine Learning.
3. Hasil evaluasi model.
4. Feature Importance.
5. Analisis penelitian akademik.

DATASET PENELITIAN:
- Total data: {total_records}
- Total atribut: {total_attributes}
- Data Non-Stroke: {non_stroke_count}
- Data Stroke: {stroke_count}

MODEL MACHINE LEARNING:
- K-Nearest Neighbor (KNN)
- Decision Tree
- Random Forest
- XGBoost

HASIL EVALUASI MODEL:
{json.dumps(evaluation_data, indent=2)}

FEATURE IMPORTANCE:
{json.dumps(feature_importance, indent=2)}

PETUNJUK:
- Jawab menggunakan bahasa Indonesia yang mudah dipahami.
- Berikan penjelasan secara terstruktur.
- Gunakan angka evaluasi yang tersedia.
- Jangan mengarang hasil penelitian.
- Jika informasi tidak tersedia, katakan dengan jujur.
- Bantu pengguna memahami konsep Machine Learning.
- Jangan menganggap hasil prediksi sebagai diagnosis medis.
- Untuk gejala stroke yang mendadak, arahkan pengguna
  mencari pertolongan medis darurat.
- Fokus pada konteks penelitian StrokeCare.
"""

    prompt = research_context + "\n\nPertanyaan pengguna: " + message

    # Model utama dulu, lalu cadangan kalau server sibuk (503)
    model_list = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
    max_retry = 3

    try:
        reply = None

        for model_name in model_list:
            for percobaan in range(1, max_retry + 1):
                try:
                    response = gemini_client.models.generate_content(
                        model=model_name,
                        contents=prompt
                    )
                    reply = response.text
                    break  # berhasil, keluar dari loop retry

                except Exception as e:
                    if "503" in str(e) or "UNAVAILABLE" in str(e):
                        print(f"[{model_name}] sibuk, percobaan {percobaan}/{max_retry}")
                        time.sleep(2 ** percobaan)  # 2, 4, 8 detik
                    else:
                        raise  # error lain ditangani di except luar

            if reply is not None:
                break  # sudah dapat jawaban, tidak perlu model cadangan

        if reply is None:
            return jsonify({
                "reply": "Server Gemini sedang sibuk. Silakan coba lagi beberapa menit lagi."
            }), 503

        if not reply:
            reply = "Maaf, Gemini belum memberikan jawaban."

        return jsonify({"reply": reply})

    except Exception as e:
        print("\n========== GEMINI AI ERROR ==========")
        print("Jenis Error:", type(e).__name__)
        print("Pesan Error:", str(e))
        traceback.print_exc()
        print("=====================================\n")

        return jsonify({
            "reply": "Gemini mengalami kendala. Silakan periksa terminal Flask."
        }), 500

@app.route("/result")
def result():
    return render_template("result.html")


@app.route("/evaluation")
def evaluation():
    return render_template(
        "evaluation.html",
        evaluation_data=evaluation_data,
        confusion_matrices=confusion_matrices,
        feature_importance=feature_importance
    )


@app.route("/dataset")
def dataset():
    return render_template(
        "dataset.html",
        total_records=total_records,
        total_attributes=total_attributes,
        non_stroke_count=non_stroke_count,
        stroke_count=stroke_count,
        dataset_preview=dataset_preview,
        dataset_columns=dataset_columns
    )


@app.route("/about")
def about():
    return render_template(
        "about.html",
        evaluation_data=evaluation_data
    )




# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
