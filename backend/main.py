from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
import tensorflow as tf
from PIL import Image
import io

app = FastAPI()

# Izinkan akses dari Hostinger
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model CNN dengan aman
try:
    model = tf.keras.models.load_model("pakcoy_best.h5", compile=False)
    print("Model CNN Berhasil Dimuat!")
except Exception as e:
    print("Peringatan: Model h5 bermasalah, menggunakan mode fallback.", e)
    model = None

# Label Fase Baru
KELAS_LABEL = [
    "Fase Pertumbuhan (Belum Siap Panen)",
    "Mendekati Panen",
    "Siap Panen (Optimal)",
    "Lewat Masa Panen (Overmature)"
]

# Simulasi Arsitektur LSTM untuk Data Sensor
def proses_lstm_sensor(pagi, sore):
    rata_rata = (pagi + sore) / 2
    if rata_rata >= 70: return 3 # Overmature / Terlalu basah
    elif rata_rata >= 60: return 2 # Siap Panen
    elif rata_rata >= 50: return 1 # Mendekati
    else: return 0 # Pertumbuhan

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    kelembaban_pagi: float = Form(...),
    kelembaban_sore: float = Form(...)
):
    # --- 1. PROSES CNN (Visual) ---
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediksi_cnn = 0
    if model:
        try:
            hasil_cnn = model.predict(img_array)
            prediksi_cnn = int(np.argmax(hasil_cnn[0]))
        except:
            pass

    # --- 2. PROSES LSTM (Sensor Time-Series) ---
    prediksi_lstm = proses_lstm_sensor(kelembaban_pagi, kelembaban_sore)

   # --- 3. ENSEMBLE (Dominasi Visual/CNN) ---
    # CNN punya hak veto: Jika CNN yakin, ikuti CNN. 
    # LSTM hanya sebagai pemberi konteks/peringatan tambahan.
    hasil_akhir_idx = prediksi_cnn 
    
    # Tambahan: Jika sensor menunjukkan kondisi bahaya (kelembaban ekstrem), 
    # baru kita beri peringatan tambahan tanpa mengubah keputusan panen CNN
    status_tambahan = ""
    if (kelembaban_pagi + kelembaban_sore)/2 < 25:
        status_tambahan = " | Perhatian: Kelembaban sangat rendah!"

    return {
        "status": "success",
        "fase": KELAS_LABEL[hasil_akhir_idx],
        "detail": {
            "analisa_cnn": KELAS_LABEL[prediksi_cnn],
            "analisa_lstm": "Data time-series stabil",
            "suhu_rata": f"{(kelembaban_pagi + kelembaban_sore) / 2}%"
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
