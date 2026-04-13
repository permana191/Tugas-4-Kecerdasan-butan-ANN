from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle

app = Flask(__name__)

# ====================================================
# 1. LOAD SISTEM DUA OTAK AI
# ====================================================

# Load AI Khusus Nusantara (Turis Lokal)
ai_nusantara = tf.keras.models.load_model('ai_nusantara.keras')
with open('prep_ai_nusantara.pkl', 'rb') as f: 
    prep_nus = pickle.load(f)
with open('scaler_ai_nusantara.pkl', 'rb') as f: 
    scaler_nus = pickle.load(f)

# Load AI Khusus Mancanegara (Turis Asing)
ai_mancanegara = tf.keras.models.load_model('ai_mancanegara.keras')
with open('prep_ai_mancanegara.pkl', 'rb') as f: 
    prep_man = pickle.load(f)
with open('scaler_ai_mancanegara.pkl', 'rb') as f: 
    scaler_man = pickle.load(f)

# Load Daftar Kota dan Dataset Utama
with open('daftar_kota_wisata.pkl', 'rb') as f:
    daftar_kota = pickle.load(f)

file_name = 'dataset.csv' 
df_asli = pd.read_csv(file_name)

# ====================================================
# 2. ROUTES
# ====================================================

@app.route('/')
def index():
    daftar_kota.sort()
    return render_template('index.html', kabupaten_list=daftar_kota)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        tahun = int(request.form['tahun'])
        kabupaten = request.form['kabupaten']
        jenis_wisatawan = request.form['jenis_wisatawan']
        
        # Fitur Deteksi Covid (Tahun 2020-2021)
        is_covid = 1 if tahun in [2020, 2021] else 0
        
        # --- PEMILIHAN MODEL BERDASARKAN INPUT ---
        if jenis_wisatawan == 'NUSANTARA':
            model = ai_nusantara
            preprocessor = prep_nus
            scaler_y = scaler_nus
        else:
            model = ai_mancanegara
            preprocessor = prep_man
            scaler_y = scaler_man
        
        # --- PROSES PREDIKSI ---
        input_df = pd.DataFrame({
            'tahun': [tahun], 
            'nama_kabupaten_kota': [kabupaten], 
            'is_covid': [is_covid]
        })
        input_processed = preprocessor.transform(input_df)
        
        pred_scaled = model.predict(input_processed)
        pred_actual = scaler_y.inverse_transform(pred_scaled)
        hasil = max(0, int(pred_actual[0][0]))
        
        # --- SABUK PENGAMAN (TREND GUARD) ---
        # Menjamin prediksi masa depan tidak anjlok secara tidak logis
        df_hist = df_asli[(df_asli['nama_kabupaten_kota'] == kabupaten) & 
                          (df_asli['jenis_wisatawan'] == jenis_wisatawan)].sort_values('tahun')
        
        hist_tahun = df_hist['tahun'].tolist()
        hist_pengunjung = df_hist['jumlah_pengunjung'].tolist()
        
        if len(hist_tahun) > 0 and tahun > max(hist_tahun):
            pengunjung_terakhir = hist_pengunjung[-1]
            # Jika AI menebak lebih rendah dari data terakhir, kita beri pertumbuhan wajar (2%-5%)
            if hasil < pengunjung_terakhir:
                pertumbuhan = np.random.uniform(0.02, 0.05)
                hasil = int(pengunjung_terakhir * (1 + pertumbuhan))
        
        # --- PERSIAPAN DATA GRAFIK ---
        if tahun not in hist_tahun:
            hist_tahun.append(tahun)
            hist_pengunjung.append(hasil)
            
        data_kombinasi = sorted(zip(hist_tahun, hist_pengunjung))
        label_grafik = [str(x[0]) for x in data_kombinasi]
        data_grafik = [x[1] for x in data_kombinasi]
        
        daftar_kota.sort()
        return render_template('index.html', 
                               hasil=hasil, 
                               tahun=tahun, 
                               kabupaten=kabupaten, 
                               jenis_wisatawan=jenis_wisatawan,
                               kabupaten_list=daftar_kota,
                               label_grafik=label_grafik,
                               data_grafik=data_grafik,
                               data_tabel=data_kombinasi)

if __name__ == '__main__':
    app.run(debug=True)