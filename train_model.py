import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# 1. Load Data
file_name = 'dataset.csv' 
df = pd.read_csv(file_name)
df['is_covid'] = df['tahun'].apply(lambda x: 1 if x in [2020, 2021] else 0)

# Fungsi untuk Melatih AI secara Terpisah
def latih_ai_khusus(df_subset, nama_model):
    X = df_subset[['tahun', 'nama_kabupaten_kota', 'is_covid']]
    y = df_subset['jumlah_pengunjung'].values

    scaler_y = MinMaxScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), ['tahun', 'is_covid']),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['nama_kabupaten_kota'])
    ])

    X_processed = preprocessor.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y_scaled, test_size=0.1, random_state=42)

    model = Sequential([
        Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1, activation='linear')
    ])

    model.compile(optimizer=Adam(learning_rate=0.002), loss='mse')
    model.fit(X_train, y_train, epochs=500, batch_size=4, verbose=0)

    y_all_pred_scaled = model.predict(X_processed)
    y_all_pred = scaler_y.inverse_transform(y_all_pred_scaled).flatten()
    y_all_pred = np.maximum(0, y_all_pred)

    # Menghitung MAE asli (dalam bentuk Orang)
    mae_absolut = mean_absolute_error(y, y_all_pred)
    
    # --- LOGIKA BARU: Mengubah MAE Orang menjadi Persentase (NMAE) ---
    # MAE dibagi (Max Pengunjung - Min Pengunjung) dikali 100
    nmae_persen = (mae_absolut / (np.max(y) - np.min(y))) * 100 
    
    mape = mean_absolute_percentage_error(y + 1, y_all_pred + 1) * 100
    r2_all = r2_score(y, y_all_pred)

    # Simpan Model dan Alat-alatnya
    model.save(f'{nama_model}.keras')
    with open(f'prep_{nama_model}.pkl', 'wb') as f: pickle.dump(preprocessor, f)
    with open(f'scaler_{nama_model}.pkl', 'wb') as f: pickle.dump(scaler_y, f)

    return nmae_persen, mape, r2_all

print("Sedang melatih AI Nusantara (Lokal)... Mohon tunggu sebentar.")
nmae_nus, mape_nus, r2_nus = latih_ai_khusus(df[df['jenis_wisatawan'] == 'NUSANTARA'], 'ai_nusantara')

print("Sedang melatih AI Mancanegara (Asing)... Mohon tunggu sebentar.")
nmae_man, mape_man, r2_man = latih_ai_khusus(df[df['jenis_wisatawan'] == 'MANCANEGARA'], 'ai_mancanegara')

# Cetak Laporan Sempurna (Hanya Menampilkan Persentase & R2)
print("\n" + "="*40)
print("EVALUASI FINAL AI NUSANTARA")
print(f"MAE (Persentase) : {nmae_nus:.2f}%")
print(f"MAPE             : {mape_nus:.2f}%")
print(f"R-squared (R2)   : {r2_nus:.4f}")

print("\n" + "="*40)
print("EVALUASI FINAL AI MANCANEGARA")
print(f"MAE (Persentase) : {nmae_man:.2f}%")
print(f"MAPE             : {mape_man:.2f}%")
print(f"R-squared (R2)   : {r2_man:.4f}")
print("="*40)

with open('daftar_kota_wisata.pkl', 'wb') as f:
    pickle.dump(df['nama_kabupaten_kota'].unique().tolist(), f)

print("SUKSES!")