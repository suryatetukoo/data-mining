
# Tugas Preprocessing Data Mining
# Nama: Surya Tetuko Budi Atmaja
# NIM: A11.2023.14941

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("Tugas Preprocessing Data Mining")

# 1. Load data
print("1. Load data...")
df = pd.read_csv('diabetes_binary_5050split_health_indicators_BRFSS2015.csv')
print("Data berhasil dibaca")
print("Jumlah data:", len(df))

# 2. Cek data awal
print("\n2. Cek data awal")
print("5 data pertama:")
print(df.head())

print("\nInfo data:")
print(df.info())

# 3. Cek kualitas data
print("\n3. Cek kualitas data")
print("Data kosong:")
print(df.isnull().sum())

print("Data duplikat:", df.duplicated().sum())

# 4. Analisis target
print("\n4. Analisis target variable")
print("Distribusi Diabetes_binary:")
print(df['Diabetes_binary'].value_counts())

# 5. Seleksi fitur
print("\n5. Seleksi fitur")
kolom_dipilih = ['HighBP', 'HighChol', 'BMI', 'Age', 'GenHlth']
print("Kolom yang dipilih:", kolom_dipilih)

X = df[kolom_dipilih]
y = df['Diabetes_binary']

print("Shape X:", X.shape)
print("Shape y:", y.shape)

# 6. Normalisasi data
print("\n6. Normalisasi data numerik")
print("Sebelum normalisasi - BMI:")
print("Min:", X['BMI'].min(), "Max:", X['BMI'].max(), "Mean:", X['BMI'].mean())

scaler = StandardScaler()
X_scaled = X.copy()

kolom_numerik = ['BMI', 'Age', 'GenHlth']
for kolom in kolom_numerik:
    if kolom in X.columns:
        X_scaled[[kolom]] = scaler.fit_transform(X[[kolom]])

print("Setelah normalisasi - BMI:")
print("Min:", X_scaled['BMI'].min(), "Max:", X_scaled['BMI'].max(), "Mean:", X_scaled['BMI'].mean())

# 7. Split data
print("\n7. Split data training dan testing")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=0.2, 
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# 8. Simpan hasil
print("\n8. Simpan hasil preprocessing")
data_hasil = pd.concat([X_scaled, y], axis=1)
data_hasil.to_csv('data_hasil_preprocessing.csv', index=False)

X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print("File berhasil disimpan:")
print("- data_hasil_preprocessing.csv")
print("- X_train.csv, X_test.csv")
print("- y_train.csv, y_test.csv")

print("\nPreprocessing selesai!")
