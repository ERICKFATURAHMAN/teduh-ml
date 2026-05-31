import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 🌟 IMPORT BARU BUAT SMOTE 🌟
from imblearn.over_sampling import SMOTE 

# 1. LOAD DATASET CSV
print("🔄 Membaca file Kuesioner_ISPM.csv...")
df = pd.read_csv('Kuesioner_ISPM.csv')

# 2. MANIPULASI KOLOM
all_columns = [
    'timestamp', 'semester', 'task_load', 'material_difficulty', 'deadline_proximity',
    'group_coordination', 'organization_burden', 'time_management', 'ukt_burden',
    'health_disruption', 'commute_exhaustion', 'lack_of_metime', 'family_expectation',
    'future_anxiety', 'work_burden', 'expected_features', 'notification_preference'
]
df.columns = all_columns

# 3. SELEKSI FITUR 
features = [
    'task_load', 'material_difficulty', 'deadline_proximity', 'group_coordination',
    'organization_burden', 'time_management', 'ukt_burden', 'health_disruption',
    'commute_exhaustion', 'lack_of_metime', 'family_expectation', 'future_anxiety', 'work_burden'
]

X = df[features]

# 4. LOGIKA KUSTOM UNTUK MENENTUKAN TARGET LABEL (Y)
total_skor = X.sum(axis=1)

def tentukan_label(skor):
    if skor <= 26:
        return 'Aman'
    elif skor <= 39:
        return 'Stres Ringan'
    elif skor <= 52:
        return 'Stres Sedang'
    else:
        return 'Stres Berat'

df['target_stress'] = total_skor.apply(tentukan_label)
y = df['target_stress']

# 5. SPLIT DATA (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🔥 5.5. JURUS PRO: SMOTE (Data Augmentation) 🔥
print("\n🪄 Menerapkan SMOTE untuk menyeimbangkan ketimpangan data...")
# k_neighbors=3 dipake supaya ngga error karena data "Stres Berat" & "Aman" jumlahnya sangat kecil
smote = SMOTE(k_neighbors=3, random_state=42)

# PERATURAN BESI: SMOTE HANYA BOLEH DIPAKAI DI DATA TRAINING!
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\n📊 Distribusi SEBELUM SMOTE (Ketimpangan Kelas):")
print(y_train.value_counts())
print("\n📈 Distribusi SESUDAH SMOTE (Data Fiktif Berhasil Diciptakan & Seimbang):")
print(y_train_smote.value_counts())

# 6. TRAINING MODEL (Pake Random Forest Classifier)
print("\n🧠 Menjalankan proses training dengan data yang sudah seimbang...")
# Karena udah pake SMOTE, kita kaga perlu class_weight lagi!
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_smote, y_train_smote)

# 7. CEK AKURASI
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
print(f"✅ Training Selesai! Tingkat Akurasi Model Baru: {akurasi * 100:.2f}%")
print("\n📊 LAPORAN EVALUASI DETAIL (Classification Report):")
print(classification_report(y_test, y_pred))

# 8. EXPORT MODEL
joblib.dump(model, 'model_stress_rf.pkl')
print("💾 File 'model_stress_rf.pkl' (Versi SMOTE) berhasil disimpan!")