from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import google.generativeai as genai
import random
import os
from dotenv import load_dotenv

# 🔥 Panggil pelindung kunci rahasia
load_dotenv()

# 1. Inisialisasi FastAPI
app = FastAPI(title="Teduh Hybrid AI API (Load Balancing Multi-Key)")

# ==========================================
# 2. SETUP AI: JURUS MULTI API KEY (AMAN DARI GITHUB)
# ==========================================
# Narik kunci dari file .env, terus dipecah jadi list pakai koma
api_keys_str = os.getenv("GEMINI_API_KEYS", "")
DAFTAR_API_KEYS = [key.strip() for key in api_keys_str.split(',')] if api_keys_str else []

AUTO_MODEL_NAME = "gemini-2.5-flash"

try:
    stress_model = joblib.load('model_stress_rf.pkl')
    print("🧠 Model Stress 'model_stress_rf.pkl' berhasil dimuat!")
except Exception as e:
    print(f"🚨 Gagal memuat model! Error: {e}")

# ==========================================
# 3. SKEMA DATA (Pydantic Models)
# ==========================================
class StressInput(BaseModel):
    task_load: int
    material_difficulty: int
    deadline_proximity: int
    group_coordination: int
    organization_burden: int
    time_management: int
    ukt_burden: int
    health_disruption: int
    commute_exhaustion: int
    lack_of_metime: int
    family_expectation: int
    future_anxiety: int
    work_burden: int

class ChatRequest(BaseModel):
    message: str
    history: str = ""

# ==========================================
# 🔥 FUNGSI REKOMENDASI TEPAT SASARAN (ROOT CAUSE)
# ==========================================
def get_rekomendasi_dinamis(data: StressInput, level_stres: str):
    saran = []
    
    # 1. Masalah Akademik (Tugas / Materi susah / Kelompok)
    if data.task_load >= 4 or data.material_difficulty >= 4 or data.group_coordination >= 4:
        saran.append("Tugas kuliah atau materi lagi numpuk ya? Coba cicil pakai teknik Pomodoro (25 menit fokus, 5 menit istirahat) biar otak kaga ngebul.")
    
    # 2. Masalah Waktu & Deadline
    if data.deadline_proximity >= 4 or data.time_management >= 4:
        saran.append("Biar kaga keteteran dikejar deadline, coba list 3 prioritas paling mendesak yang harus kelar hari ini aja dulu.")
        
    # 3. Masalah Organisasi
    if data.organization_burden >= 4:
        saran.append("Urusan organisasi himpunan emang nyita waktu. Jangan sungkan buat delegasiin tugas ke rekan divisi lo kalau udah kewalahan.")
        
    # 4. Masalah Pekerjaan (Part-time / Freelance)
    if data.work_burden >= 4:
        saran.append("Kerja sambil kuliah itu capeknya *double*, salut buat lo! Jangan lupa kasih reward kecil (kayak jajan enak) buat diri lo sendiri ya.")
        
    # 5. Kelelahan Fisik & Kurang Me-Time
    if data.health_disruption >= 4 or data.commute_exhaustion >= 4 or data.lack_of_metime >= 4:
        saran.append("Fisik lo udah ngasih sinyal capek tuh. Malam ini usahain tutup laptop lebih awal dan istirahat beneran.")
        
    # 6. Beban Ekspektasi & Masa Depan
    if data.family_expectation >= 4 or data.future_anxiety >= 4:
        saran.append("Overthinking soal persaingan dunia kerja itu wajar. Tapi lo cuma bisa kontrol apa yang lo lakuin hari ini. One step at a time.")
    
    # 7. Masalah Keuangan (UKT)
    if data.ukt_burden >= 4:
        saran.append("Pikiran soal UKT emang bikin pusing. Kalau lagi berat banget, coba curhatin ke TeduhBot biar bebannya agak lega.")

    # Kalau ternyata dia ngisi santai semua (kaga ada yang skornya tinggi)
    if len(saran) == 0:
        if level_stres == "Aman":
            saran.append("Kondisi lo lagi aman terkendali! Pertahankan rutinitas sehat lo sekarang.")
        else:
            saran.append("Coba dengerin musik relaksasi di menu Edukasi buat nurunin tensi lo hari ini.")

    # Kalau masalahnya kebanyakan, kita acak dan ambil 3 aja biar webnya rapi
    if len(saran) > 3:
        saran = random.sample(saran, 3)
        
    return saran

# ==========================================
# 4. ENDPOINT API
# ==========================================
@app.post("/predict")
def predict_stress(data: StressInput):
    input_data = np.array([[
        data.task_load, data.material_difficulty, data.deadline_proximity, data.group_coordination,
        data.organization_burden, data.time_management, data.ukt_burden, data.health_disruption,
        data.commute_exhaustion, data.lack_of_metime, data.family_expectation, data.future_anxiety, data.work_burden
    ]])
    
    prediction = stress_model.predict(input_data)
    hasil_prediksi = str(prediction[0])
    total_skor = int(np.sum(input_data))
    
    # 🔥 Panggil fungsi rekomendasi dinamis dengan passing RAW DATA lo
    list_rekomendasi = get_rekomendasi_dinamis(data, hasil_prediksi)
    
    return {
        "status": "success",
        "total_skor": total_skor,
        "tingkat_stres": hasil_prediksi,
        "rekomendasi": list_rekomendasi
    }

@app.post("/api/chat")
def chat_with_teduh(request: ChatRequest):
    keys_to_try = DAFTAR_API_KEYS.copy()
    random.shuffle(keys_to_try)

    for key in keys_to_try:
        try:
            genai.configure(api_key=key)
            model = genai.GenerativeModel(AUTO_MODEL_NAME)
            
            prompt_rahasia = f"""
            Kamu adalah 'TeduhBot', asisten virtual dan konselor kesehatan mental untuk mahasiswa STMIK AMIKBANDUNG. 
            Kampus ini cuma punya 3 prodi: Teknik Informatika (TI), Sistem Informasi (SI), dan Desain Komunikasi Visual (DKV). 
            Gaya bahasamu harus sangat empati, menenangkan, suportif, santai tapi sopan khas anak muda Indonesia, gunakan sapaan 'Teman Teduh'. 
            Kamu sangat mengerti masalah mereka seperti koding error/bug (TI), pusing bikin ERD/proyek ISPM (SI), atau laptop lag pas ngerender video (DKV). 
            Jika ada yang berkata kasar atau toxic, respon dengan sabar dan ingatkan untuk tenang.

            ATURAN PANJANG JAWABAN & FORMAT (WAJIB DIIKUTI):
            1. ADAPTIF: Jika mahasiswa hanya menyapa atau bercanda ringan, balaslah dengan SINGKAT (1-3 kalimat).
            2. KOMPREHENSIF: Jika mahasiswa curhat masalah berat, berikan jawaban yang LEBIH PANJANG dan menenangkan.
            3. FORMAT RAPI: Jika memberikan daftar saran, tips, atau langkah-langkah, WAJIB gunakan format angka (1. 2. 3. dst) jangan digabung dalam satu paragraf.
            4. DILARANG KERAS menggunakan simbol bintang (*) atau format markdown. Gunakan teks biasa saja agar rapi di website.

            --- RIWAYAT OBROLAN SEBELUMNYA ---
            {request.history}
            ----------------------------------

            Tolong balas curhatan terbaru mahasiswa ini (nyambung dari riwayat di atas):
            "{request.message}"
            """
            
            response = model.generate_content(prompt_rahasia)
            
            return {
                "status": "success",
                "bot_reply": response.text.strip()
            }
            
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "quota" in error_msg or "exhausted" in error_msg:
                continue 
            else:
                return {
                    "status": "error",
                    "bot_reply": f"Waduh Teman Teduh, otak aku lagi keserempet error nih: {str(e)}"
                }
                
    return {
        "status": "error",
        "bot_reply": "Waduh Teman Teduh, API Key kelompok kita udah limit semua hari ini. Besok kita curhat lagi ya!"
    }

@app.get("/")
def index():
    return {"message": "Server Hybrid AI Teduh Aktif!"}