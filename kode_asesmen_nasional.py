import streamlit as st
from transformers import pipeline
import pandas as pd

# Konfigurasi halaman web
st.set_page_config(page_title="Analisis Sentimen Asesmen Nasional", page_icon="📊")

st.title("📊 Analisis Sentimen Asesmen Nasional")
st.write("Aplikasi ini mendeteksi sentimen (Positif, Netral, atau Negatif) dari komentar masyarakat terkait Asesmen Nasional.")

# Memuat model (di-cache agar web cepat dan tidak download berulang kali)
@st.cache_resource
def load_model():
    model_name = "w11wo/indonesian-roberta-base-sentiment-classifier"
    return pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)

with st.spinner("Memuat model AI... (hanya butuh waktu beberapa detik saat pertama dibuka)"):
    sentiment_pipeline = load_model()

# Tab menu agar rapi
tab1, tab2 = st.tabs(["🔍 Cek Satu Komentar", "📂 Cek Banyak Komentar (CSV)"])

# --- TAB 1: Input Teks Manual ---
with tab1:
    user_input = st.text_area("Masukkan komentar atau opini:", placeholder="Contoh: Asesmen nasional sangat membantu memetakan kualitas pendidikan di sekolah...")
    
    if st.button("Analisis Sentimen"):
        if user_input.strip():
            hasil = sentiment_pipeline(user_input)[0]
            label = hasil['label'].upper()
            skor = hasil['score'] * 100
            
            st.subheader("Hasil Prediksi:")
            if "POSITIVE" in label:
                st.success(f"**Sentimen: POSITIF** (Keyakinan: {skor:.2f}%)")
            elif "NEGATIVE" in label:
                st.error(f"**Sentimen: NEGATIF** (Keyakinan: {skor:.2f}%)")
            else:
                st.info(f"**Sentimen: NETRAL** (Keyakinan: {skor:.2f}%)")
        else:
            st.warning("Silakan masukkan teks komentar terlebih dahulu.")

# --- TAB 2: Upload File CSV Hasil Scraping ---
with tab2:
    st.write("Upload file CSV hasil scraping komentar YouTube untuk dianalisis sekaligus.")
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Pratinjau Data:", df.head(5))
        
        kolom_teks = st.selectbox("Pilih kolom yang berisi teks komentar:", df.columns)
        
        if st.button("Proses Semua Komentar"):
            with st.spinner("Sedang menganalisis sentimen..."):
                teks_list = df[kolom_teks].astype(str).tolist()
                hasil_semua = sentiment_pipeline(teks_list, truncation=True, max_length=512)
                
                df['Sentimen'] = [h['label'] for h in hasil_semua]
                df['Skor_Keyakinan'] = [round(h['score'] * 100, 2) for h in hasil_semua]
                
                st.success("Analisis selesai!")
                st.dataframe(df)
                
                # Tombol download hasil
                csv_hasil = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Unduh Hasil Analisis (CSV)",
                    data=csv_hasil,
                    file_name="hasil_sentimen_asesmen_nasional.csv",
                    mime="text/csv"
                )
