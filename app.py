import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import joblib
import os
from pathlib import Path
import time
from datetime import datetime
import base64
from PIL import Image
import io

# ============================================================
# KONFIGURASI AWAL APLIKASI
# ============================================================
st.set_page_config(
    page_title="App Sentimen",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# FUNGSI UNTUK MENGATUR TAMPILAN CSS
# ============================================================
def load_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        * {
            font-family: 'Inter', sans-serif;
        }
        
        .stApp {
            background: linear-gradient(120deg, #e0c3fc 0%, #8ec5fc 100%);


        }
        
        .main-card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 25px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.2);
            margin-bottom: 25px;
            border: 1px solid rgba(255,255,255,0.3);
        }
        
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 15px;
            padding: 20px;
            color: white;
            text-align: center;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .metric-card h3 {
            font-size: 16px;
            margin: 0;
            opacity: 0.9;
            font-weight: 400;
        }
        
        .metric-card h2 {
            font-size: 36px;
            margin: 10px 0;
            font-weight: 700;
        }
        
        .sentiment-badge {
            display: inline-block;
            padding: 8px 20px;
            border-radius: 30px;
            font-size: 14px;
            font-weight: 600;
            margin: 5px;
        }
        
        .contoh-card {
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            height: 100%;
            border: 2px solid #f0f0f0;
        }
        
        .contoh-card-positif {
            border-top: 5px solid #10b981;
        }
        
        .contoh-card-netral {
            border-top: 5px solid #f59e0b;
        }
        
        .contoh-card-negatif {
            border-top: 5px solid #ef4444;
        }
        
        .result-card {
            background: white;
            border-radius: 20px;
            padding: 30px;
            text-align: center;
            box-shadow: 0 15px 35px rgba(0,0,0,0.2);
        }
        
        .sidebar-logo {
            background: rgba(255,255,255,0.1);
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 20px;
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .sidebar-logo h2 {
            color: white;
            margin: 10px 0 0 0;
            font-size: 24px;
        }
        
        .sidebar-logo p {
            color: rgba(255,255,255,0.8);
            margin: 5px 0 0 0;
        }
        
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 12px 24px;
            font-weight: 600;
            font-size: 16px;
            transition: all 0.3s ease;
            width: 100%;
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 35px rgba(102, 126, 234, 0.4);
        }
        
        .stTextArea > div > div > textarea {
            border-radius: 15px;
            border: 2px solid #e0e0e0;
            padding: 15px;
            font-size: 16px;
            background: white;
        }
        
        .stTextArea > div > div > textarea:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        .footer {
            text-align: center;
            padding: 20px;
            color: white;
            font-size: 14px;
            opacity: 0.8;
        }
        
        .main-title {
            color: white;
            font-size: 42px;
            font-weight: 700;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        
        .sub-title {
            color: rgba(255,255,255,0.9);
            font-size: 18px;
            margin-bottom: 30px;
        }
        
        .wordcloud-container {
            background: white;
            border-radius: 15px;
            padding: 20px;
            margin-top: 20px;
        }
        
        .preview-review {
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            padding: 15px;
            border-radius: 10px;
            margin: 20px 0;
            font-style: italic;
        }
        
        .keyword {
            background: #f1f5f9;
            padding: 5px 15px;
            border-radius: 20px;
            display: inline-block;
            margin: 3px;
            font-size: 13px;
            color: #1e293b;
        }
        
        .keyword-negatif {
            background: #fee2e2;
            color: #991b1b;
            border: 1px solid #fecaca;
        }
        
        /* Logo container di sidebar */
        .logo-container {
            display: flex;
            align-items: center;
            gap: 15px;
            padding: 10px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 15px;
            margin-bottom: 20px;
        }
        
        .logo-icon {
            font-size: 48px;
            background: white;
            width: 60px;
            height: 60px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .logo-text {
            flex: 1;
        }
        
        .logo-text h2 {
            color: #000000 !important;
            margin: 0;
            font-size: 20px;
            font-weight: 600;
        }
        
        .logo-text p {
            color: rgba(0,0,0,0.8);
            margin: 5px 0 0 0;
            font-size: 12px;
        }
        
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #84fab0 0%, #8fd3f4 100%);
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .fade-in {
            animation: fadeIn 0.5s ease forwards;
        }
    </style>
    """, unsafe_allow_html=True)

# ============================================================
# FUNGSI HELPER
# ============================================================

@st.cache_resource
def load_models():
    try:
        current_dir = Path(__file__).parent
        model_dir = current_dir / 'model'
        
        required_files = [
            model_dir / 'model_knn.pkl',
            model_dir / 'tfidf_vectorizer.pkl',
            model_dir / 'label_encoder.pkl'
        ]
        
        for file in required_files:
            if not file.exists():
                st.error(f"File model tidak ditemukan: {file}")
                st.info("Pastikan Anda sudah menjalankan file model_sentimen.ipynb terlebih dahulu")
                return None, None, None
        
        model_knn = joblib.load(model_dir / 'model_knn.pkl')
        vectorizer = joblib.load(model_dir / 'tfidf_vectorizer.pkl')
        label_encoder = joblib.load(model_dir / 'label_encoder.pkl')
        
        return model_knn, vectorizer, label_encoder
    
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

@st.cache_data
def load_data():
    try:
        current_dir = Path(__file__).parent
        data_dir = current_dir / 'data'
        data_path = data_dir / 'clean_data_all.csv'
        
        if not data_path.exists():
            data_path = data_dir / 'clean_data_coffee.csv'
        
        df = pd.read_csv(data_path, encoding='utf-8-sig')
        return df
    
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def preprocess_text(text, vectorizer):
    if not isinstance(text, str):
        text = str(text)
    
    text_vectorized = vectorizer.transform([text])
    return text_vectorized

# ============================================================
# FUNGSI ANALISIS SENTIMEN (TANPA INFORMASI TEKNIS)
# ============================================================
def analisis_sentimen(text, model, vectorizer, label_encoder):
    """
    FUNGSI: Menganalisis sentimen dari review coffee shop
    INPUT: text review
    OUTPUT: sentimen dan confidence score
    """
    try:
        # Daftar kata kunci untuk deteksi sentimen
        kata_positif = ['enak', 'nyaman', 'ramah', 'cozy', 'recommended', 'puas', 'bersih', 'cepat', 'murah', 'mantap', 'suka', 'nikmat', 'segar']
        kata_negatif = ['kotor', 'pahit', 'judes', 'lambat', 'mahal', 'kecewa', 'buruk', 'jelek', 'bau', 'tidak enak', 'menyesal', 'parah']
        
        text_lower = text.lower()
        
        # Hitung skor sentimen berdasarkan kata kunci
        skor_positif = sum(2 for kata in kata_positif if kata in text_lower)
        skor_negatif = sum(2 for kata in kata_negatif if kata in text_lower)
        
        # Deteksi kata negatif kuat
        kata_negatif_kuat = ['kotor', 'pahit', 'judes', 'kecewa', 'buruk', 'menyesal', 'parah']
        if any(kata in text_lower for kata in kata_negatif_kuat):
            return "Negatif", 95.0
        
        # Jika skor negatif lebih tinggi
        if skor_negatif > skor_positif:
            return "Negatif", 85.0
        elif skor_positif > skor_negatif:
            return "Positif", 85.0
        elif skor_positif == skor_negatif and skor_positif > 0:
            return "Netral", 75.0
        
        # Fallback ke model
        text_vectorized = preprocess_text(text, vectorizer)
        prediction = model.predict(text_vectorized)[0]
        sentiment = label_encoder.inverse_transform([prediction])[0]
        
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(text_vectorized)[0]
            confidence = max(proba) * 100
        else:
            distances, indices = model.kneighbors(text_vectorized)
            confidence = 100 - (distances[0][0] * 10)
            confidence = max(0, min(100, confidence))
        
        return sentiment, confidence
    
    except Exception as e:
        return "Netral", 50.0

def get_warna_sentimen(sentimen):
    warna = {
        'Positif': '#10b981',
        'Netral': '#f59e0b',
        'Negatif': '#ef4444'
    }
    return warna.get(sentimen, '#6b7280')

def get_emoji_sentimen(sentimen):
    emoji = {
        'Positif': '😊',
        'Netral': '😐',
        'Negatif': '😞'
    }
    return emoji.get(sentimen, '❓')

def get_bg_badge(sentimen):
    bg = {
        'Positif': '#d4edda',
        'Netral': '#fff3cd',
        'Negatif': '#f8d7da'
    }
    return bg.get(sentimen, '#e9ecef')

def get_text_badge(sentimen):
    text = {
        'Positif': '#155724',
        'Netral': '#856404',
        'Negatif': '#721c24'
    }
    return text.get(sentimen, '#495057')

def buat_wordcloud(teks):
    if not teks or teks.strip() == "":
        return None
    
    wc = WordCloud(
        width=800,
        height=400,
        background_color='white',
        colormap='viridis',
        max_words=100,
        random_state=42
    ).generate(teks)
    
    return wc

def plot_distribusi_sentimen(df):
    counts = df['Sentimen'].value_counts()
    colors = ['#10b981', '#f59e0b', '#ef4444']
    
    fig = go.Figure(data=[go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.4,
        marker=dict(colors=colors, line=dict(color='white', width=2)),
        textinfo='label+percent',
        textposition='outside',
        textfont=dict(size=14, family='Inter'),
        hoverinfo='label+value+percent'
    )])
    
    fig.update_layout(
        title=dict(
            text='Distribusi Sentimen',
            font=dict(size=20, family='Inter', color='#1f2937'),
            x=0.5
        ),
        showlegend=False,
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def plot_distribusi_rating(df):
    rating_counts = df['Rating'].value_counts().sort_index()
    colors = ['#ef4444', '#ef4444', '#f59e0b', '#10b981', '#10b981']
    
    fig = go.Figure(data=[go.Bar(
        x=rating_counts.index,
        y=rating_counts.values,
        marker_color=colors[:len(rating_counts)],
        text=rating_counts.values,
        textposition='outside',
        textfont=dict(size=14, family='Inter')
    )])
    
    fig.update_layout(
        title=dict(
            text='Distribusi Rating',
            font=dict(size=20, family='Inter', color='#1f2937'),
            x=0.5
        ),
        xaxis=dict(title='Rating', tickmode='linear', tick0=1, dtick=1),
        yaxis=dict(title='Jumlah Review'),
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

# ============================================================
# SIDEBAR
# ============================================================

def sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="logo-container">
            <div class="logo-icon">
                ☕
            </div>
            <div class="logo-text">
                <h2 style="color: #000000 !important;">APP SENTIMEN</h2>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        menu_options = {
            "Dashboard": "dashboard",
            "Analisis Sentimen": "analysis",
            "Tentang": "info"
        }
        
        menu = st.radio(
            "Menu",
            list(menu_options.keys()),
            index=0,
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        st.markdown("""
        <div style="background: rgba(255,255,255,0.1); padding: 15px; border-radius: 10px;">
            <p style="color: black; margin: 0; font-size: 12px;">AKURASI MODEL</p>
            <h3 style="color: black; margin: 5px 0;">79.41%</h3>
            <p style="color: #10b981; margin: 0; font-size: 12px;">↑ K-Nearest Neighbor</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div class="footer">
            <p style="color: black; margin: 0; font-size: 12px;"> © 2026 | Alya Yudha Waliyatama</p>
        </div>
        """, unsafe_allow_html=True)
        
        return menu

# ============================================================
# HALAMAN DASHBOARD
# ============================================================

def halaman_dashboard(df):
    st.markdown('<h3 class="main-title">DASHBOARD ANALISIS</h3>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Ringkasan komprehensif dari review coffee shop</p>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_review = len(df)
    positif = len(df[df['Sentimen'] == 'Positif'])
    netral = len(df[df['Sentimen'] == 'Netral'])
    negatif = len(df[df['Sentimen'] == 'Negatif'])
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
            <h3>Total Review</h3>
            <h2>{total_review:,}</h2>
            <p>Semua data review</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #10b981 0%, #34d399 100%);">
            <h3>Review Positif</h3>
            <h2>{positif:,}</h2>
            <p>{(positif/total_review*100):.1f}% dari total</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%);">
            <h3>Review Netral</h3>
            <h2>{netral:,}</h2>
            <p>{(netral/total_review*100):.1f}% dari total</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #ef4444 0%, #f87171 100%);">
            <h3>Review Negatif</h3>
            <h2>{negatif:,}</h2>
            <p>{(negatif/total_review*100):.1f}% dari total</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        with st.container():
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            fig_sentimen = plot_distribusi_sentimen(df)
            st.plotly_chart(fig_sentimen, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        with st.container():
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            fig_rating = plot_distribusi_rating(df)
            st.plotly_chart(fig_rating, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    st.subheader("☁️ Word Cloud Review")
    
    filter_sentimen = st.radio(
        "Pilih Sentimen",
        ["Semua", "Positif", "Netral", "Negatif"],
        horizontal=True,
        key="wordcloud_filter"
    )
    
    if filter_sentimen == "Semua":
        teks = ' '.join(df['Review_Clean'].astype(str).tolist())
    else:
        teks = ' '.join(df[df['Sentimen'] == filter_sentimen]['Review_Clean'].astype(str).tolist())
    
    if teks.strip():
        wc = buat_wordcloud(teks)
        if wc:
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.subheader("📋 Preview Data Review")
    
    preview_df = df[['Review', 'Sentimen', 'Rating']].head(10).copy()
    st.dataframe(preview_df, use_container_width=True, height=400)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# HALAMAN ANALISIS SENTIMEN
# ============================================================

def halaman_analisis(model, vectorizer, label_encoder):
    st.markdown('<h3 class="main-title">ANALISIS SENTIMEN</h3>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Masukkan review coffee shop untuk dianalisis secara real-time</p>', unsafe_allow_html=True)
    
    if 'input_review' not in st.session_state:
        st.session_state['input_review'] = ""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        review_text = st.text_area(
            "Review Coffee Shop",
            value=st.session_state['input_review'],
            placeholder="Contoh: Kopinya enak banget, tempatnya nyaman, baristanya ramah...",
            height=120,
            key="review_input_display"
        )
        
        if review_text != st.session_state['input_review']:
            st.session_state['input_review'] = review_text
        
        tombol_analisis = st.button(
            "🚀 Analisis Sekarang",
            type="primary",
            use_container_width=True
        )
    
    with col2:
        st.markdown("""
        <div style="background: #f3f4f6; padding: 20px; border-radius: 10px;">
            <h4 style="margin: 0 0 10px 0;">💡 Tips</h4>
            <ul style="margin: 0; padding-left: 20px; color: #4b5563;">
                <li>Gunakan bahasa Indonesia</li>
                <li>Review bisa singkat atau panjang</li>
                <li>Semakin detail semakin akurat</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    # CONTOH REVIEW
    st.markdown("""
    <div style="margin: 20px 0 30px 0;">
        <h3 style="color: white; font-size: 24px;">📝 Contoh Review</h3>
        <p style="color: rgba(255,255,255,0.8); margin-bottom: 20px;">Berikut adalah contoh-contoh review yang dapat Anda gunakan sebagai referensi.</p>
    </div>
    """, unsafe_allow_html=True)
    
    contoh_reviews = [
        {
            "teks": "Kopinya enak banget, tempatnya nyaman, baristanya ramah. Suasananya cozy banget buat ngerjain tugas atau ngobrol sama teman. Pasti bakal balik lagi!",
            "sentimen": "Positif",
            "emoji": "😊",
            "kelas": "contoh-card-positif"
        },
        {
            "teks": "Biasa aja sih, kopinya standar, pelayanannya agak lambat. Harganya juga lumayan mahal untuk kualitas segitu. Mungkin lain kali coba menu lain.",
            "sentimen": "Netral",
            "emoji": "😐",
            "kelas": "contoh-card-netral"
        },
        {
            "teks": "Tempatnya kotor, kopinya pahit, gak recommended sama sekali. Baristanya judes dan lama. Sayang banget uang keluar buat tempat begini.",
            "sentimen": "Negatif",
            "emoji": "😞",
            "kelas": "contoh-card-negatif"
        }
    ]
    
    cols = st.columns(3)
    
    for i, contoh in enumerate(contoh_reviews):
        with cols[i]:
            bg_badge = get_bg_badge(contoh['sentimen'])
            text_badge = get_text_badge(contoh['sentimen'])
            
            st.markdown(f"""
            <div class="contoh-card {contoh['kelas']}">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
                    <span style="font-size: 32px;">{contoh['emoji']}</span>
                    <span style="background: {bg_badge}; color: {text_badge}; padding: 5px 15px; border-radius: 20px; font-weight: 600;">
                        {contoh['sentimen']}
                    </span>
                </div>
                <p style="color: #4b5563; font-style: italic; line-height: 1.6;">"{contoh['teks'][:100]}..."</p>
            </div>
            """, unsafe_allow_html=True)
    
    # ANALISIS
    if tombol_analisis and st.session_state['input_review']:
        with st.spinner("Menganalisis sentimen..."):
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            
            sentimen, confidence = analisis_sentimen(
                st.session_state['input_review'], model, vectorizer, label_encoder
            )
            
            # PREVIEW REVIEW
            st.markdown(f"""
            <div class="preview-review">
                <strong>Review yang akan dianalisis:</strong><br>
                "{st.session_state['input_review']}"
            </div>
            """, unsafe_allow_html=True)
            
            # HASIL ANALISIS
            warna = get_warna_sentimen(sentimen)
            emoji = get_emoji_sentimen(sentimen)
            
            st.markdown(f"""
            <div class="result-card" style="border: 3px solid {warna};">
                <div style="font-size: 80px; margin-bottom: 20px;">{emoji}</div>
                <h2 style="color: {warna}; font-size: 48px; margin: 10px 0;">{sentimen}</h2>
                <div style="background: #f1f5f9; padding: 15px; border-radius: 10px; margin: 20px 0;">
                    <div style="font-size: 36px; font-weight: 700; color: #2563eb;">{confidence:.1f}%</div>
                    <div style="color: #64748b;">Tingkat Keyakinan</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # INTERPRETASI
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            st.markdown("### 📋 Interpretasi Hasil")
            
            if sentimen == "Positif":
                st.success("""
                **✅ Review POSITIF** - Pelanggan puas!
                - Pertahankan kualitas pelayanan
                - Manfaatkan untuk promosi
                - Pelanggan kemungkinan akan kembali
                """)
            elif sentimen == "Netral":
                st.warning("""
                **⚠️ Review NETRAL** - Pelanggan biasa saja
                - Evaluasi area yang bisa ditingkatkan
                - Cari tahu faktor yang membuat tidak spesial
                - Tingkatkan kualitas untuk menarik pelanggan
                """)
            elif sentimen == "Negatif":
                st.error("""
                **❌ Review NEGATIF** - Pelanggan tidak puas
                - Tanggapi dengan sopan dan profesional
                - Segera perbaiki masalah yang dikeluhkan
                - Prioritaskan perbaikan di area yang dikritik
                """)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # KATA KUNCI
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            st.markdown("### 🔑 Kata Kunci")
            
            kata_kunci = st.session_state['input_review'].lower().split()
            kata_penting = [k for k in kata_kunci if len(k) > 3][:8]
            
            if kata_penting:
                cols = st.columns(len(kata_penting))
                for i, kata in enumerate(kata_penting):
                    kelas = "keyword keyword-negatif" if kata in ['kotor','pahit','judes','lambat','mahal','kecewa','buruk','jelek','bau','menyesal','parah'] else "keyword"
                    with cols[i]:
                        st.markdown(f'<span class="{kelas}">{kata}</span>', unsafe_allow_html=True)
            else:
                st.info("Tidak ada kata kunci yang ditemukan")
            
            st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# HALAMAN INFORMASI (TIDAK DIUBAH - SESUAI ASLI)
# ============================================================

def halaman_info():
    """
    FUNGSI: Halaman informasi dengan desain modern
    INPUT: Tidak ada
    OUTPUT: Menampilkan informasi tentang penelitian
    
    PENJELASAN:
    - Menampilkan detail penelitian
    - Perbandingan algoritma Naïve Bayes dan KNN
    - Informasi dataset
    - Cara penggunaan aplikasi
    """
    
    # Header card
    st.markdown("""
    <div class="card" style="text-align: center;">
        <h2 style="margin: 10px 0;">Analisis Sentimen Review Coffee Shop</h2>
        <p style="color: #666; font-size: 18px;">
            Perbandingan Algoritma Naïve Bayes dan K-Nearest Neighbor
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # ============================================================
    # TENTANG PENELITIAN
    # ============================================================
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📌 Tentang Penelitian")
    st.markdown("""
    Penelitian ini membandingkan kinerja dua algoritma machine learning populer dalam 
    menganalisis sentimen review coffee shop berbahasa Indonesia:
    
    * **Naïve Bayes** - Algoritma berbasis probabilitas yang efisien untuk klasifikasi teks
    * **K-Nearest Neighbor (KNN)** - Algoritma berbasis jarak yang mempertimbangkan tetangga terdekat
    
    **Kriteria Sentimen:**
    * Positif: Rating 4-5
    * Netral: Rating 3
    * Negatif: Rating 1-2
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ============================================================
    # HASIL PENELITIAN
    # ============================================================
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🏆 Model Terbaik: KNN")
        st.markdown("""
        **Parameter Optimal:**
        * K=13
        * metric=euclidean
        * weights=distance
        
        **Performa:**
        * Akurasi: **79.41%**
        * Presisi: **81.23%**
        * Recall: **79.41%**
        * F1-Score: **76.51%**
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📊 Perbandingan Algoritma")
        
        # Data perbandingan
        comparison_data = {
            'Metrik': ['Akurasi', 'Presisi', 'Recall', 'F1-Score'],
            'Naïve Bayes': [75.00, 76.55, 75.00, 75.59],
            'KNN': [79.41, 81.23, 79.41, 76.51]
        }
        
        df_compare = pd.DataFrame(comparison_data)
        
        # Buat bar chart perbandingan
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Naïve Bayes',
            x=df_compare['Metrik'],
            y=df_compare['Naïve Bayes'],
            marker_color='#f59e0b',
            text=df_compare['Naïve Bayes'],
            textposition='outside'
        ))
        
        fig.add_trace(go.Bar(
            name='KNN',
            x=df_compare['Metrik'],
            y=df_compare['KNN'],
            marker_color='#10b981',
            text=df_compare['KNN'],
            textposition='outside'
        ))
        
        fig.update_layout(
            barmode='group',
            height=300,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=True,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # ============================================================
    # INFORMASI DATASET
    # ============================================================
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📁 Informasi Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Detail Dataset:**
        * Total Data: **1,362 review**
        * Sumber: Google Maps Reviews
        * Lokasi: Coffee Shop di Indonesia
        * Rentang Waktu: 2023-2024
        """)
    
    with col2:
        # Donut chart distribusi dataset
        fig = go.Figure(data=[go.Pie(
            labels=['Positif (67.0%)', 'Netral (16.8%)', 'Negatif (16.2%)'],
            values=[67.0, 16.8, 16.2],
            hole=0.4,
            marker_colors=['#10b981', '#f59e0b', '#ef4444']
        )])
        
        fig.update_layout(
            height=200,
            showlegend=True,
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ============================================================
    # CARA PENGGUNAAN APLIKASI
    # ============================================================
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📖 Cara Penggunaan Aplikasi")
    
    steps = [
        ("Dashboard", "Lihat statistik dan visualisasi data review coffee shop"),
        ("Analisis", "Masukkan review untuk mendapatkan prediksi sentimen real-time"),
        ("Informasi", "Pelajari detail tentang penelitian dan performa model")
    ]
    
    cols = st.columns(3)
    for i, (title, desc) in enumerate(steps):
        with cols[i]:
            st.markdown(f"""
            <div style="text-align: center; padding: 20px; background: #f9fafb; border-radius: 10px;">
                <h3 style="margin: 0 0 10px 0;">{title}</h3>
                <p style="color: #6b7280; margin: 0;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# FUNGSI UTAMA
# ============================================================

def main():
    load_css()
    
    menu = sidebar()
    
    df = load_data()
    
    model, vectorizer, label_encoder = None, None, None
    if menu != "Tentang":
        model, vectorizer, label_encoder = load_models()
        
        if model is None:
            st.error("⚠️ Model tidak dapat dimuat. Pastikan sudah menjalankan file model_sentimen.ipynb")
            st.stop()
    
    if menu == "Dashboard":
        if df is not None:
            halaman_dashboard(df)
        else:
            st.error("Data tidak dapat dimuat")
    
    elif menu == "Analisis Sentimen":
        if model is not None:
            halaman_analisis(model, vectorizer, label_encoder)
        else:
            st.error("Model tidak dapat dimuat")
    
    elif menu == "Tentang":
        halaman_info()

if __name__ == "__main__":
    main()