!pip install streamlit pandas yfinance feedparser openai google-generativeai anthropic scikit-learn plotly

%%writefile
app.py
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import feedparser
from datetime import datetime, timedelta
import urllib.parse
import plotly.graph_objects as go

# Makine Öğrenmesi
from sklearn.ensemble import RandomForestRegressor

# Yapay Zeka Kütüphaneleri
from openai import OpenAI
import google.generativeai as genai
from anthropic import Anthropic

# ==========================================
# 0. API ANAHTARLARI (KODA GÖMÜLÜ)
# ==========================================
OPENAI_API_KEY = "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"
GEMINI_API_KEY = "AQ.Ab8RN6KG93Ux2GrlDC-u-cFhRLmvichTZtzO2T8emnZUlvpJhA"
CLAUDE_API_KEY = "sk-ant-..."


# ==========================================
# 1. VERİ VE HABER FONKSİYONLARI
# ==========================================
@st.cache_data(ttl=3600)
def fetch_financial_data(ticker, market, usd_conv):
    end_date = datetime.today()
    start_date = end_date - timedelta(days=730)

    fmt_ticker = ticker.upper()
    if market == "BIST" and not fmt_ticker.endswith(".IS"):
        fmt_ticker += ".IS"
    elif market == "KRIPTO" and not fmt_ticker.endswith("-USD"):
        fmt_ticker += "-USD"

    try:
        df = yf.download(fmt_ticker, start=start_date, end=end_date, progress=False, multi_level_index=False)
    except:
        df = yf.download(fmt_ticker, start=start_date, end=end_date, progress=False)

    if not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(subset=['Close'])
        df = df[['Close']].copy()

        if market == "BIST" and usd_conv:
            try:
                usd_try = yf.download("USDTRY=X", start=start_date, end=end_date, progress=False,
                                      multi_level_index=False)
            except:
                usd_try = yf.download("USDTRY=X", start=start_date, end=end_date, progress=False)

            if isinstance(usd_try.columns, pd.MultiIndex):
                usd_try.columns = usd_try.columns.get_level_values(0)

            usd_try = usd_try.dropna(subset=['Close'])

            df = df.join(usd_try[['Close']], rsuffix='_USD', how='inner')
            df['Close'] = df['Close'] / df['Close_USD']
            df = df[['Close']]

    return df, fmt_ticker


def fetch_targeted_news(ticker, market):
    news_text = ""
    clean_ticker = ticker.replace(".IS", "").replace("-USD", "")

    if market == "BIST":
        query = urllib.parse.quote(f"{clean_ticker} hisse Borsa İstanbul")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=tr&gl=TR&ceid=TR:tr"
        try:
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:5]: news_text += f"- {entry.title}\n"
        except:
            news_text = "Hisseye özel yerel haberlere şu an ulaşılamıyor."
    else:
        try:
            stock = yf.Ticker(ticker)
            if stock.news:
                for item in stock.news[:5]: news_text += f"- {item.get('title', 'Başlık Yok')}\n"
        except:
            news_text = "Varlığa özel global haberlere şu an ulaşılamıyor."

    return news_text if news_text else "Son dönemde varlığı doğrudan etkileyen önemli bir haber bulunamadı."


# ==========================================
# 2. MAKİNE ÖĞRENMESİ (1 HAFTA VE 1 AY TAHMİNİ)
# ==========================================
def train_and_predict_multi_horizon(data):
    df = data.copy()

    # Özellikler (Features)
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_30'] = df['Close'].rolling(window=30).mean()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()

    # SIFIRA BÖLÜNME KORUMASI
    rs = gain / loss
    df['RSI'] = np.where(loss == 0, 100, 100 - (100 / (1 + rs)))
    df['RSI'] = df['RSI'].fillna(50)

    # Hedefler (Targets)
    df['Target_1W'] = df['Close'].shift(-5)
    df['Target_1M'] = df['Close'].shift(-21)

    # Bugünü tahmin için ayır
    today_features = df[['Close', 'SMA_10', 'SMA_30', 'RSI']].iloc[-1:]
    current_price = float(df['Close'].iloc[-1])

    # 1 Haftalık Model Eğitimi
    df_1w = df.dropna(subset=['Close', 'SMA_10', 'SMA_30', 'RSI', 'Target_1W'])
    if len(df_1w) > 50:
        model_1w = RandomForestRegressor(n_estimators=100, random_state=42)
        model_1w.fit(df_1w[['Close', 'SMA_10', 'SMA_30', 'RSI']], df_1w['Target_1W'])
        pred_1w = float(model_1w.predict(today_features)[0])
    else:
        pred_1w = current_price

    # 1 Aylık Model Eğitimi
    df_1m = df.dropna(subset=['Close', 'SMA_10', 'SMA_30', 'RSI', 'Target_1M'])
    if len(df_1m) > 50:
        model_1m = RandomForestRegressor(n_estimators=100, random_state=42)
        model_1m.fit(df_1m[['Close', 'SMA_10', 'SMA_30', 'RSI']], df_1m['Target_1M'])
        pred_1m = float(model_1m.predict(today_features)[0])
    else:
        pred_1m = current_price

    # Yüzdesel Değişimler ve Sinyal Üretimi
    diff_1w = ((pred_1w - current_price) / current_price) * 100
    diff_1m = ((pred_1m - current_price) / current_price) * 100

    def get_signal(diff):
        if diff > 3.0:
            return "GÜÇLÜ AL"
        elif diff > 1.0:
            return "AL"
        elif diff < -3.0:
            return "GÜÇLÜ SAT"
        elif diff < -1.0:
            return "SAT"
        else:
            return "TUT"

    return pred_1w, diff_1w, get_signal(diff_1w), pred_1m, diff_1m, get_signal(diff_1m)


# ==========================================
# 3. YAPAY ZEKA SENTEZ MOTORU
# ==========================================
def generate_ai_report(ticker, market, s_1w, d_1w, s_1m, d_1m, news, ai_model):
    prompt = f"""
    Sen Prostock AI platformunun baş finansal analistisin. Varlık: {ticker} ({market})

    [Prostock ML Algoritması Tahminleri]:
    - 1 Haftalık Beklenti: {s_1w} (Değişim: %{d_1w:.2f})
    - 1 Aylık Beklenti: {s_1m} (Değişim: %{d_1m:.2f})

    [Spesifik Güncel Gelişmeler]:\n{news}

    Şu formatta net bir rapor sun:
    1. KISA VADE (1 HAFTA) GÖRÜNÜMÜ: Algoritma ve haberler ne diyor?
    2. ORTA VADE (1 AY) GÖRÜNÜMÜ: Gelecek projeksiyonu nedir?
    3. NİHAİ STRATEJİ: Metnin en sonunda kesin bir kararla 'GÜÇLÜ AL', 'AL', 'TUT', 'SAT' veya 'GÜÇLÜ SAT' önerisi ver ve tek cümlelik neden sun.
    """
    try:
        if ai_model == "OpenAI (GPT-4o)":
            client = OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": prompt}],
                                                      temperature=0.3)
            return response.choices[0].message.content
        elif ai_model == "Google (Gemini 1.5 Pro)":
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel('gemini-pro')
            response = model.generate_content(prompt)
            return response.text
        elif ai_model == "Anthropic (Claude 3.5)":
            client = Anthropic(api_key=CLAUDE_API_KEY)
            response = client.messages.create(model="claude-3-5-sonnet-20240620", max_tokens=1000, temperature=0.3,
                                              messages=[{"role": "user", "content": prompt}])
            return response.content[0].text
    except Exception as e:
        return f"🚨 API Hatası: Lütfen kodun içindeki API anahtarlarını kontrol et. ({str(e)})"


# ==========================================
# 4. STREAMLIT ARAYÜZÜ (UI)
# ==========================================
st.set_page_config(page_title="Prostock AI - Smart Terminal", layout="wide", page_icon="📈")
st.markdown("<style>.main { background-color: #0e1117; color: #ffffff; }</style>", unsafe_allow_html=True)
st.title("📈 Prostock AI v5.0 (Multi-Horizon ML)")
st.caption("1 Haftalık ve 1 Aylık Algoritmik Tahmin, İnteraktif Grafikler, Nokta Atışı Haberler")

with st.sidebar:
    st.header("⚙️ Veri Ayarları")
    market_choice = st.selectbox("Pazar Seçimi", ["ABD", "BIST", "KRIPTO", "EMTİA"])
    ticker_input = st.text_input("Varlık Sembolü", "THYAO")
    usd_mode = st.checkbox("BIST verilerini USD'ye çevir") if market_choice == "BIST" else False

    st.divider()
    st.header("🧠 Yapay Zeka Motoru")
    ai_choice = st.radio("Sentezleyici Model", ["OpenAI (GPT-4o)", "Google (Gemini 1.5 Pro)", "Anthropic (Claude 3.5)"])

    st.divider()
    analyze_btn = st.button("🚀 Algoritmik Analizi Başlat", use_container_width=True)

if analyze_btn:
    if not ticker_input:
        st.warning("Lütfen bir sembol giriniz.")
    else:
        with st.spinner('Veriler analiz ediliyor ve modeller eğitiliyor...'):
            data, final_ticker = fetch_financial_data(ticker_input, market_choice, usd_mode)

        if not data.empty and len(data) > 1:
            close_series = data['Close'].squeeze() if isinstance(data['Close'], pd.DataFrame) else data['Close']

            # ML Eğitim ve Tahmin
            p_1w, d_1w, s_1w, p_1m, d_1m, s_1m = train_and_predict_multi_horizon(data)

            # 1. Satır: Mevcut Durum
            col1, col2, col3 = st.columns(3)
            last_price = float(close_series.iloc[-1])
            prev_price = float(close_series.iloc[-2])
            price_change = ((last_price - prev_price) / prev_price) * 100

            col1.metric(f"Mevcut Fiyat ({final_ticker})", f"{last_price:.2f}", f"{price_change:.2f}% (Günlük)")
            col2.metric("1 Haftalık ML Tahmini", f"{p_1w:.2f}", f"%{d_1w:.2f}")
            col3.metric("1 Aylık ML Tahmini", f"{p_1m:.2f}", f"%{d_1m:.2f}")

            # 2. Satır: Sinyaller
            st.markdown("### 🤖 Algoritma Sinyalleri")
            c1, c2 = st.columns(2)
            color_map = {"GÜÇLÜ AL": "#00b894", "AL": "#55efc4", "TUT": "#636e72", "SAT": "#fab1a0",
                         "GÜÇLÜ SAT": "#d63031"}
            c1.markdown(
                f"<div style='background-color:{color_map.get(s_1w, '#000')}; padding:15px; border-radius:10px; text-align:center; color:white;'><b>1 Haftalık Sinyal:<br>{s_1w}</b></div>",
                unsafe_allow_html=True)
            c2.markdown(
                f"<div style='background-color:{color_map.get(s_1m, '#000')}; padding:15px; border-radius:10px; text-align:center; color:white;'><b>1 Aylık Sinyal:<br>{s_1m}</b></div>",
                unsafe_allow_html=True)

            # 3. Satır: İnteraktif Plotly Grafiği
            st.markdown("---")
            st.subheader(f"📊 Fiyat Grafiği (Son 1 Yıl)")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=close_series.index[-365:], y=close_series.values[-365:], mode='lines', name=final_ticker,
                           line=dict(color='#deff9a', width=2)))
            fig.update_layout(plot_bgcolor='#0e1117', paper_bgcolor='#0e1117', font_color='white',
                              margin=dict(l=0, r=0, t=30, b=0), xaxis=dict(showgrid=False),
                              yaxis=dict(showgrid=True, gridcolor='#1e2227'))
            st.plotly_chart(fig, use_container_width=True)

            # 4. Satır: Yapay Zeka Sentezi ve Haberler
            news_summary = fetch_targeted_news(final_ticker, market_choice)
            tab1, tab2 = st.tabs(["🤖 Yapay Zeka Nihai Sentezi", "📰 Nokta Atışı Haberler"])

            with tab1:
                with st.spinner(f'{ai_choice} algoritmayı ve güncel haberleri değerlendiriyor...'):
                    report = generate_ai_report(final_ticker, market_choice, s_1w, d_1w, s_1m, d_1m, news_summary,
                                                ai_choice)
                    st.markdown(report)
            with tab2:
                st.subheader(f"{final_ticker} İçin Spesifik Gelişmeler")
                st.markdown(news_summary)
        else:
            st.error(f"HATA: {final_ticker} için yeterli veri bulunamadı. Lütfen sembolü kontrol et.")

            !streamlit run app.py