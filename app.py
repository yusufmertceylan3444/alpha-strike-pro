import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# ==========================================
# SAYFA VE MOBİL UI AYARLARI
# ==========================================
st.set_page_config(page_title="Alpha Strike Pro", layout="wide", initial_sidebar_state="collapsed")

# CSS ile Mobil Görünüm İyileştirmesi
st.markdown("""
    <style>
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; color: #00ff00; }
    .stMetric { background-color: #1e2129; padding: 15px; border-radius: 15px; border: 1px solid #3e4451; }
    [data-testid="stSidebar"] { background-color: #0e1117; }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 Alpha Strike Pro v1.0")
st.caption("Veri odaklı momentum ve volatilite analiz paneli")

# ==========================================
# SIDEBAR - KONTROL PANELİ
# ==========================================
st.sidebar.header("🛡️ Strateji Parametreleri")
symbol = st.sidebar.text_input("Hisse Sembolü", "NVDA").upper().strip()

# Saatlik verilerde Yahoo 730 gün sınırı koyar
max_past_date = datetime.now() - timedelta(days=729)
default_start = datetime.now() - timedelta(days=365)

col_s, col_e = st.sidebar.columns(2)
start_date = col_s.date_input("Başlangıç", default_start, min_value=max_past_date)
end_date = col_e.date_input("Bitiş", datetime.now())

initial_capital = st.sidebar.number_input("Sermaye ($)", value=10000)
psar_af = st.sidebar.slider("PSAR İvme (AF)", 0.01, 0.10, 0.05)
psar_max = st.sidebar.slider("PSAR Max Step", 0.1, 1.0, 0.5)

# ==========================================
# PSAR HESAPLAMA MOTORU
# ==========================================
def calculate_psar(df, af, max_af):
    high, low, close = df['High'], df['Low'], df['Close']
    psar = close.iloc[0]; bull = True; af_current = af; ep = high.iloc[0]
    psar_list = [psar]
    for i in range(1, len(df)):
        prev_psar = psar
        if bull:
            psar = prev_psar + af_current * (ep - prev_psar)
            psar = min(psar, low.iloc[max(0, i-1)], low.iloc[max(0, i-2)])
            if low.iloc[i] < psar: bull = False; psar = ep; ep = low.iloc[i]; af_current = af
        else:
            psar = prev_psar + af_current * (ep - prev_psar)
            psar = max(psar, high.iloc[max(0, i-1)], high.iloc[max(0, i-2)])
            if high.iloc[i] > psar: bull = True; psar = ep; ep = high.iloc[i]; af_current = af
        if bull:
            if high.iloc[i] > ep: ep = high.iloc[i]; af_current = min(af_current + af, max_af)
        else:
            if low.iloc[i] < ep: ep = low.iloc[i]; af_current = min(af_current + af, max_af)
        psar_list.append(psar)
    return psar_list

# ==========================================
# ANALİZ TETİKLEYİCİ
# ==========================================
if st.sidebar.button("📊 ANALİZİ BAŞLAT"):
    try:
        with st.spinner(f'{symbol} verileri işleniyor...'):
            s_str = start_date.strftime('%Y-%m-%d')
            e_str = end_date.strftime('%Y-%m-%d')
            
            raw_data = yf.download(symbol, start=s_str, end=e_str, interval="1h", progress=False)
            
            if isinstance(raw_data.columns, pd.MultiIndex):
                raw_data.columns = raw_data.columns.get_level_values(0)

            if raw_data.empty or len(raw_data) < 10:
                st.error("❌ Veri bulunamadı! Sembolü veya tarih aralığını kontrol edin.")
            else:
                df = raw_data.copy()
                df['Date_Only'] = df.index.date
                daily_high = df.groupby('Date_Only')['High'].max().shift(1)
                df['Prev_Daily_High'] = df['Date_Only'].map(daily_high)
                df['PSAR'] = calculate_psar(df, psar_af, psar_max)
                df["entry_signal"] = (df["Close"] > df["Prev_Daily_High"]) & (df["Close"].shift(1) <= df["Prev_Daily_High"])
                df = df.dropna().copy()

                trades = []; in_position = False; entry_price = 0
                for i in range(len(df) - 1):
                    if not in_position and df["entry_signal"].iloc[i]:
                        entry_price = df["Close"].iloc[i + 1]
                        in_position = True
                    elif in_position:
                        if df["Low"].iloc[i+1] <= df["PSAR"].iloc[i]:
                            exit_price = df["PSAR"].iloc[i]
                            trades.append((exit_price - entry_price) / entry_price * 100)
                            in_position = False
                
                returns = np.array(trades)

                if len(returns) > 0:
                    equity_curve = initial_capital * (1 + returns / 100).cumprod()
                    win_rate = len(returns[returns > 0]) / len(returns)
                    loss_returns = returns[returns <= 0]
                    profit_factor = sum(returns[returns > 0]) / abs(sum(loss_returns)) if len(loss_returns) > 0 and sum(loss_returns) != 0 else 9.9
                    max_dd = np.max((np.maximum.accumulate(equity_curve) - equity_curve) / np.maximum.accumulate(equity_curve) * 100)
                    
                    st.subheader("📈 Performans Özeti")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Toplam İşlem", len(returns))
                    c2.metric("Başarı Oranı", f"%{win_rate*100:.1f}")
                    c3.metric("Profit Factor", f"{profit_factor:.2f}")
                    
                    c4, c5, c6 = st.columns(3)
                    c4.metric("Max Drawdown", f"-%{max_dd:.2f}")
                    c5.metric("Beklenti (Edge)", f"%{np.mean(returns):.2f}")
                    c6.metric("Final Portföy", f"${equity_curve[-1]:,.0f}")

                    st.divider()
                    st.subheader("🎲 Monte Carlo Risk Analizi (1000 Simülasyon)")
                    
                    fig, ax = plt.subplots(figsize=(10, 4))
                    fig.patch.set_facecolor('#0e1117')
                    ax.set_facecolor('#0e1117')
                    
                    mc_final_vals = []
                    for _ in range(1000):
                        sim_rets = np.random.choice(returns, size=len(returns), replace=True)
                        sim_curve = initial_capital * (1 + sim_rets / 100).cumprod()
                        ax.plot(sim_curve, color='#4A90E2', alpha=0.05, linewidth=0.5)
                        mc_final_vals.append(sim_curve[-1])
                    
                    ax.axhline(y=initial_capital, color='red', linestyle='--', alpha=0.5)
                    ax.tick_params(colors='white')
                    st.pyplot(fig)

                    st.info(f"💡 **Medyan Sonuç:** Portföyün ulaşması en muhtemel değer: **${np.median(mc_final_vals):,.2f}**")
                else:
                    st.warning("🧐 Seçilen kriterlerde hiç işlem gerçekleşmedi.")
    except Exception as e:
        st.error(f"Sistem Hatası: {str(e)}")
else:
    st.info("👈 Başlamak için yan menüden (Sidebar) 'Analizi Başlat'a basın.")