import yfinance as yf
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

VN30_TICKERS = ["HPG.VN", "FPT.VN", "VNM.VN"] 
START_DATE = "2022-01-01"
END_DATE = "2026-01-01"

def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

def create_folders():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/plots", exist_ok=True) 
    log("Đã kiểm tra/tạo hệ thống thư mục.")

def download_ticker_data(ticker):
    log(f"Đang tải dữ liệu: {ticker}...")
    try:
        df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
        if df.empty:
            log(f"Cảnh báo: Không có dữ liệu cho {ticker}")
            return None
        # Lưu file thô
        df.to_csv(f"data/raw/{ticker}_raw.csv")
        return df
    except Exception as e:
        log(f"Lỗi tải {ticker}: {e}")
        return None

def engineer_features(df):
    df = df.copy()
    
    # 1. Log Returns
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # 2. RSI (14)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 3. Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # 4. Target (Nhãn dự đoán: 1 nếu giá mai tăng, 0 nếu giảm)
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    return df

def visualize_data(df, ticker):
    plt.figure(figsize=(14, 8))
    
    # Biểu đồ 1: Giá và đường trung bình (SMA)
    plt.subplot(2, 1, 1)
    plt.plot(df.index, df['Close'], label='Close Price', color='blue', alpha=0.6)
    plt.plot(df.index, df['SMA_20'], label='SMA 20', color='orange', linestyle='--')
    plt.plot(df.index, df['SMA_50'], label='SMA 50', color='green', linestyle='--')
    plt.title(f'{ticker} - Price Trend Analysis')
    plt.ylabel('Price (VND)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Biểu đồ 2: RSI 
    plt.subplot(2, 1, 2)
    plt.plot(df.index, df['RSI'], label='RSI (14)', color='purple')
    plt.axhline(70, color='red', linestyle='--', linewidth=0.5, label='Overbought (70)')
    plt.axhline(30, color='green', linestyle='--', linewidth=0.5, label='Oversold (30)')
    plt.title('Relative Strength Index (RSI)')
    plt.ylabel('RSI Value')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Lưu ảnh
    image_path = f"data/plots/{ticker}_analysis.png"
    plt.tight_layout()
    plt.savefig(image_path)
    plt.close() # Đóng biểu đồ để giải phóng bộ nhớ
    
    return image_path

def clean_and_normalize(df, ticker):
    """Làm sạch và Chuẩn hóa dữ liệu cho AI"""
    # Xóa NaN
    df.dropna(inplace=True)
    
    # Chọn features
    feature_cols = ['Close', 'Volume', 'Log_Return', 'RSI', 'SMA_20', 'SMA_50']
    
    # Chuẩn hóa MinMax [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled = pd.DataFrame(scaler.fit_transform(df[feature_cols]), 
                             columns=feature_cols, 
                             index=df.index)
    
    df_scaled['Target'] = df['Target']
    return df_scaled

# --- HÀM MAIN ---

def main():
    log("XỬ LÝ DỮ LIỆU...")
    create_folders()
    
    success_count = 0
    
    for ticker in VN30_TICKERS:
        # 1. Thu thập
        raw_df = download_ticker_data(ticker)
        if raw_df is None: continue
            
        # 2. Tạo Features
        feature_df = engineer_features(raw_df)
        
        # 3. Trực quan hóa
        img_path = visualize_data(feature_df, ticker)
        log(f"Vẽ biểu đồ phân tích: {img_path}")
        
        # 4. Làm sạch & Chuẩn hóa
        final_df = clean_and_normalize(feature_df, ticker)
        
        # 5. Lưu kết quả
        save_path = f"data/processed/{ticker}_processed.csv"
        final_df.to_csv(save_path)
        
        log(f"Xử lý xong {ticker}. Dữ liệu AI đã lưu tại: {save_path}")
        success_count += 1
        
    log(f"Đã xử lý {success_count}/{len(VN30_TICKERS)} mã.")

if __name__ == "__main__":
    main()