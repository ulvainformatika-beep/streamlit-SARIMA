import io
import re
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ============================================================
# KONFIGURASI AWAL
# ============================================================

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Dashboard SARIMA PMB Universitas Adzkia",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
LOGO_PATH = BASE_DIR / "logo_adzkia.png"

BULAN_MAP = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

BULAN_AKTIF = [6, 7, 8]
TAHUN_AWAL = 2021
TAHUN_AKHIR = 2025

ORDER_FINAL = (0, 1, 2)
SEASONAL_ORDER_FINAL = (1, 0, 0, 3)

CANDIDATE_MODELS = [
    ((0, 1, 0), (1, 0, 0, 3)),
    ((0, 1, 2), (1, 0, 0, 3)),
    ((1, 1, 2), (1, 0, 0, 3)),
    ((2, 1, 0), (1, 0, 0, 3)),
    ((2, 1, 1), (1, 0, 0, 3)),
]


# ============================================================
# CSS TAMPILAN DASHBOARD
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #f5f8fc;
    }

    header[data-testid="stHeader"] {
        background: rgba(245, 248, 252, 0.96) !important;
        border-bottom: 1px solid #d9e6f2;
    }

    .block-container {
        padding-top: 4rem !important;
        padding-left: 2rem;
        padding-right: 2rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #002b5c 0%, #003f88 55%, #001d3d 100%);
    }

    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-weight: 900 !important;
        font-size: 17px !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 10px 11px !important;
        border-radius: 10px !important;
        margin-bottom: 5px !important;
        font-weight: 800 !important;
        transition: 0.2s ease;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.16) !important;
    }

    h1, h2, h3 {
        color: #082f63 !important;
        font-weight: 900 !important;
    }

    p {
        color: #334155 !important;
        line-height: 1.55;
    }

    label {
        color: #0f172a !important;
        font-weight: 800 !important;
    }

    .page-title {
        color: #082f63;
        font-size: 34px;
        font-weight: 900;
        margin-bottom: 6px;
        line-height: 1.25;
    }

    .page-subtitle {
        color: #475569;
        font-size: 17px;
        margin-bottom: 24px;
        line-height: 1.45;
    }

    .summary-card {
        background: #ffffff;
        border: 1px solid #d9e6f2;
        border-radius: 18px;
        padding: 20px;
        min-height: 125px;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
    }

    .summary-icon {
        font-size: 24px;
        margin-bottom: 8px;
    }

    .summary-label {
        color: #334155;
        font-size: 14px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .summary-value {
        color: #0f172a;
        font-size: 25px;
        font-weight: 900;
        line-height: 1.25;
        overflow-wrap: break-word;
    }

    .summary-note {
        color: #64748b;
        font-size: 12px;
        margin-top: 8px;
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stPlotlyChart"] {
        background: #ffffff;
        border: 1px solid #d9e6f2;
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
    }

    section[data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 2px dashed #93c5fd !important;
        border-radius: 16px !important;
        padding: 22px !important;
    }

    section[data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(135deg, #0b63ce, #0f8bff) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 800 !important;
    }

    div.stButton > button {
        background: linear-gradient(135deg, #0b63ce, #0f8bff) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.35rem !important;
        font-weight: 850 !important;
    }

    div.stDownloadButton > button {
        background: #ffffff !important;
        color: #0b63ce !important;
        border: 1px solid #bfdbfe !important;
        border-radius: 10px !important;
        font-weight: 800 !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #b8cce0 !important;
        border-radius: 12px !important;
        min-height: 45px !important;
    }

    div[data-baseweb="select"] * {
        color: #0f172a !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FUNGSI TAMPILAN
# ============================================================

def tampilkan_header(judul, subjudul=None):
    st.markdown(f'<div class="page-title">{judul}</div>', unsafe_allow_html=True)

    if subjudul:
        st.markdown(f'<div class="page-subtitle">{subjudul}</div>', unsafe_allow_html=True)


def kartu_ringkasan(label, value, icon="📊", note=None):
    note_html = f'<div class="summary-note">{note}</div>' if note else ""

    st.markdown(
        f"""
        <div class="summary-card">
            <div class="summary-icon">{icon}</div>
            <div class="summary-label">{label}</div>
            <div class="summary-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def tampilkan_kotak_mulai():
    st.info("Please upload the Excel file first, then click Process Data.")


def tampilkan_logo_sidebar():
    col_logo, col_text = st.columns([1, 2.4], gap="small")

    with col_logo:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=58)
        else:
            st.markdown(
                """
                <div style="
                    width:58px;
                    height:58px;
                    border-radius:50%;
                    background:rgba(255,255,255,0.18);
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-weight:900;
                    color:white;">
                    UA
                </div>
                """,
                unsafe_allow_html=True
            )

    with col_text:
        st.markdown(
            """
            <div style="font-size:16px;font-weight:900;color:white;margin-top:6px;">
                Universitas Adzkia
            </div>
            <div style="font-size:11px;color:#dbeafe;">
                SARIMA Student Interest Dashboard
            </div>
            """,
            unsafe_allow_html=True
        )


def plotly_layout(fig, title=None, xaxis_title=None, yaxis_title=None):
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=15),
        title_font=dict(color="#082f63", size=20),
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            font=dict(color="#0f172a", size=13)
        ),
        margin=dict(l=45, r=35, t=90, b=50),
        hoverlabel=dict(
            bgcolor="#ffffff",
            font_size=14,
            font_color="#0f172a"
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#cbd5e1",
        tickfont=dict(color="#0f172a", size=13),
        title_font=dict(color="#0f172a", size=14)
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#cbd5e1",
        tickfont=dict(color="#0f172a", size=13),
        title_font=dict(color="#0f172a", size=14)
    )

    return fig


def format_label_angka(data, desimal=0):
    hasil = []

    for nilai in data:
        if pd.isna(nilai):
            hasil.append("")
        else:
            if desimal == 0:
                teks = f"{int(round(float(nilai))):,}".replace(",", ".")
            else:
                teks = f"{float(nilai):,.{desimal}f}"
                teks = teks.replace(",", "X").replace(".", ",").replace("X", ".")
            hasil.append(teks)

    return hasil


def atur_label_grafik(fig, posisi="top center"):
    args = dict(
        textfont=dict(
            size=14,
            color="#0f172a",
            family="Arial Black"
        ),
        texttemplate="<b>%{text}</b>",
        cliponaxis=False
    )

    if posisi is not None:
        args["textposition"] = posisi

    fig.update_traces(**args)

    fig.update_layout(
        margin=dict(l=45, r=35, t=100, b=55),
        uniformtext_minsize=12,
        uniformtext_mode="show"
    )

    return fig


def tambah_padding_y(fig, data, persen=0.18):
    try:
        nilai = pd.Series(data).dropna().astype(float)

        if nilai.empty:
            return fig

        nilai_maks = nilai.max()
        nilai_min = nilai.min()

        if nilai_maks == nilai_min:
            fig.update_yaxes(range=[0, nilai_maks + 10])
        else:
            jarak = nilai_maks - nilai_min
            fig.update_yaxes(range=[max(0, nilai_min - jarak * 0.12), nilai_maks + jarak * persen])

        return fig

    except Exception:
        return fig


# ============================================================
# FUNGSI UMUM
# ============================================================

def bersihkan_nama_kolom(nama):
    nama = str(nama).strip().lower()
    nama = re.sub(r"\s+", "_", nama)
    nama = nama.replace("-", "_")
    return nama


def standarisasi_prodi(x):
    teks = str(x).strip()
    teks_lower = re.sub(r"\s+", " ", teks.lower())

    mapping = {
        "pg-paud": "PG-PAUD",
        "pg paud": "PG-PAUD",
        "pgpaud": "PG-PAUD",
        "pgsd": "PGSD",
        "pg-sd": "PGSD",
        "pg sd": "PGSD",
        "pbi": "PBI",
        "pendidikan bahasa inggris": "PBI",
        "t. informatika": "Informatika",
        "teknik informatika": "Informatika",
        "informatika": "Informatika",
        "sistem informasi": "Sistem Informasi",
        "teknik industri": "Teknik Industri",
        "gizi": "Gizi",
        "agribisnis": "Agribisnis",
        "manajemen ritel": "Manajemen Ritel",
        "matematika": "Pendidikan Matematika",
        "pendidikan matematika": "Pendidikan Matematika",
        "pend. matematika": "Pendidikan Matematika",
        "pend matematika": "Pendidikan Matematika",
        "pendidikan fisika": "Pendidikan Fisika",
        "kewirausahaan": "Kewirausahaan",
        "teknik sipil": "Teknik Sipil",
        "pendidikan khusus": "Pendidikan Khusus",
        "hukum bisnis": "Hukum Bisnis",
        "dkv": "DKV",
        "desain komunikasi visual": "DKV",
    }

    return mapping.get(teks_lower, teks.title())


def hitung_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = y_true != 0

    if mask.sum() == 0:
        return np.nan

    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def to_excel_bytes(df):
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")

    return output.getvalue()


def tombol_download_excel(df, nama_file, label):
    st.download_button(
        label=label,
        data=to_excel_bytes(df),
        file_name=nama_file,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


def data_kosong():
    return {
        "data_bersih": pd.DataFrame(),
        "monthly_data": pd.DataFrame(),
        "rekap_tahun": pd.DataFrame(),
        "rekap_bulan": pd.DataFrame(),
        "rekap_prodi": pd.DataFrame(),
        "evaluasi_model": pd.DataFrame(),
        "evaluasi_detail": pd.DataFrame(),
        "hasil_prediksi_2026": pd.DataFrame(),
        "forecast_prodi_2026": pd.DataFrame(),
        "uji_adf": pd.DataFrame(),
        "kandidat_model": pd.DataFrame(),
        "diagnostik_residual": pd.DataFrame(),
    }


def buat_zip_semua_hasil(hasil):
    output = io.BytesIO()

    daftar_file = {
        "data_bersih.xlsx": hasil["data_bersih"],
        "monthly_data.xlsx": hasil["monthly_data"],
        "rekap_tahun.xlsx": hasil["rekap_tahun"],
        "rekap_bulan.xlsx": hasil["rekap_bulan"],
        "rekap_prodi.xlsx": hasil["rekap_prodi"],
        "hasil_prediksi_2026.xlsx": hasil["hasil_prediksi_2026"],
        "forecast_prodi_2026.xlsx": hasil["forecast_prodi_2026"],
        "evaluasi_model.xlsx": hasil["evaluasi_model"],
        "evaluasi_detail.xlsx": hasil["evaluasi_detail"],
    }

    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for nama_file, df in daftar_file.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                zf.writestr(nama_file, to_excel_bytes(df))

    output.seek(0)
    return output.getvalue()


# ============================================================
# FUNGSI MODEL DAN OLAH DATA
# ============================================================

def cari_kolom_tanggal(df):
    kandidat = [c for c in df.columns if "tanggal" in c]

    if not kandidat:
        kandidat = [c for c in df.columns if "date" in c]

    return kandidat[0] if kandidat else None


def siapkan_grid_bulanan():
    tahun_list = list(range(TAHUN_AWAL, TAHUN_AKHIR + 1))

    grid = pd.MultiIndex.from_product(
        [tahun_list, BULAN_AKTIF],
        names=["tahun", "bulan"]
    ).to_frame(index=False)

    grid["bulan_nama"] = grid["bulan"].map(BULAN_MAP)
    grid["periode"] = grid["bulan_nama"] + " " + grid["tahun"].astype(str)
    grid["periode_ke"] = range(1, len(grid) + 1)

    return grid


def uji_adf_ringkas(series, nama_data):
    series = pd.Series(series).dropna()

    if len(series) < 4 or series.nunique() <= 1:
        return {
            "data": nama_data,
            "adf_statistic": np.nan,
            "p_value": np.nan,
            "kesimpulan": "Data tidak cukup untuk uji ADF",
        }

    try:
        hasil = adfuller(series, autolag="AIC")
        p_value = hasil[1]

        return {
            "data": nama_data,
            "adf_statistic": round(hasil[0], 4),
            "p_value": p_value,
            "kesimpulan": "Stasioner" if p_value < 0.05 else "Belum stasioner",
        }

    except Exception:
        return {
            "data": nama_data,
            "adf_statistic": np.nan,
            "p_value": np.nan,
            "kesimpulan": "Uji ADF gagal dijalankan",
        }


def buat_uji_adf(y):
    hasil = []

    hasil.append(uji_adf_ringkas(y, "Data awal"))

    y_diff = pd.Series(y).diff().dropna()
    hasil.append(uji_adf_ringkas(y_diff, "Differencing pertama"))

    return pd.DataFrame(hasil)


def evaluasi_kandidat_model(train, test):
    rows = []

    for order, seasonal_order in CANDIDATE_MODELS:
        try:
            model = SARIMAX(
                train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fit_model = model.fit(disp=False)
            pred = fit_model.get_forecast(steps=len(test)).predicted_mean
            pred = np.maximum(np.asarray(pred, dtype=float), 0)

            mae = mean_absolute_error(test, pred)
            mse = mean_squared_error(test, pred)
            rmse = np.sqrt(mse)
            mape = hitung_mape(test, pred)

            rows.append({
                "model_sarima": f"SARIMA{order}{seasonal_order}",
                "AIC": round(fit_model.aic, 2),
                "BIC": round(fit_model.bic, 2),
                "MAE": round(mae, 2),
                "MSE": round(mse, 2),
                "RMSE": round(rmse, 2),
                "MAPE (%)": round(mape, 2),
                "status": "Berhasil",
            })

        except Exception as error:
            rows.append({
                "model_sarima": f"SARIMA{order}{seasonal_order}",
                "AIC": np.nan,
                "BIC": np.nan,
                "MAE": np.nan,
                "MSE": np.nan,
                "RMSE": np.nan,
                "MAPE (%)": np.nan,
                "status": f"Gagal: {error}",
            })

    return pd.DataFrame(rows)


def buat_diagnostik_residual(fit_model):
    try:
        residual = pd.Series(fit_model.resid).dropna()

        if len(residual) < 3:
            return pd.DataFrame()

        lag = min(3, len(residual) - 1)

        hasil = acorr_ljungbox(
            residual,
            lags=[lag],
            return_df=True
        ).reset_index()

        hasil = hasil.rename(
            columns={
                "index": "lag",
                "lb_stat": "lb_statistic",
                "lb_pvalue": "p_value",
            }
        )

        hasil["kesimpulan"] = np.where(
            hasil["p_value"] > 0.05,
            "Residual acak",
            "Residual masih memiliki autokorelasi"
        )

        return hasil

    except Exception:
        return pd.DataFrame()


def buat_model_sarima(monthly_data):
    if monthly_data.empty or len(monthly_data) < 6:
        return {
            "evaluasi_model": pd.DataFrame(),
            "evaluasi_detail": pd.DataFrame(),
            "hasil_prediksi_2026": pd.DataFrame(),
            "uji_adf": pd.DataFrame(),
            "kandidat_model": pd.DataFrame(),
            "diagnostik_residual": pd.DataFrame(),
        }

    y = monthly_data["jumlah_pendaftar"].astype(float).copy()
    y.index = monthly_data["periode_ke"].astype(int)

    split_index = int(len(y) * 0.8)
    split_index = max(1, min(split_index, len(y) - 1))

    train = y.iloc[:split_index]
    test = y.iloc[split_index:]

    uji_adf = buat_uji_adf(y)
    kandidat_model = evaluasi_kandidat_model(train, test)

    try:
        model_train = SARIMAX(
            train,
            order=ORDER_FINAL,
            seasonal_order=SEASONAL_ORDER_FINAL,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fit_train = model_train.fit(disp=False)

        pred_test = fit_train.get_forecast(steps=len(test)).predicted_mean
        pred_test = np.maximum(np.asarray(pred_test, dtype=float), 0)

        mae = mean_absolute_error(test, pred_test)
        mse = mean_squared_error(test, pred_test)
        rmse = np.sqrt(mse)
        mape = hitung_mape(test, pred_test)

        test_values = test.to_numpy(dtype=float)
        error = test_values - pred_test
        absolute_error = np.abs(error)
        squared_error = error ** 2

        ape = np.zeros_like(test_values, dtype=float)
        mask = test_values != 0
        ape[mask] = absolute_error[mask] / test_values[mask] * 100

        evaluasi_detail = pd.DataFrame({
            "periode": monthly_data["periode"].iloc[split_index:].values,
            "aktual": test_values.astype(int),
            "prediksi": np.round(pred_test, 2),
            "error": np.round(error, 2),
            "absolute_error": np.round(absolute_error, 2),
            "squared_error": np.round(squared_error, 2),
            "ape_persen": np.round(ape, 2),
        })

        evaluasi_model = pd.DataFrame({
            "metrik": ["MAE", "MSE", "RMSE", "MAPE"],
            "nilai": [
                round(mae, 2),
                round(mse, 2),
                round(rmse, 2),
                round(mape, 2)
            ],
            "keterangan": [
                "Rata-rata kesalahan absolut",
                "Rata-rata kuadrat kesalahan",
                "Akar dari MSE",
                "Rata-rata kesalahan dalam persentase",
            ],
        })

        diagnostik_residual = buat_diagnostik_residual(fit_train)

        model_full = SARIMAX(
            y,
            order=ORDER_FINAL,
            seasonal_order=SEASONAL_ORDER_FINAL,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fit_full = model_full.fit(disp=False)

        forecast_2026 = fit_full.get_forecast(steps=3).predicted_mean
        forecast_2026 = np.maximum(np.asarray(forecast_2026, dtype=float), 0)

    except Exception:
        nilai_fallback = np.asarray(y.tail(3), dtype=float)

        pred_test = np.resize(nilai_fallback, len(test)) if len(test) > 0 else np.array([])
        test_values = test.to_numpy(dtype=float)

        error = test_values - pred_test
        absolute_error = np.abs(error)
        squared_error = error ** 2

        ape = np.zeros_like(test_values, dtype=float)
        mask = test_values != 0
        ape[mask] = absolute_error[mask] / test_values[mask] * 100

        evaluasi_detail = pd.DataFrame({
            "periode": monthly_data["periode"].iloc[split_index:].values,
            "aktual": test_values.astype(int),
            "prediksi": np.round(pred_test, 2),
            "error": np.round(error, 2),
            "absolute_error": np.round(absolute_error, 2),
            "squared_error": np.round(squared_error, 2),
            "ape_persen": np.round(ape, 2),
        })

        evaluasi_model = pd.DataFrame({
            "metrik": ["MAE", "MSE", "RMSE", "MAPE"],
            "nilai": [
                round(mean_absolute_error(test_values, pred_test), 2),
                round(mean_squared_error(test_values, pred_test), 2),
                round(np.sqrt(mean_squared_error(test_values, pred_test)), 2),
                round(hitung_mape(test_values, pred_test), 2),
            ],
            "keterangan": [
                "Fallback data historis terakhir",
                "Fallback data historis terakhir",
                "Fallback data historis terakhir",
                "Fallback data historis terakhir",
            ],
        })

        diagnostik_residual = pd.DataFrame()
        forecast_2026 = nilai_fallback

    hasil_prediksi_2026 = pd.DataFrame({
        "periode": ["Juni 2026", "Juli 2026", "Agustus 2026"],
        "prediksi_jumlah_pendaftar": np.round(forecast_2026).astype(int),
    })

    hasil_prediksi_2026["total_prediksi_2026"] = hasil_prediksi_2026[
        "prediksi_jumlah_pendaftar"
    ].sum()

    return {
        "evaluasi_model": evaluasi_model,
        "evaluasi_detail": evaluasi_detail,
        "hasil_prediksi_2026": hasil_prediksi_2026,
        "uji_adf": uji_adf,
        "kandidat_model": kandidat_model,
        "diagnostik_residual": diagnostik_residual,
    }


def buat_forecast_prodi(df_aktif):
    if df_aktif.empty:
        return pd.DataFrame()

    tahun_list = list(range(TAHUN_AWAL, TAHUN_AKHIR + 1))
    prodi_list = sorted(df_aktif["program_studi"].dropna().unique())

    grid = pd.MultiIndex.from_product(
        [prodi_list, tahun_list, BULAN_AKTIF],
        names=["program_studi", "tahun", "bulan"]
    ).to_frame(index=False)

    grid["bulan_nama"] = grid["bulan"].map(BULAN_MAP)

    hitung_prodi = (
        df_aktif
        .groupby(["program_studi", "tahun", "bulan"])
        .size()
        .reset_index(name="jumlah_pendaftar")
    )

    prodi_monthly = grid.merge(
        hitung_prodi,
        on=["program_studi", "tahun", "bulan"],
        how="left"
    )

    prodi_monthly["jumlah_pendaftar"] = prodi_monthly["jumlah_pendaftar"].fillna(0)
    prodi_monthly = prodi_monthly.sort_values(["program_studi", "tahun", "bulan"])

    rows = []

    for prodi in prodi_list:
        data_p = prodi_monthly[prodi_monthly["program_studi"] == prodi].copy()

        series_p = data_p["jumlah_pendaftar"].astype(float)
        series_p.index = range(1, len(series_p) + 1)

        try:
            if series_p.sum() >= 10 and len(series_p) >= 12:
                model_p = SARIMAX(
                    series_p,
                    order=ORDER_FINAL,
                    seasonal_order=SEASONAL_ORDER_FINAL,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )

                fit_p = model_p.fit(disp=False)

                pred_p = fit_p.get_forecast(steps=3).predicted_mean
                pred_p = np.maximum(np.asarray(pred_p, dtype=float), 0)

                metode = "SARIMA per program studi"

            else:
                pred_p = np.asarray(series_p.tail(3), dtype=float)
                metode = "Data historis terakhir"

        except Exception:
            pred_p = np.asarray(series_p.tail(3), dtype=float)
            metode = "Data historis terakhir"

        for periode, nilai in zip(["Juni 2026", "Juli 2026", "Agustus 2026"], pred_p):
            rows.append({
                "program_studi": prodi,
                "periode": periode,
                "prediksi_jumlah_pendaftar": int(round(max(float(nilai), 0))),
                "metode": metode,
            })

    return pd.DataFrame(rows)


def klasifikasi_tren(row, tahun_cols):
    nilai = [row[tahun] for tahun in tahun_cols]

    if nilai[-1] > nilai[0] and nilai[-1] >= nilai[-2]:
        return "Meningkat"

    if nilai[-1] < nilai[-2]:
        return "Fluktuatif menurun"

    if nilai[-1] >= nilai[-2]:
        return "Cenderung meningkat"

    return "Fluktuatif"


def olah_dataset_excel(df):
    df = df.copy()
    df.columns = [bersihkan_nama_kolom(c) for c in df.columns]

    if "jurusan" in df.columns and "program_studi" not in df.columns:
        df = df.rename(columns={"jurusan": "program_studi"})

    if "program_studi" not in df.columns:
        kandidat_prodi = [
            c for c in df.columns
            if "prodi" in c or "program" in c or "jurusan" in c
        ]

        if kandidat_prodi:
            df = df.rename(columns={kandidat_prodi[0]: "program_studi"})

    if "program_studi" not in df.columns:
        raise ValueError("Kolom program_studi atau jurusan tidak ditemukan.")

    if "tanggal_pendaftar" not in df.columns:
        kolom_tanggal = cari_kolom_tanggal(df)

        if kolom_tanggal is None:
            raise ValueError("Kolom tanggal pendaftar tidak ditemukan.")

        df = df.rename(columns={kolom_tanggal: "tanggal_pendaftar"})

    df["tanggal_pendaftar"] = pd.to_datetime(
        df["tanggal_pendaftar"],
        errors="coerce"
    )

    df = df.dropna(subset=["tanggal_pendaftar"])
    df = df.drop_duplicates()

    df["tahun"] = df["tanggal_pendaftar"].dt.year
    df["bulan"] = df["tanggal_pendaftar"].dt.month
    df["bulan_nama"] = df["bulan"].map(BULAN_MAP)
    df["program_studi"] = df["program_studi"].apply(standarisasi_prodi)

    df_aktif = df[
        (df["bulan"].isin(BULAN_AKTIF)) &
        (df["tahun"].between(TAHUN_AWAL, TAHUN_AKHIR))
    ].copy()

    if df_aktif.empty:
        raise ValueError(
            "Data bulan aktif Juni, Juli, dan Agustus periode 2021 sampai 2025 tidak ditemukan."
        )

    data_bersih = df_aktif[
        ["tanggal_pendaftar", "tahun", "bulan", "bulan_nama", "program_studi"]
    ].copy()

    data_bersih = data_bersih.sort_values("tanggal_pendaftar")

    grid_bulanan = siapkan_grid_bulanan()

    hitung_bulanan = (
        df_aktif
        .groupby(["tahun", "bulan"])
        .size()
        .reset_index(name="jumlah_pendaftar")
    )

    monthly_data = grid_bulanan.merge(
        hitung_bulanan,
        on=["tahun", "bulan"],
        how="left"
    )

    monthly_data["jumlah_pendaftar"] = (
        monthly_data["jumlah_pendaftar"]
        .fillna(0)
        .astype(int)
    )

    monthly_data["bulan_nama"] = monthly_data["bulan"].map(BULAN_MAP)
    monthly_data["periode"] = monthly_data["bulan_nama"] + " " + monthly_data["tahun"].astype(str)
    monthly_data["periode_ke"] = range(1, len(monthly_data) + 1)

    rekap_tahun = (
        monthly_data
        .groupby("tahun")["jumlah_pendaftar"]
        .sum()
        .reset_index()
        .sort_values("tahun")
    )

    rekap_tahun["pertumbuhan_persen"] = (
        rekap_tahun["jumlah_pendaftar"]
        .pct_change() * 100
    ).round(2)

    rekap_bulan = monthly_data.pivot_table(
        index="tahun",
        columns="bulan_nama",
        values="jumlah_pendaftar",
        aggfunc="sum",
        fill_value=0
    ).reset_index()

    for bulan in ["Juni", "Juli", "Agustus"]:
        if bulan not in rekap_bulan.columns:
            rekap_bulan[bulan] = 0

    rekap_bulan = rekap_bulan[["tahun", "Juni", "Juli", "Agustus"]]
    rekap_bulan["total"] = rekap_bulan[["Juni", "Juli", "Agustus"]].sum(axis=1)

    rekap_prodi = (
        df_aktif
        .groupby(["program_studi", "tahun"])
        .size()
        .reset_index(name="jumlah_pendaftar")
    )

    rekap_prodi_pivot = rekap_prodi.pivot_table(
        index="program_studi",
        columns="tahun",
        values="jumlah_pendaftar",
        aggfunc="sum",
        fill_value=0
    ).reset_index()

    tahun_cols = list(range(TAHUN_AWAL, TAHUN_AKHIR + 1))

    for tahun in tahun_cols:
        if tahun not in rekap_prodi_pivot.columns:
            rekap_prodi_pivot[tahun] = 0

    rekap_prodi_pivot["total_2021_2025"] = (
        rekap_prodi_pivot[tahun_cols]
        .sum(axis=1)
    )

    total_semua = rekap_prodi_pivot["total_2021_2025"].sum()

    rekap_prodi_pivot["persentase"] = np.where(
        total_semua > 0,
        (rekap_prodi_pivot["total_2021_2025"] / total_semua * 100).round(2),
        0
    )

    rekap_prodi_pivot["pola_tren"] = rekap_prodi_pivot.apply(
        lambda row: klasifikasi_tren(row, tahun_cols),
        axis=1
    )

    hasil_model = buat_model_sarima(monthly_data)
    forecast_prodi_2026 = buat_forecast_prodi(df_aktif)

    if not forecast_prodi_2026.empty:
        total_prediksi_prodi = (
            forecast_prodi_2026
            .groupby("program_studi")["prediksi_jumlah_pendaftar"]
            .sum()
            .reset_index(name="prediksi_2026")
        )

        rekap_prodi_pivot = rekap_prodi_pivot.merge(
            total_prediksi_prodi,
            on="program_studi",
            how="left"
        )

        rekap_prodi_pivot["prediksi_2026"] = (
            rekap_prodi_pivot["prediksi_2026"]
            .fillna(0)
            .astype(int)
        )

        total_prediksi = rekap_prodi_pivot["prediksi_2026"].sum()

        rekap_prodi_pivot["persentase_prediksi_2026"] = np.where(
            total_prediksi > 0,
            (rekap_prodi_pivot["prediksi_2026"] / total_prediksi * 100).round(2),
            0
        )

    else:
        rekap_prodi_pivot["prediksi_2026"] = 0
        rekap_prodi_pivot["persentase_prediksi_2026"] = 0

    rekap_prodi_pivot = rekap_prodi_pivot.sort_values(
        "total_2021_2025",
        ascending=False
    )

    hasil = data_kosong()

    hasil.update({
        "data_bersih": data_bersih,
        "monthly_data": monthly_data,
        "rekap_tahun": rekap_tahun,
        "rekap_bulan": rekap_bulan,
        "rekap_prodi": rekap_prodi_pivot,
        "forecast_prodi_2026": forecast_prodi_2026,
    })

    hasil.update(hasil_model)

    return hasil


# ============================================================
# SESSION STATE
# ============================================================

if "hasil_proses" not in st.session_state:
    st.session_state["hasil_proses"] = data_kosong()

hasil = st.session_state["hasil_proses"]

data_bersih = hasil["data_bersih"]
monthly_data = hasil["monthly_data"]
rekap_tahun = hasil["rekap_tahun"]
rekap_bulan = hasil["rekap_bulan"]
rekap_prodi = hasil["rekap_prodi"]
evaluasi_model = hasil["evaluasi_model"]
evaluasi_detail = hasil["evaluasi_detail"]
hasil_prediksi_2026 = hasil["hasil_prediksi_2026"]
forecast_prodi_2026 = hasil["forecast_prodi_2026"]
uji_adf = hasil["uji_adf"]
kandidat_model = hasil["kandidat_model"]
diagnostik_residual = hasil["diagnostik_residual"]


# ============================================================
# SIDEBAR
# ============================================================

MENU_MAP = {
    "🏠 Home": "Home",
    "📊 Historical Data": "Historical Data",
    "📈 Trend Analysis": "Trend Analysis",
    "🔮 Forecasting": "Forecasting",
}

with st.sidebar:
    tampilkan_logo_sidebar()

    st.markdown("### Navigation")

    menu_label = st.radio(
        "Navigation",
        list(MENU_MAP.keys()),
        label_visibility="collapsed"
    )

    menu = MENU_MAP[menu_label]

    st.divider()
    st.markdown("### Information")

    if not data_bersih.empty:
        st.success("Data status: available")
        st.write(f"Active data: {len(data_bersih)} rows")
    else:
        st.warning("Data status: not available")
        st.write("Upload an Excel file on the Home page to start analysis.")


# ============================================================
# HOME
# ============================================================

if menu == "Home":
    tampilkan_header(
        "SARIMA Student Interest Forecasting Dashboard",
        "Universitas Adzkia new student admission data analysis and forecasting."
    )

    st.markdown("### Upload Excel Data")

    uploaded_file = st.file_uploader(
        "Upload new student admission data from 2021 to 2025",
        type=["xlsx", "xls"]
    )

    col_upload1, col_upload2 = st.columns([1, 3])

    with col_upload1:
        proses = st.button("Process Data")

    with col_upload2:
        st.caption("Upload the Excel file, then click Process Data to display the analysis results.")

    if proses:
        if uploaded_file is None:
            st.warning("Please upload the Excel file first.")
        else:
            try:
                df_upload = pd.read_excel(uploaded_file)
                st.session_state["hasil_proses"] = olah_dataset_excel(df_upload)
                st.success("Data processed successfully. The dashboard has been updated.")
                st.rerun()
            except Exception as error:
                st.error(f"Data processing failed: {error}")

    st.divider()

    if data_bersih.empty:
        tampilkan_kotak_mulai()
    else:
        total_data = len(data_bersih)
        jumlah_prodi = data_bersih["program_studi"].nunique()

        periode_awal = str(monthly_data["periode"].iloc[0])
        periode_akhir = str(monthly_data["periode"].iloc[-1])

        total_prediksi = int(
            hasil_prediksi_2026["prediksi_jumlah_pendaftar"].sum()
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            kartu_ringkasan(
                "Total Data",
                f"{total_data:,}".replace(",", "."),
                "📁",
                "Active data rows"
            )

        with col2:
            kartu_ringkasan(
                "Study Programs",
                jumlah_prodi,
                "🎓",
                "Total study programs"
            )

        with col3:
            kartu_ringkasan(
                "Data Period",
                f"{periode_awal} to {periode_akhir}",
                "📅",
                "Historical period"
            )

        with col4:
            kartu_ringkasan(
                "Forecast 2026",
                f"{total_prediksi:,}".replace(",", "."),
                "📈",
                "Total predicted applicants"
            )

        st.markdown("### Applicant Trend Chart 2021 to 2025")

        data_grafik_tahun = rekap_tahun.copy()
        data_grafik_tahun["label_pendaftar"] = format_label_angka(
            data_grafik_tahun["jumlah_pendaftar"]
        )

        fig_tren = px.line(
            data_grafik_tahun,
            x="tahun",
            y="jumlah_pendaftar",
            text="label_pendaftar",
            markers=True
        )

        fig_tren.update_traces(
            line=dict(color="#0b63ce", width=4),
            marker=dict(size=11, color="#0b63ce", line=dict(width=2, color="#ffffff"))
        )

        fig_tren = plotly_layout(
            fig_tren,
            title="New Student Applicant Trend",
            xaxis_title="Year",
            yaxis_title="Number of Applicants"
        )

        fig_tren = tambah_padding_y(fig_tren, data_grafik_tahun["jumlah_pendaftar"])
        fig_tren = atur_label_grafik(fig_tren, "top center")

        st.plotly_chart(fig_tren, use_container_width=True)

        st.markdown("### Forecasting Chart 2026")

        fig_forecast = go.Figure()

        fig_forecast.add_trace(
            go.Scatter(
                x=hasil_prediksi_2026["periode"],
                y=hasil_prediksi_2026["prediksi_jumlah_pendaftar"],
                text=format_label_angka(
                    hasil_prediksi_2026["prediksi_jumlah_pendaftar"]
                ),
                mode="lines+markers+text",
                textposition="top center",
                name="Forecast 2026",
                line=dict(color="#16a34a", width=4, dash="dash"),
                marker=dict(size=11, color="#16a34a", line=dict(width=2, color="#ffffff"))
            )
        )

        fig_forecast = plotly_layout(
            fig_forecast,
            title="New Student Applicant Forecast 2026",
            xaxis_title="Period",
            yaxis_title="Predicted Applicants"
        )

        fig_forecast = tambah_padding_y(
            fig_forecast,
            hasil_prediksi_2026["prediksi_jumlah_pendaftar"]
        )

        fig_forecast = atur_label_grafik(fig_forecast, "top center")

        st.plotly_chart(fig_forecast, use_container_width=True)
# ============================================================
# HISTORICAL DATA
# ============================================================

elif menu == "Historical Data":
    tampilkan_header(
        "Historical New Student Admission Data",
        "Display historical data based on study program and year filters."
    )

    if data_bersih.empty:
        tampilkan_kotak_mulai()
    else:
        daftar_prodi = ["All Study Programs"] + sorted(data_bersih["program_studi"].unique())
        daftar_tahun = ["All Years"] + sorted(data_bersih["tahun"].unique().tolist())

        col1, col2, col3 = st.columns([2, 2, 1])

        with col1:
            pilih_prodi = st.selectbox("Select Study Program", daftar_prodi)

        with col2:
            pilih_tahun = st.selectbox("Select Year", daftar_tahun)

        data_filter = data_bersih.copy()

        if pilih_prodi != "All Study Programs":
            data_filter = data_filter[data_filter["program_studi"] == pilih_prodi]

        if pilih_tahun != "All Years":
            data_filter = data_filter[data_filter["tahun"] == pilih_tahun]

        tabel_historis = (
            data_filter
            .groupby(["tahun", "bulan", "bulan_nama"])
            .size()
            .reset_index(name="jumlah_pendaftar")
            .sort_values(["tahun", "bulan"])
        )

        with col3:
            st.write("")
            st.write("")

            if not tabel_historis.empty:
                tombol_download_excel(
                    tabel_historis,
                    "historical_data_filtered.xlsx",
                    "Download Data"
                )

        col_tabel, col_grafik = st.columns([1.15, 1])

        with col_tabel:
            st.markdown("### Historical Data Table")
            st.dataframe(tabel_historis, use_container_width=True)

        with col_grafik:
            st.markdown("### Monthly Admission Pattern Chart")

            if not tabel_historis.empty:
                data_grafik_historis = tabel_historis.copy()
                data_grafik_historis["label_pendaftar"] = format_label_angka(
                    data_grafik_historis["jumlah_pendaftar"]
                )

                fig = px.line(
                    data_grafik_historis,
                    x="bulan_nama",
                    y="jumlah_pendaftar",
                    color="tahun",
                    text="label_pendaftar",
                    markers=True
                )

                fig.update_traces(
                    marker=dict(size=10, line=dict(width=2, color="#ffffff")),
                    line=dict(width=3)
                )

                fig = plotly_layout(
                    fig,
                    title="Monthly Admission Pattern",
                    xaxis_title="Month",
                    yaxis_title="Number of Applicants"
                )

                fig = tambah_padding_y(fig, data_grafik_historis["jumlah_pendaftar"])
                fig = atur_label_grafik(fig, "top center")

                st.plotly_chart(fig, use_container_width=True)

            else:
                st.warning("Data is not available for the selected filter.")


# ============================================================
# TREND ANALYSIS
# ============================================================

elif menu == "Trend Analysis":
    tampilkan_header(
        "Study Program Interest Trend Analysis",
        "Select a study program to view its historical trend and 2026 forecast."
    )

    if rekap_prodi.empty:
        tampilkan_kotak_mulai()
    else:
        daftar_prodi = sorted(rekap_prodi["program_studi"].unique())

        pilih_prodi = st.selectbox("Select Study Program", daftar_prodi)

        data_prodi = rekap_prodi[rekap_prodi["program_studi"] == pilih_prodi]

        tahun_cols = [
            c for c in rekap_prodi.columns
            if isinstance(c, int)
        ]

        if not data_prodi.empty:
            pola = data_prodi["pola_tren"].iloc[0]
            total = int(data_prodi["total_2021_2025"].iloc[0])
            persentase = data_prodi["persentase"].iloc[0]
            prediksi_2026 = int(data_prodi["prediksi_2026"].iloc[0])

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                kartu_ringkasan("Trend Pattern", pola, "📈")

            with col2:
                kartu_ringkasan("Total 2021 to 2025", total, "📊")

            with col3:
                kartu_ringkasan("Percentage", f"{persentase}%", "📌")

            with col4:
                kartu_ringkasan("Forecast 2026", prediksi_2026, "🔮")

            data_tren = pd.DataFrame({
                "tahun": tahun_cols,
                "jumlah_pendaftar": [
                    data_prodi[tahun].iloc[0]
                    for tahun in tahun_cols
                ]
            })

            data_tren["label_pendaftar"] = format_label_angka(
                data_tren["jumlah_pendaftar"]
            )

            col_grafik1, col_grafik2 = st.columns(2)

            with col_grafik1:
                st.markdown("### Historical Trend Chart")

                fig_tren = px.line(
                    data_tren,
                    x="tahun",
                    y="jumlah_pendaftar",
                    text="label_pendaftar",
                    markers=True
                )

                fig_tren.update_traces(
                    line=dict(color="#0b63ce", width=4),
                    marker=dict(size=11, color="#0b63ce", line=dict(width=2, color="#ffffff"))
                )

                fig_tren = plotly_layout(
                    fig_tren,
                    title=f"Historical Trend of {pilih_prodi}",
                    xaxis_title="Year",
                    yaxis_title="Number of Applicants"
                )

                fig_tren = tambah_padding_y(fig_tren, data_tren["jumlah_pendaftar"])
                fig_tren = atur_label_grafik(fig_tren, "top center")

                st.plotly_chart(fig_tren, use_container_width=True)

            with col_grafik2:
                st.markdown("### Study Program Forecast 2026")

                data_forecast_prodi = forecast_prodi_2026[
                    forecast_prodi_2026["program_studi"] == pilih_prodi
                ]

                fig_prediksi = go.Figure()

                fig_prediksi.add_trace(
                    go.Scatter(
                        x=data_forecast_prodi["periode"],
                        y=data_forecast_prodi["prediksi_jumlah_pendaftar"],
                        text=format_label_angka(
                            data_forecast_prodi["prediksi_jumlah_pendaftar"]
                        ),
                        mode="lines+markers+text",
                        textposition="top center",
                        name="Forecast 2026",
                        line=dict(color="#16a34a", width=4, dash="dash"),
                        marker=dict(size=11, color="#16a34a", line=dict(width=2, color="#ffffff"))
                    )
                )

                fig_prediksi = plotly_layout(
                    fig_prediksi,
                    title=f"2026 Forecast of {pilih_prodi}",
                    xaxis_title="Period",
                    yaxis_title="Predicted Applicants"
                )

                fig_prediksi = tambah_padding_y(
                    fig_prediksi,
                    data_forecast_prodi["prediksi_jumlah_pendaftar"]
                )

                fig_prediksi = atur_label_grafik(fig_prediksi, "top center")

                st.plotly_chart(fig_prediksi, use_container_width=True)

        st.markdown("### Study Program Trend Summary Table")
        st.dataframe(rekap_prodi, use_container_width=True)

        tombol_download_excel(
            rekap_prodi,
            "study_program_trend_summary.xlsx",
            "Download Trend Summary"
        )


# ============================================================
# FORECASTING
# ============================================================

elif menu == "Forecasting":
    tampilkan_header(
        "Applicant Forecasting 2026",
        "Select total applicants or a study program to view forecasts for June, July, and August 2026."
    )

    if data_bersih.empty:
        tampilkan_kotak_mulai()
    else:
        pilihan = ["Total Applicants"] + sorted(
            forecast_prodi_2026["program_studi"].unique().tolist()
        )

        col_filter, col_button = st.columns([2, 1])

        with col_filter:
            pilih_data = st.selectbox("Select Forecasting Data", pilihan)

        if pilih_data == "Total Applicants":
            data_forecast = hasil_prediksi_2026.copy()
            judul = "Total Applicant Forecast 2026"
        else:
            data_forecast = forecast_prodi_2026[
                forecast_prodi_2026["program_studi"] == pilih_data
            ].copy()

            judul = f"{pilih_data} Applicant Forecast 2026"

        with col_button:
            st.write("")
            st.write("")
            tombol_download_excel(
                data_forecast,
                "forecast_result_2026.xlsx",
                "Download Forecast"
            )

        col_grafik, col_tabel = st.columns([1.2, 1])

        with col_grafik:
            st.markdown("### Forecasting Chart 2026")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=data_forecast["periode"],
                    y=data_forecast["prediksi_jumlah_pendaftar"],
                    text=format_label_angka(
                        data_forecast["prediksi_jumlah_pendaftar"]
                    ),
                    mode="lines+markers+text",
                    textposition="top center",
                    name="Forecast 2026",
                    line=dict(color="#16a34a", width=4, dash="dash"),
                    marker=dict(size=11, color="#16a34a", line=dict(width=2, color="#ffffff"))
                )
            )

            fig = plotly_layout(
                fig,
                title=judul,
                xaxis_title="Period",
                yaxis_title="Predicted Applicants"
            )

            fig = tambah_padding_y(fig, data_forecast["prediksi_jumlah_pendaftar"])
            fig = atur_label_grafik(fig, "top center")

            st.plotly_chart(fig, use_container_width=True)

        with col_tabel:
            st.markdown("### Forecast Result Table")
            st.dataframe(data_forecast, use_container_width=True)

            total_prediksi = int(
                data_forecast["prediksi_jumlah_pendaftar"].sum()
            )

            kartu_ringkasan(
                "Total Forecast 2026",
                total_prediksi,
                "📈"
            )

        st.info(
            "Forecasts are calculated using the SARIMA model based on historical admission data from 2021 to 2025 in the active admission months of June, July, and August."
        )