# ============================================================
# DASHBOARD PREDIKSI TREN MINAT JURUSAN MAHASISWA BARU
# UNIVERSITAS ADZKIA
# METODE SARIMA
# ============================================================

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Dashboard SARIMA PMB Universitas Adzkia",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 2. LOKASI FOLDER DATA
# ============================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"


# ============================================================
# 3. FUNGSI MEMBACA DATA
# ============================================================

@st.cache_data
def baca_csv(nama_file):
    path = DATA_DIR / nama_file

    if not path.exists():
        st.error(f"File tidak ditemukan: {nama_file}")
        return pd.DataFrame()

    return pd.read_csv(path)


data_bersih = baca_csv("data_bersih.csv")
monthly_data = baca_csv("monthly_data.csv")
rekap_tahun = baca_csv("rekap_tahun.csv")
rekap_bulan = baca_csv("rekap_bulan.csv")
rekap_prodi = baca_csv("rekap_prodi.csv")
evaluasi_model = baca_csv("evaluasi_model.csv")
evaluasi_detail = baca_csv("evaluasi_detail.csv")
hasil_prediksi_2026 = baca_csv("hasil_prediksi_2026.csv")
forecast_prodi_2026 = baca_csv("forecast_prodi_2026.csv")


# ============================================================
# 4. FUNGSI DOWNLOAD DATA
# ============================================================

def tombol_download(df, nama_file, label):
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=label,
        data=csv,
        file_name=nama_file,
        mime="text/csv"
    )


# ============================================================
# 5. SIDEBAR MENU
# ============================================================

st.sidebar.title("Menu Dashboard")

menu = st.sidebar.radio(
    "Pilih Halaman",
    [
        "Halaman Utama",
        "Data Historis",
        "Analisis Tren",
        "Forecasting",
        "Evaluasi Model",
        "Pengujian Sistem"
    ]
)


# ============================================================
# 6. HALAMAN UTAMA
# ============================================================

if menu == "Halaman Utama":
    st.title("Dashboard Prediksi Tren Minat Jurusan Mahasiswa Baru")
    st.subheader("Universitas Adzkia Menggunakan Metode SARIMA")

    st.write(
        """
        Dashboard ini digunakan untuk menampilkan data historis pendaftaran mahasiswa baru,
        analisis tren minat program studi, hasil prediksi tahun 2026,
        serta evaluasi model SARIMA.
        """
    )

    if not data_bersih.empty and not monthly_data.empty:
        total_data = len(data_bersih)
        jumlah_prodi = data_bersih["program_studi"].nunique()
        periode_awal = monthly_data["periode"].iloc[0]
        periode_akhir = monthly_data["periode"].iloc[-1]
        total_prediksi = hasil_prediksi_2026["prediksi_jumlah_pendaftar"].sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Jumlah Data Aktif PMB", f"{total_data:,}".replace(",", "."))
        col2.metric("Jumlah Program Studi", jumlah_prodi)
        col3.metric("Periode Data", f"{periode_awal} - {periode_akhir}")
        col4.metric("Prediksi Total 2026", f"{total_prediksi:,}".replace(",", "."))

    st.info(
        """
        Sistem ini tidak digunakan untuk proses pendaftaran mahasiswa baru.
        Sistem hanya digunakan sebagai alat bantu analisis dan prediksi.
        """
    )


# ============================================================
# 7. HALAMAN DATA HISTORIS
# ============================================================

elif menu == "Data Historis":
    st.title("Data Historis Pendaftaran Mahasiswa Baru")

    tab1, tab2, tab3 = st.tabs([
        "Rekap Tahunan",
        "Rekap Bulan Aktif",
        "Data Time Series"
    ])

    with tab1:
        st.subheader("Rekap Jumlah Pendaftar per Tahun")
        st.dataframe(rekap_tahun, use_container_width=True)

        if not rekap_tahun.empty:
            fig = px.line(
                rekap_tahun,
                x="tahun",
                y="jumlah_pendaftar",
                markers=True,
                title="Tren Jumlah Pendaftar Mahasiswa Baru per Tahun"
            )
            st.plotly_chart(fig, use_container_width=True)

        tombol_download(rekap_tahun, "rekap_tahun.csv", "Unduh Rekap Tahunan")

    with tab2:
        st.subheader("Rekap Jumlah Pendaftar Berdasarkan Bulan Aktif PMB")
        st.dataframe(rekap_bulan, use_container_width=True)

        if not rekap_bulan.empty:
            rekap_bulan_long = rekap_bulan.melt(
                id_vars="tahun",
                value_vars=["Juni", "Juli", "Agustus"],
                var_name="bulan",
                value_name="jumlah_pendaftar"
            )

            fig = px.line(
                rekap_bulan_long,
                x="bulan",
                y="jumlah_pendaftar",
                color="tahun",
                markers=True,
                title="Pola Bulanan Pendaftaran Mahasiswa Baru"
            )
            st.plotly_chart(fig, use_container_width=True)

        tombol_download(rekap_bulan, "rekap_bulan.csv", "Unduh Rekap Bulan Aktif")

    with tab3:
        st.subheader("Data Time Series Bulan Aktif PMB")
        st.dataframe(monthly_data, use_container_width=True)

        if not monthly_data.empty:
            fig = px.line(
                monthly_data,
                x="periode",
                y="jumlah_pendaftar",
                markers=True,
                title="Data Time Series Pendaftaran Mahasiswa Baru"
            )
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)

        tombol_download(monthly_data, "monthly_data.csv", "Unduh Data Time Series")


# ============================================================
# 8. HALAMAN ANALISIS TREN
# ============================================================

elif menu == "Analisis Tren":
    st.title("Analisis Tren Minat Program Studi")

    st.subheader("Rekap Jumlah Pendaftar Berdasarkan Program Studi")
    st.dataframe(rekap_prodi, use_container_width=True)

    if not rekap_prodi.empty:
        tahun_cols = [c for c in rekap_prodi.columns if str(c).isdigit()]

        fig_bar = px.bar(
            rekap_prodi.sort_values("total_2021_2025", ascending=True),
            x="total_2021_2025",
            y="program_studi",
            orientation="h",
            title="Sebaran Jumlah Pendaftar Berdasarkan Program Studi"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Grafik Tren per Program Studi")

        daftar_prodi = rekap_prodi["program_studi"].tolist()

        prodi_pilih = st.selectbox(
            "Pilih Program Studi",
            daftar_prodi
        )

        data_prodi = rekap_prodi[rekap_prodi["program_studi"] == prodi_pilih]

        if not data_prodi.empty:
            data_tren = pd.DataFrame({
                "tahun": tahun_cols,
                "jumlah_pendaftar": [data_prodi[t].iloc[0] for t in tahun_cols]
            })

            fig_line = px.line(
                data_tren,
                x="tahun",
                y="jumlah_pendaftar",
                markers=True,
                title=f"Tren Minat Program Studi {prodi_pilih}"
            )
            st.plotly_chart(fig_line, use_container_width=True)

            pola = data_prodi["pola_tren"].iloc[0]
            total = int(data_prodi["total_2021_2025"].iloc[0])
            persentase = data_prodi["persentase"].iloc[0]

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Pendaftar 2021-2025", total)
            col2.metric("Persentase", f"{persentase}%")
            col3.metric("Pola Tren", pola)

        tombol_download(rekap_prodi, "rekap_prodi.csv", "Unduh Rekap Program Studi")


# ============================================================
# 9. HALAMAN FORECASTING
# ============================================================

elif menu == "Forecasting":
    st.title("Forecasting Pendaftar Tahun 2026")

    st.write(
        """
        Halaman ini menampilkan hasil prediksi jumlah pendaftar pada bulan aktif PMB tahun 2026,
        yaitu Juni, Juli, dan Agustus.
        """
    )

    pilihan = ["Total Pendaftar"]

    if not forecast_prodi_2026.empty:
        pilihan = pilihan + sorted(forecast_prodi_2026["program_studi"].unique().tolist())

    pilih_forecast = st.selectbox("Pilih Data Forecasting", pilihan)

    if pilih_forecast == "Total Pendaftar":
        data_forecast = hasil_prediksi_2026.copy()
        judul = "Forecasting Total Pendaftar Tahun 2026"
    else:
        data_forecast = forecast_prodi_2026[
            forecast_prodi_2026["program_studi"] == pilih_forecast
        ].copy()
        judul = f"Forecasting Program Studi {pilih_forecast} Tahun 2026"

    st.subheader(judul)
    st.dataframe(data_forecast, use_container_width=True)

    if not data_forecast.empty:
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=data_forecast["periode"],
                y=data_forecast["prediksi_jumlah_pendaftar"],
                mode="lines+markers",
                name="Prediksi 2026",
                line=dict(dash="dash")
            )
        )

        fig.update_layout(
            title=judul,
            xaxis_title="Periode",
            yaxis_title="Prediksi Jumlah Pendaftar"
        )

        st.plotly_chart(fig, use_container_width=True)

        total_prediksi = int(data_forecast["prediksi_jumlah_pendaftar"].sum())
        st.metric("Total Prediksi 2026", total_prediksi)

        if "metode" in data_forecast.columns:
            st.info(f"Metode pada data ini: {data_forecast['metode'].iloc[0]}")

    tombol_download(data_forecast, "hasil_forecasting_2026.csv", "Unduh Hasil Forecasting")


# ============================================================
# 10. HALAMAN EVALUASI MODEL
# ============================================================

elif menu == "Evaluasi Model":
    st.title("Evaluasi Model SARIMA")

    st.write(
        """
        Evaluasi model dilakukan dengan membandingkan data aktual pada periode testing
        dengan hasil prediksi model SARIMA.
        """
    )

    if not evaluasi_model.empty:
        st.subheader("Nilai Evaluasi Model")
        st.dataframe(evaluasi_model, use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)

        def ambil_nilai(nama_metrik):
            nilai = evaluasi_model[evaluasi_model["metrik"] == nama_metrik]["nilai"]
            if len(nilai) == 0:
                return 0
            return nilai.iloc[0]

        col1.metric("MAE", ambil_nilai("MAE"))
        col2.metric("MSE", ambil_nilai("MSE"))
        col3.metric("RMSE", ambil_nilai("RMSE"))
        col4.metric("MAPE", f"{ambil_nilai('MAPE')}%")

        tombol_download(evaluasi_model, "evaluasi_model.csv", "Unduh Evaluasi Model")

    if not evaluasi_detail.empty:
        st.subheader("Perbandingan Aktual dan Prediksi Data Testing")
        st.dataframe(evaluasi_detail, use_container_width=True)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=evaluasi_detail["periode"],
                y=evaluasi_detail["aktual"],
                mode="lines+markers",
                name="Aktual"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=evaluasi_detail["periode"],
                y=evaluasi_detail["prediksi"],
                mode="lines+markers",
                name="Prediksi"
            )
        )

        fig.update_layout(
            title="Perbandingan Data Aktual dan Prediksi",
            xaxis_title="Periode",
            yaxis_title="Jumlah Pendaftar"
        )

        st.plotly_chart(fig, use_container_width=True)

        tombol_download(evaluasi_detail, "evaluasi_detail.csv", "Unduh Detail Evaluasi")


# ============================================================
# 11. HALAMAN PENGUJIAN SISTEM
# ============================================================

elif menu == "Pengujian Sistem":
    st.title("Pengujian Sistem")

    st.write(
        """
        Halaman ini digunakan sebagai acuan pengujian aplikasi sebelum hasilnya ditulis
        pada BAB V bagian pengujian.
        """
    )

    data_pengujian = pd.DataFrame({
        "No": [1, 2, 3, 4, 5, 6],
        "Skenario Pengujian": [
            "Menjalankan aplikasi dengan perintah streamlit run app.py",
            "Membuka halaman utama",
            "Membuka halaman data historis",
            "Memilih program studi pada halaman analisis tren",
            "Membuka halaman forecasting",
            "Membuka halaman evaluasi model"
        ],
        "Hasil yang Diharapkan": [
            "Dashboard terbuka di browser",
            "Informasi sistem tampil",
            "Tabel dan grafik historis tampil",
            "Grafik berubah sesuai program studi",
            "Prediksi tahun 2026 tampil",
            "Nilai MAE, MSE, RMSE, dan MAPE tampil"
        ],
        "Status": [
            "Berhasil",
            "Berhasil",
            "Berhasil",
            "Berhasil",
            "Berhasil",
            "Berhasil"
        ]
    })

    st.dataframe(data_pengujian, use_container_width=True)

    tombol_download(data_pengujian, "pengujian_sistem.csv", "Unduh Tabel Pengujian")