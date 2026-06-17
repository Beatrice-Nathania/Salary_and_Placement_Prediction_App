"""
Session 04 – Streamlit App
Serve the trained Iris Random Forest classifier via a web UI.
Run with: streamlit run app_streamlit.py
"""

import sys
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.express as px

from config.config_uts import ARTIFACT_PIPELINE, ARTIFACT_PIPELINE_RF
from src.utils.io import load_artifact
from src.feature_engineering.feat_eng import feature_engine

@st.cache_resource
def load_pipeline():
    try:
        return load_artifact(ARTIFACT_PIPELINE), load_artifact(ARTIFACT_PIPELINE_RF)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

def main():
    st.title("Dashboard Dummy Gaji MahaSiswa/Intern")

    data = pd.DataFrame({
        'Nama_Siswa': ['Budi', 'Siti', 'Andi', 'Dewi', 'Eko', 'Fani'],
        'Jurusan': ['IT', 'Ekonomi', 'IT', 'Desain', 'Ekonomi', 'IT'],
        'Gaji': [5.44, 4.788, 8.99, 3.77, 6.99, 9.55],
        'Pengalaman_Bulan': [3, 2, 6, 1, 4, 5]
    })

    st.subheader("Data Gaji")
    st.dataframe(data)

    st.subheader("Hubungan Pengalaman dengan Gaji")
    fig_scatter = px.scatter(data, x='Pengalaman_Bulan', y='Gaji', 
                             hover_data=['Nama_Siswa'], color='Jurusan',
                             title="Apakah Pengalaman Mempengaruhi Gaji?")
    st.plotly_chart(fig_scatter)

    # 6. Filter di Sidebar
    st.sidebar.header("Filter Data")
    jurusan_terpilih = st.sidebar.multiselect("Pilih Jurusan:", data['Jurusan'].unique(), default=data['Jurusan'].unique())
    filtered_data = data[data['Jurusan'].isin(jurusan_terpilih)]

    st.write(f"Menampilkan data untuk: {', '.join(jurusan_terpilih)}")
    st.bar_chart(filtered_data.set_index('Nama_Siswa')['Gaji'])

    st.title("Student Placement Prediction")
    st.subheader("Student Information")

    model1, model2 = load_pipeline()

    # Input sesuai dengan kolom di B.csv
    student_id = st.number_input("Student_ID", 0.0, 100.0, 70.0)
    gender = st.selectbox("Gender", ["Male", "Female"])
    ssc_percentage = st.slider("SSC Percentage", 0.0, 100.0, 70.0)
    hsc_percentage = st.slider("HSC Percentage", 0.0, 100.0, 70.0)
    degree_percentage = st.slider("Degree Percentage", 0.0, 100.0, 70.0)
    cgpa = st.number_input("CGPA", 0.0, 10.0, 7.5)
    entrance_exam_score = st.slider("Entrance Exam Score", 0, 100, 50)
    technical_skill_score = st.slider("Technical Skill Score", 0, 100, 50)
    soft_skill_score = st.slider("Soft Skill Score", 0, 100, 50)
    internship_count = st.slider("Internship Count", 0, 10, 1)
    live_projects = st.slider("Live Projects", 0, 10, 1)
    work_experience_months = st.slider("Work Experience (Months)", 0, 60, 0)
    certifications = st.slider("Certifications", 0, 10, 0)
    attendance_percentage = st.slider("Attendance Percentage", 0, 100, 75)
    backlogs = st.slider("Backlogs", 0, 10, 0)
    extracurricular_activities = st.selectbox("Extracurricular Activities", ["Yes", "No"])

    # Tombol untuk prediksi (opsional)
    if st.button("Predict"):
        # Membuat dictionary dari input user
        input_data = {
            'student_id':student_id,
            'gender': gender,
            'ssc_percentage': ssc_percentage,
            'hsc_percentage': hsc_percentage,
            'degree_percentage': degree_percentage,
            'cgpa': cgpa,
            'entrance_exam_score': entrance_exam_score,
            'technical_skill_score': technical_skill_score,
            'soft_skill_score': soft_skill_score,
            'internship_count': internship_count,
            'live_projects': live_projects,
            'work_experience_months': work_experience_months,
            'certifications': certifications,
            'attendance_percentage': attendance_percentage,
            'backlogs': backlogs,
            'extracurricular_activities': extracurricular_activities
        }
        
        # Konversi ke DataFrame
        input_df = pd.DataFrame([input_data])
        
        features = feature_engine(input_df, False)
        result = model1.predict(features)[0]
        result2 = model2.predict(features)[0]
        if result == 1:
            st.success("Placement Status Placed :D ✅")
            st.success(f"Salary Package LPA: {result2}")

        else:
            st.error("Placement Status NOT Placed :( ❌")
            st.error(f"Salary Package LPA: {result2}")

if __name__ == "__main__":
    main()
