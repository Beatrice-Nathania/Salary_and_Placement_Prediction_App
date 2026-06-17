
import pandas as pd

def feature_engine(df, isdata):
    df_clean = df.drop(columns=['student_id'])

    # Buat fitur baru: Rata-rata akademik
    df_clean['academic_score_avg'] = (df_clean['ssc_percentage'] + df_clean['hsc_percentage'] + 
                                df_clean['degree_percentage'] + (df_clean['cgpa'] * 10)) / 4

    # aumsikan: 1 bulan kerja = 3 bulan magang (Anda bisa sesuaikan bobot ini)
    df_clean['total_professional_experience'] = (df_clean['work_experience_months'] * 3) + df_clean['internship_count']

    # Asumsikan dengan ambang batas 75% untuk semua nilai akademik
    df_clean['is_high_achiever'] = ((df_clean['ssc_percentage'] > 75) & 
                              (df_clean['hsc_percentage'] > 75) & 
                              (df_clean['degree_percentage'] > 75) & 
                              (df_clean['cgpa'] > 7.5)).astype(int)

    # Karena CGPA biasanya skala 10, maka saya diasumsikan menggunakan 7.5 sebagai setara dengan 75%
    feature_related = ["academic_score_avg", "total_professional_experience", "is_high_achiever", "backlogs", "soft_skill_score", "technical_skill_score","cgpa"]

    if isdata :
        feat = feature_related + ["placement_status", "salary_package_lpa"]
        df_model = df_clean[feat]

        # Apply feature engineering

        return df_model
    else :
        return df_clean[feature_related]

if __name__ == "__main__":
    feature_engine(None, None)