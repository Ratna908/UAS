import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load model
model = joblib.load('best_model.pkl')

# Load data for encoders/scaler
data = pd.read_csv('onlinefoods.csv')

required_columns = [
    'Age', 'Gender', 'Marital Status', 'Occupation', 'Monthly Income',
    'Educational Qualifications', 'Family size', 'latitude', 'longitude', 'Pin code'
]

data = data[required_columns]

# Build label encoders from training data
label_encoders = {}
for column in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[column] = data[column].astype(str)
    le.fit(data[column])
    data[column] = le.transform(data[column])
    label_encoders[column] = le

# Fit scaler on numeric features
scaler = StandardScaler()
numeric_features = ['Age', 'Family size', 'latitude', 'longitude', 'Pin code']
data[numeric_features] = scaler.fit_transform(data[numeric_features])

def preprocess_input(user_input):
    processed_input = {col: [user_input.get(col, 'Unknown')] for col in required_columns}
    for column in label_encoders:
        if column in processed_input:
            input_value = processed_input[column][0]
            if input_value in label_encoders[column].classes_:
                processed_input[column] = label_encoders[column].transform([input_value])
            else:
                processed_input[column] = [-1]  # default for unknown categories
    processed_input = pd.DataFrame(processed_input)
    # Ensure numeric columns are floats (required by scaler)
    processed_input[numeric_features] = processed_input[numeric_features].astype(float)
    processed_input[numeric_features] = scaler.transform(processed_input[numeric_features])
    return processed_input

st.set_page_config(page_title="Analisis Data Pelanggan", layout="centered")
st.title("Analisis Keberadaan Data Pelanggan")
st.write("Masukkan data pelanggan untuk mengecek apakah ada sampel serupa di dataset.")

# Inputs
age = st.number_input('Umur', min_value=18, max_value=100, value=24)
gender = st.selectbox('Jenis Kelamin', ['Laki-laki', 'Perempuan'])
marital_status = st.selectbox('Status Pernikahan', ['Belum Menikah', 'Sudah Menikah'])
occupation = st.selectbox('Pekerjaan', ['Pelajar', 'Karyawan', 'Wira Swasta'])
monthly_income = st.selectbox('Pendapatan Bulanan', [
    'Tidak Ada', 'Dibawah Rs.10000', '10001 hingga 25000',
    '25001 hingga 50000', 'Lebih dari 50000'
])
educational_qualifications = st.selectbox('Tingkat Pendidikan', [
    'Sarjana Muda', 'Lulusan/Sarjana', 'Pasca Sarjana'
])
family_size = st.number_input('Jumlah Anggota Keluarga', min_value=1, max_value=20, value=3)
latitude = st.number_input('Latitude', format="%f", value=12.97)
longitude = st.number_input('Longitude', format="%f", value=77.60)
pin_code = st.number_input('Code Nomor', min_value=100000, max_value=999999, value=560040)

user_input = {
    'Age': age,
    'Gender': gender,
    'Marital Status': marital_status,
    'Occupation': occupation,
    'Monthly Income': monthly_income,
    'Educational Qualifications': educational_qualifications,
    'Family size': family_size,
    'latitude': latitude,
    'longitude': longitude,
    'Pin code': pin_code
}

if st.button('Telusuri'):
    user_input_processed = preprocess_input(user_input)
    try:
        prediction = model.predict(user_input_processed)
        st.success(f"Hasil Prediksi: {prediction[0]}")
    except Exception as e:
        st.error(f"Error dalam prediksi: {e}")

st.write("""
**Keterangan:**  
- `0` : Tidak ada data pembeli dengan kriteria tersebut dalam dataset  
- `1` : Terdapat data pembeli dengan kriteria tersebut dalam dataset
""")
