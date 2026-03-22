import streamlit as st
import pandas as pd
import joblib
import json
import os

# --- 1. การตั้งค่าหน้าเว็บ ---
st.set_page_config(
    page_title="Football Player Value Predictor",
    page_icon="⚽",
    layout="centered"
)

# --- 2. ฟังก์ชันโหลดข้อมูล (ชี้ไปที่โฟลเดอร์ model_artifacts) ---
@st.cache_resource
def load_assets():
    # กำหนดชื่อโฟลเดอร์ที่เก็บไฟล์
    folder = "model_artifacts"
    
    # ตรวจสอบว่ามีโฟลเดอร์นี้จริงไหม
    if not os.path.exists(folder):
        st.error(f"❌ ไม่พบโฟลเดอร์ '{folder}' กรุณาตรวจสอบการวางไฟล์")
        st.stop()

    # สร้าง Path สำหรับแต่ละไฟล์
    model_path = os.path.join(folder, 'player_value_pipeline.pkl')
    feature_path = os.path.join(folder, 'feature_names.json')
    meta_path = os.path.join(folder, 'model_metadata.json')

    # โหลดไฟล์
    try:
        with open(model_path, 'rb') as f:
            pipeline = joblib.load(f)
        with open(feature_path, 'r', encoding='utf-8') as f:
            features = json.load(f)
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        return pipeline, features, metadata
    except FileNotFoundError as e:
        st.error(f"❌ หาไฟล์ในโฟลเดอร์ {folder} ไม่เจอ: {e}")
        st.stop()

# เรียกใช้งานฟังก์ชัน
pipeline, features, metadata = load_assets()

# --- 3. ส่วนหน้าจอ UI ---
st.title("⚽ ระบบประเมินราคานักเตะด้วย AI")
st.markdown("กรอกข้อมูลทักษะและรายละเอียดของนักเตะเพื่อทำนายราคาประเมิน (EUR)")
st.info(f"📌 ข้อมูลโมเดล: {metadata.get('model_type', 'Regression Model')}")
st.divider()

# สร้าง Form เพื่อรับข้อมูล
with st.form("player_data_form"):
    st.subheader("📋 ข้อมูลพื้นฐานและทักษะ")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("1. อายุ (Age)", min_value=15, max_value=50, value=25)
        height = st.number_input("2. ส่วนสูง (cm)", min_value=150, max_value=220, value=180)
        weight = st.number_input("3. น้ำหนัก (kg)", min_value=50, max_value=120, value=75)
        wage = st.number_input("4. ค่าเหนื่อยรายสัปดาห์ (EUR)", min_value=0, value=1000, step=500)
        overall = st.slider("11. Overall Rating", 1, 99, 75)

    with col2:
        shooting = st.slider("5. Shooting", 1, 99, 60)
        pace = st.slider("6. Pace", 1, 99, 60)
        passing = st.slider("7. Passing", 1, 99, 60)
        dribbling = st.slider("8. Dribbling", 1, 99, 60)
        defending = st.slider("9. Defending", 1, 99, 60)
        physic = st.slider("10. Physic", 1, 99, 60)

    submit_button = st.form_submit_button(label="🚀 วิเคราะห์ราคาประเมิน")

# --- 4. ส่วนการประมวลผล ---
if submit_button:
    # สร้าง DataFrame ให้ตรงกับชื่อ Column ที่โมเดลต้องการ
    input_data = pd.DataFrame({
        'age': [age], 
        'height_cm': [height], 
        'weight_kg': [weight],
        'wage_eur': [wage], 
        'overall': [overall], 
        'shooting': [shooting], 
        'pace': [pace], 
        'passing': [passing], 
        'dribbling': [dribbling], 
        'defending': [defending], 
        'physic': [physic]
    })

    try:
        prediction = pipeline.predict(input_data)[0]
        st.divider()
        st.subheader("💰 ผลการวิเคราะห์")
        final_price = max(0, prediction)
        st.metric(label="ราคาตลาดโดยประมาณ (Market Value)", value=f"€ {final_price:,.0f} EUR")
        
        if final_price > 1000000:
            st.balloons()
            
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาดในการทำนาย: {e}")

st.caption("พัฒนาโดยระบบ AI สำหรับวิเคราะห์ข้อมูลฟุตบอล")