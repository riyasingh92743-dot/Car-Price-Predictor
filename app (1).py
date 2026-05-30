import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

data = {
    "Car_Name": [
        "Maruti Swift","Maruti Alto","Maruti Baleno","Maruti WagonR","Maruti Dzire",
        "Maruti Ertiga","Maruti Vitara Brezza","Maruti S-Cross","Maruti Celerio","Maruti Ignis",
        "Hyundai i20","Hyundai Creta","Hyundai Venue","Hyundai Grand i10","Hyundai Verna",
        "Hyundai Tucson","Hyundai Aura","Hyundai Santro","Hyundai Exter","Hyundai Alcazar",
        "Tata Nexon","Tata Punch","Tata Tiago","Tata Tigor","Tata Harrier",
        "Tata Safari","Tata Altroz","Tata Curvv","Tata Nexon EV","Tata Punch EV",
        "Honda City","Honda Amaze","Honda Jazz","Honda WR-V","Honda Elevate",
        "Toyota Innova","Toyota Fortuner","Toyota Camry","Toyota Glanza","Toyota Hyryder",
        "Kia Seltos","Kia Sonet","Kia Carens","Kia EV6","Kia Carnival",
        "BMW 3 Series","BMW X1","BMW X5","Audi A4","Audi Q3",
        "Mercedes C-Class","Mercedes E-Class","Mercedes GLA","Audi Q7","BMW 5 Series"
    ],
    "Brand": [
        "Maruti","Maruti","Maruti","Maruti","Maruti","Maruti","Maruti","Maruti","Maruti","Maruti",
        "Hyundai","Hyundai","Hyundai","Hyundai","Hyundai","Hyundai","Hyundai","Hyundai","Hyundai","Hyundai",
        "Tata","Tata","Tata","Tata","Tata","Tata","Tata","Tata","Tata","Tata",
        "Honda","Honda","Honda","Honda","Honda",
        "Toyota","Toyota","Toyota","Toyota","Toyota",
        "Kia","Kia","Kia","Kia","Kia",
        "BMW","BMW","BMW","Audi","Audi",
        "Mercedes","Mercedes","Mercedes","Audi","BMW"
    ],
    "Car_Age": [3,7,2,5,4,6,3,5,8,4,2,1,3,6,4,5,2,7,1,2,2,1,4,5,3,2,1,1,2,1,5,4,7,6,2,3,2,6,4,2,2,3,2,1,3,4,3,5,3,2,4,5,3,4,4],
    "KMs_Driven": [
        35000,75000,18000,55000,42000,60000,28000,50000,80000,38000,
        20000,10000,30000,65000,40000,55000,22000,72000,8000,19000,
        22000,9000,38000,48000,32000,18000,11000,7000,20000,8500,
        50000,40000,70000,62000,18000,30000,20000,58000,42000,15000,
        21000,30000,19000,9000,28000,
        40000,32000,50000,28000,19000,42000,50000,30000,38000,42000
    ],
    "Fuel_Type": [
        "Petrol","Petrol","Petrol","Petrol","Diesel","Petrol","Petrol","Diesel","Petrol","Petrol",
        "Petrol","Diesel","Petrol","Petrol","Diesel","Diesel","Petrol","Petrol","Petrol","Diesel",
        "Petrol","Petrol","Petrol","Petrol","Diesel","Diesel","Petrol","Petrol","Electric","Electric",
        "Petrol","Petrol","Petrol","Petrol","Petrol",
        "Diesel","Diesel","Petrol","Petrol","Petrol",
        "Petrol","Diesel","Diesel","Electric","Diesel",
        "Petrol","Diesel","Petrol","Petrol","Petrol",
        "Petrol","Diesel","Petrol","Diesel","Petrol"
    ],
    "Price": [
        550000,220000,680000,370000,520000,700000,820000,680000,280000,450000,
        720000,1350000,880000,420000,900000,2400000,650000,300000,780000,1600000,
        980000,780000,560000,620000,1600000,1900000,720000,1100000,1600000,1150000,
        950000,620000,580000,650000,1350000,2200000,3800000,4500000,680000,1500000,
        1650000,900000,1250000,5500000,3200000,
        3800000,3500000,7500000,3600000,3200000,
        4500000,6500000,4200000,7800000,5800000
    ]
}

df = pd.DataFrame(data)
le_car   = LabelEncoder()
le_brand = LabelEncoder()
le_fuel  = LabelEncoder()
df["CarName_Encoded"] = le_car.fit_transform(df["Car_Name"])
df["Brand_Encoded"]   = le_brand.fit_transform(df["Brand"])
df["Fuel_Encoded"]    = le_fuel.fit_transform(df["Fuel_Type"])
X = df[["CarName_Encoded","Brand_Encoded","Car_Age","KMs_Driven","Fuel_Encoded"]]
y = df["Price"]
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")
st.title("🚗 Car Price Predictor")
st.write("Indian Car Market — Budget to Luxury")
st.write("---")
col1, col2 = st.columns(2)
with col1:
    selected_car = st.selectbox("Select Car", sorted(df["Car_Name"].unique()))
    car_age = st.slider("Car Age (years)", 1, 20, 3)
with col2:
    fuel_type = st.selectbox("Fuel Type", ["Petrol","Diesel","Electric"])
    kms = st.slider("KMs Driven", 5000, 200000, 30000, step=5000)
brand = df[df["Car_Name"] == selected_car]["Brand"].values[0]
st.info(f"Brand: {brand}")
if st.button("🔮 Predict Price!"):
    car_enc   = le_car.transform([selected_car])[0]
    brand_enc = le_brand.transform([brand])[0]
    fuel_enc  = le_fuel.transform([fuel_type])[0]
    price = model.predict([[car_enc, brand_enc, car_age, kms, fuel_enc]])[0]
    st.success(f"💰 Predicted Price: Rs.{price:,.0f}")
    st.balloons()
st.caption("Galgotias University | ML Project")
