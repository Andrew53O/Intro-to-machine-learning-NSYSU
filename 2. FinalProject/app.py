import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
#Import at the end of Datapreprocessor_andrew
st.set_page_config(page_title="US Housing Analytics", layout="wide")

# --- LOAD ASSETS ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('house_price_model.pkl')
        with open('model_columns.json', 'r') as f:
            columns = json.load(f)
        # Load the new State -> TE Score map
        with open('state_te_map.json', 'r') as f:
            state_map = json.load(f)
        return model, columns, state_map
    except FileNotFoundError:
        return None, None, None

model, model_columns, state_te_map = load_assets()

if model is None:
    st.error("⚠️ Files missing! Please run the notebook export step again.")
    st.stop()

# --- SIDEBAR INPUTS ---
st.sidebar.title("🏡 Property Details")

# Helper: Get state names from the JSON map keys
state_names = sorted(list(state_te_map.keys()))

bed = st.sidebar.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
bath = st.sidebar.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=1)
sqft = st.sidebar.selectbox("House Size (sqft)", [500, 1000, 1500, 2000, 2500, 3000, 4000], index=3)
acre = st.sidebar.selectbox("Acres", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0], index=1)
status = st.sidebar.selectbox("Status", ['For Sale', 'Sold', 'Ready to Build'])
selected_state = st.sidebar.selectbox("Location (State)", state_names, index=state_names.index("California") if "California" in state_names else 0)

# --- PREDICTION ENGINE ---
def predict_price(state_name, bed, bath, sqft, acre, status_val):
    input_data = {col: 0 for col in model_columns}
    
    # 1. Physical Features
    if 'bed' in input_data: input_data['bed'] = bed
    if 'bath' in input_data: input_data['bath'] = bath
    if 'house_size' in input_data: input_data['house_size'] = sqft
    if 'acre_lot' in input_data: input_data['acre_lot'] = acre
    if 'bed_bath_ratio' in input_data: input_data['bed_bath_ratio'] = bed/bath
    
    # 2. Smart Location Logic (The Fix)
    # Instead of looking for state_Ohio, we look up Ohio's score and feed it to zip_code_te
    state_score = state_te_map.get(state_name, 12.9) # 12.9 is fallback average
    
    if 'zip_code_te' in input_data:
        input_data['zip_code_te'] = state_score
        
    # 3. Handle specific state columns ONLY if they survived feature selection
    # (e.g., if California was important enough to keep, we set it to 1)
    target_state_col = f"state_{state_name}"
    if target_state_col in input_data:
        input_data[target_state_col] = 1
        
    # 4. Status Columns
    status_col = f"status_{status_val.lower().replace(' ', '_')}"
    if status_col in input_data:
        input_data[status_col] = 1
    
    # 5. Defaults for others
    defaults = {
        "density": 1645, "county_violent_rate": 5.3, 
        "county_property_rate": 34.0, "days_since_prev_sale": 1100
    }
    for k, v in defaults.items():
        if k in input_data: input_data[k] = v

    # Predict
    df = pd.DataFrame([input_data])
    return np.expm1(model.predict(df)[0])

# --- DASHBOARD ---
st.title(f"Valuation in {selected_state}")
price = predict_price(selected_state, bed, bath, sqft, acre, status)
st.metric("Estimated Value", f"${price:,.0f}")

st.divider()
st.subheader("🇺🇸 National Price Heatmap")

# Generate Map Data
@st.cache_data
def get_map_data(b, ba, s, a, st_val):
    data = []
    for st_name in state_names:
        if st_name == "Puerto Rico": continue
        p = predict_price(st_name, b, ba, s, a, st_val)
        data.append({"State": st_name, "Price": p})
    return pd.DataFrame(data)

map_df = get_map_data(bed, bath, sqft, acre, status)

fig = px.choropleth(
    map_df, locations='State', locationmode="USA-states", color='Price',
    scope="usa", color_continuous_scale="RdYlGn_r", hover_name="State"
)
# Blue highlight for selected state
fig.add_scattergeo(
    locations=[selected_state], locationmode="USA-states",
    text=[selected_state], mode='text', textfont=dict(color="blue", size=15, family="Arial Black")
)

st.plotly_chart(fig, use_container_width=True)