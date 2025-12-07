import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px

st.set_page_config(page_title="US Housing Analytics", layout="wide")

# --- 1. SETUP & MAPPINGS ---
# Plotly needs 2-letter codes, but your data uses full names. We need this translator.
US_STATES = {
    'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR', 'California': 'CA',
    'Colorado': 'CO', 'Connecticut': 'CT', 'Delaware': 'DE', 'District of Columbia': 'DC',
    'Florida': 'FL', 'Georgia': 'GA', 'Hawaii': 'HI', 'Idaho': 'ID', 'Illinois': 'IL',
    'Indiana': 'IN', 'Iowa': 'IA', 'Kansas': 'KS', 'Kentucky': 'KY', 'Louisiana': 'LA',
    'Maine': 'ME', 'Maryland': 'MD', 'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN',
    'Mississippi': 'MS', 'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE', 'Nevada': 'NV',
    'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY',
    'North Carolina': 'NC', 'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK', 'Oregon': 'OR',
    'Pennsylvania': 'PA', 'Puerto Rico': 'PR', 'Rhode Island': 'RI', 'South Carolina': 'SC',
    'South Dakota': 'SD', 'Tennessee': 'TN', 'Texas': 'TX', 'Utah': 'UT', 'Vermont': 'VT',
    'Virginia': 'VA', 'Washington': 'WA', 'West Virginia': 'WV', 'Wisconsin': 'WI', 'Wyoming': 'WY'
}

# --- 2. LOAD ASSETS ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('house_price_model.pkl')
        with open('model_columns.json', 'r') as f:
            columns = json.load(f)
        with open('state_te_map.json', 'r') as f:
            state_map = json.load(f)
        return model, columns, state_map
    except FileNotFoundError:
        return None, None, None

model, model_columns, state_te_map = load_assets()

if model is None:
    st.error("⚠️ Files missing! Please run the notebook export step again.")
    st.stop()

# --- 3. SIDEBAR INPUTS ---
st.sidebar.title("🏡 Property Details")

# FILTER: Remove garbage keys like 'violent_rate' or 'missing_flag' from the dropdown
# We only keep keys that are actual US States (present in our US_STATES dict)
clean_state_names = [s for s in state_te_map.keys() if s in US_STATES]
clean_state_names.sort()

# Inputs
selected_state = st.sidebar.selectbox("Location", clean_state_names, index=clean_state_names.index("California") if "California" in clean_state_names else 0)
bed = st.sidebar.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
bath = st.sidebar.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=1)
sqft = st.sidebar.selectbox("House Size (sqft)", [500, 1000, 1500, 2000, 2500, 3000, 4000], index=3)
acre = st.sidebar.selectbox("Acres", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0], index=1)

# Status is removed from UI, but we still define it for the backend logic
status_val = "For Sale" 

# --- 4. PREDICTION ENGINE ---
def predict_price(state_name, bed, bath, sqft, acre, status_val):
    input_data = {col: 0 for col in model_columns}
    
    # Physical Features
    if 'bed' in input_data: input_data['bed'] = bed
    if 'bath' in input_data: input_data['bath'] = bath
    if 'house_size' in input_data: input_data['house_size'] = sqft
    if 'acre_lot' in input_data: input_data['acre_lot'] = acre
    if 'bed_bath_ratio' in input_data: input_data['bed_bath_ratio'] = bed/bath
    
    # Location Logic
    state_score = state_te_map.get(state_name, 12.9)
    if 'zip_code_te' in input_data:
        input_data['zip_code_te'] = state_score
        
    # State One-Hot Encoding
    target_state_col = f"state_{state_name}"
    if target_state_col in input_data:
        input_data[target_state_col] = 1
        
    # Status Logic (Hardcoded to 'For Sale' now)
    status_col = f"status_{status_val.lower().replace(' ', '_')}"
    if status_col in input_data:
        input_data[status_col] = 1
    
    # Default Filler for Rate/Crime columns (Hidden from UI)
    defaults = {
        "density": 1645, "county_violent_rate": 5.3, 
        "county_property_rate": 34.0, "days_since_prev_sale": 1100
    }
    for k, v in defaults.items():
        if k in input_data: input_data[k] = v

    # Predict
    df = pd.DataFrame([input_data])
    return np.expm1(model.predict(df)[0])

# --- 5. MAIN DASHBOARD ---
st.title(f"Valuation in {selected_state}")

# BUTTON TRIGGER
if st.sidebar.button("Estimate Value", type="primary"):
    price = predict_price(selected_state, bed, bath, sqft, acre, status_val)
    st.metric("Estimated Value", f"${price:,.0f}")
else:
    st.info("👈 Select details and click 'Estimate Value'")

st.divider()
st.subheader("🇺🇸 National Price Heatmap")

# Generate Map Data
@st.cache_data
def get_map_data(b, ba, s, a, st_v):
    data = []
    for st_name in clean_state_names:
        if st_name == "Puerto Rico": continue # Exclude from map
        
        # Get Price
        p = predict_price(st_name, b, ba, s, a, st_v)
        
        # Get 2-letter code
        code = US_STATES.get(st_name, None)
        
        if code:
            data.append({"State": st_name, "Code": code, "Price": p})
            
    return pd.DataFrame(data)

map_df = get_map_data(bed, bath, sqft, acre, status_val)

if not map_df.empty:
    fig = px.choropleth(
        map_df,
        locations='Code',        # Use the 2-letter codes
        locationmode="USA-states",
        color='Price',
        scope="usa",
        color_continuous_scale="RdYlGn_r", # Red=High, Green=Low (or flip if you prefer)
        hover_name="State",
        hover_data={"Code": False, "Price": ":$,.0f"}
    )
    
    # Improve layout
    fig.update_layout(
        margin={"r":0,"t":0,"l":0,"b":0},
        geo=dict(bgcolor='rgba(0,0,0,0)') # Transparent background
    )

    # Highlight selected state
    sel_code = US_STATES.get(selected_state)
    if sel_code:
        fig.add_scattergeo(
            locations=[sel_code],
            locationmode="USA-states",
            text=[selected_state],
            mode='text',
            textfont=dict(color="black", size=12, family="Arial Black")
        )

    st.plotly_chart(fig, use_container_width=True)