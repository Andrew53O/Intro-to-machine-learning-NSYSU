import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import random

st.set_page_config(page_title="US Housing Analytics", layout="wide")

# --- 1. SETUP & MAPPINGS ---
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
        
        # LOAD REAL DATA
        real_data = pd.read_csv('real_test_data.csv', low_memory=False)
        return model, columns, state_map, real_data
    except FileNotFoundError as e:
        st.error(f"Missing File: {e}")
        return None, None, None, None

model, model_columns, state_te_map, real_data_df = load_assets()

if model is None:
    st.stop()

# --- 3. HELPER FUNCTIONS ---
def get_custom_input(label, options, default_idx=0, number_type=int):
    options_with_custom = options + ["Custom"]
    selection = st.sidebar.selectbox(label, options_with_custom, index=default_idx)
    if selection == "Custom":
        if number_type == int:
            return st.sidebar.number_input(f"Enter {label}", min_value=0, value=options[default_idx])
        else:
            return st.sidebar.number_input(f"Enter {label}", min_value=0.0, value=float(options[default_idx]), step=0.1)
    return selection

def predict_price(state_name, bed, bath, sqft, acre, status_val="For Sale"):
    input_data = {col: 0 for col in model_columns}
    
    if 'bed' in input_data: input_data['bed'] = bed
    if 'bath' in input_data: input_data['bath'] = bath
    if 'house_size' in input_data: input_data['house_size'] = sqft
    if 'acre_lot' in input_data: input_data['acre_lot'] = acre
    if 'bed_bath_ratio' in input_data: input_data['bed_bath_ratio'] = bed/bath if bath > 0 else 0
    
    state_score = state_te_map.get(state_name, 12.9)
    if 'zip_code_te' in input_data: input_data['zip_code_te'] = state_score
        
    target_state_col = f"state_{state_name}"
    if target_state_col in input_data: input_data[target_state_col] = 1
        
    status_col = f"status_{status_val.lower().replace(' ', '_')}"
    if status_col in input_data: input_data[status_col] = 1
    
    defaults = {"density": 1645, "county_violent_rate": 5.3, "county_property_rate": 34.0, "days_since_prev_sale": 1100}
    for k, v in defaults.items():
        if k in input_data: input_data[k] = v

    return np.expm1(model.predict(pd.DataFrame([input_data]))[0])

def find_comparables(df, target_price, state, bed, bath):
    """
    Searches the REAL dataframe for comparable listings.
    """
    state_matches = df[df['state'] == state].copy()
    
    if state_matches.empty:
        return []

    # Filter by Price (Broad Range +/- 30%)
    mask_price = (
        (state_matches['price'] >= target_price * 0.7) & 
        (state_matches['price'] <= target_price * 1.3)
    )
    
    candidates = state_matches[mask_price]
    
    # Prioritize candidates
    if len(candidates) > 10:
        candidates['price_diff'] = abs(candidates['price'] - target_price)
        final_list = candidates.sort_values('price_diff').head(7)
    else:
        final_list = candidates.head(7)
        
    return final_list.to_dict('records')

# --- 4. SIDEBAR INPUTS ---
st.sidebar.title("🏡 Property Details")

clean_state_names = [s for s in state_te_map.keys() if s in US_STATES]
clean_state_names.sort()

selected_state = st.sidebar.selectbox("Location", clean_state_names, index=clean_state_names.index("California") if "California" in clean_state_names else 0)

bed = get_custom_input("Bedrooms", [1, 2, 3, 4, 5, 6], default_idx=2, number_type=int)
bath = get_custom_input("Bathrooms", [1, 2, 3, 4, 5], default_idx=1, number_type=int)
sqft = get_custom_input("House Size (sqft)", [500, 1000, 1500, 2000, 2500, 3000, 4000], default_idx=3, number_type=int)
acre = get_custom_input("Acres", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0], default_idx=1, number_type=float)

status_val = "For Sale"

# --- 5. MAIN LAYOUT ---
st.title(f"Real Estate Analytics: {selected_state}")
st.markdown("---")

predicted_price = predict_price(selected_state, bed, bath, sqft, acre, status_val)

col_map, col_list = st.columns([1.8, 1.2])

with col_map:
    st.subheader("NATIONAL PRICE HEATMAP")
    
    @st.cache_data
    def get_map_data(b, ba, s, a):
        data = []
        for st_name in clean_state_names:
            if st_name == "Puerto Rico": continue
            p = predict_price(st_name, b, ba, s, a, "For Sale")
            code = US_STATES.get(st_name)
            if code:
                data.append({"State": st_name, "Code": code, "Price": p})
        return pd.DataFrame(data)

    map_df = get_map_data(bed, bath, sqft, acre)

    if not map_df.empty:
        fig = px.choropleth(
            map_df,
            locations='Code',
            locationmode="USA-states",
            color='Price',
            scope="usa",
            color_continuous_scale="RdYlGn_r",
            hover_name="State",
            hover_data={"Code": False, "Price": ":$,.0f"}
        )
        fig.update_traces(marker_line_color='white', marker_line_width=2)
        fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0}, geo=dict(bgcolor='rgba(0,0,0,0)'), height=600)
        
        sel_code = US_STATES.get(selected_state)
        if sel_code:
            fig.add_scattergeo(
                locations=[sel_code], locationmode="USA-states",
                text=[selected_state], mode='text',
                textfont=dict(color="black", size=12, family="Arial Black")
            )
        st.plotly_chart(fig, use_container_width=True)

with col_list:
    st.markdown(f"<h2 style='font-size: 2.2em; margin-bottom: 0px;'>Target Valuation: <span style='color: #2e7d32;'>${predicted_price:,.0f}</span></h2>", unsafe_allow_html=True)
    
    st.markdown("#### Comparable Listings")
    
    listings = find_comparables(real_data_df, predicted_price, selected_state, bed, bath)
    
    # --- CSS STYLING ---
    st.markdown("""
    <style>
    .card-container { 
        padding: 15px; 
        border-radius: 12px; 
        margin-bottom: 12px; 
        background-color: #152c4f; 
        color: white; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .street-name { 
        color: white !important; 
        font-weight: bold; 
        font-size: 1.3em; 
        margin-bottom: 8px;
    }
    
    .price-tag { 
        color: white !important; /* UPDATED: Now White */
        font-weight: bold; 
        font-size: 1.4em; 
        text-align: right;
    }
    
    .diff-tag { 
        font-size: 1.0em; 
        text-align: right;
        opacity: 0.9;
        font-weight: bold;
    }
    
    .match-green { color: #4ade80; font-weight: bold; font-size: 1.1em; }
    .match-red { color: #f87171; font-weight: bold; font-size: 1.1em; }
    .match-white { color: white; font-weight: bold; font-size: 1.1em; }
    
    .detail-row {
        margin-top: 5px;
        font-size: 1.1em;
    }
    </style>
    """, unsafe_allow_html=True)

    if not listings:
        st.warning("No comparable listings found in the dataset for these criteria.")
    else:
        for item in listings:
            # 1. FIX: Safe NaN Handling
            street = item.get('street', 'Unknown Street')
            if pd.isna(street): street = "Street Unknown"
            
            # Use safe conversion for bed/bath/sqft
            raw_bed = item.get('bed', 0)
            list_bed = int(raw_bed) if pd.notna(raw_bed) else 0

            raw_bath = item.get('bath', 0)
            list_bath = int(raw_bath) if pd.notna(raw_bath) else 0

            raw_sqft = item.get('house_size', 0)
            list_sqft = int(raw_sqft) if pd.notna(raw_sqft) else 0

            raw_acre = item.get('acre_lot', 0)
            list_acre = raw_acre if pd.notna(raw_acre) else 0
            
            # Price Calc
            price_val = item['price']
            diff = price_val - predicted_price
            pct_diff = (diff / predicted_price) * 100
            
            # 2. UPDATED: Color Logic for Difference
            if diff > 0:
                diff_str = f"{abs(pct_diff):.1f}% more expensive"
                diff_color = "#f87171" # Red
            elif diff < 0:
                diff_str = f"{abs(pct_diff):.1f}% cheaper"
                diff_color = "#4ade80" # Green
            else:
                diff_str = "Same Price"
                diff_color = "white"

            # Bed Logic
            if list_bed == bed:
                bed_html = f"<span class='match-green'>{list_bed} Bed</span>"
            else:
                bed_html = f"<span class='match-red'>{list_bed} Bed</span>"
                
            # Bath Logic
            if list_bath == bath:
                bath_html = f"<span class='match-green'>{list_bath} Bath</span>"
            else:
                bath_html = f"<span class='match-red'>{list_bath} Bath</span>"
                
            # Sqft & Acre Logic (Always White)
            sqft_html = f"<span class='match-white'>{list_sqft:,} sqft</span>"
            acre_html = f"<span class='match-white'>{list_acre} ac</span>"

            
            # HTML Structure
            html_card = f"""
            <div class="card-container">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div style="width: 65%;">
                        <div class="street-name">{street}</div>
                        <div class="detail-row">
                            {bed_html} • {bath_html} • {sqft_html} • {acre_html}
                        </div>
                    </div>
                    <div style="width: 35%;">
                        <div class="price-tag">${price_val:,.0f}</div>
                        <div class="diff-tag" style="color: {diff_color};">
                            {diff_str}
                        </div>
                    </div>
                </div>
            </div>
            """
            st.markdown(html_card, unsafe_allow_html=True)