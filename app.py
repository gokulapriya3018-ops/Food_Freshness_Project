import streamlit as st
import numpy as np
import pandas as pd
import joblib
import random
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
from geopy.geocoders import Nominatim

# ---------------- PAGE ----------------
st.set_page_config(layout="wide")

# ---------------- LOAD MODELS ----------------
reg = joblib.load("shelf_life_model.pkl")
clf = joblib.load("center_classifier.pkl")
cols = joblib.load("classifier_cols.pkl")

# ---------------- GEO ----------------
geolocator = Nominatim(user_agent="aegis_app")

@st.cache_data
def get_coord(place):
    try:
        loc = geolocator.geocode(place)
        if loc:
            return [loc.latitude, loc.longitude]
    except:
        pass
    return None

def valid_coord(coord):
    return coord is not None and isinstance(coord,list) and len(coord)==2

# ---------------- TITLE ----------------
st.markdown("## 🚚 Aegis Harvest – Spoilage Shield")

# ---------------- SIDEBAR ----------------
st.sidebar.header("📍 Locations")
source_name = st.sidebar.text_input("Source","Chennai")
dest_name = st.sidebar.text_input("Destination","Bangalore")
centerA_name = st.sidebar.text_input("Center A","Vellore")
centerB_name = st.sidebar.text_input("Center B","Tirupati")

source = get_coord(source_name)
dest_original = get_coord(dest_name)
centerA = get_coord(centerA_name)
centerB = get_coord(centerB_name)

# ---------------- TELEMETRY ----------------
st.sidebar.header("📡 Telemetry")
live = st.sidebar.checkbox("Live Streaming")

temp = st.sidebar.slider("Temperature",0,50,5)
humidity = st.sidebar.slider("Humidity",0,100,60)
vibration = st.sidebar.slider("Vibration",0.0,1.0,0.2)
distance = st.sidebar.slider("Distance",0,500,100)

# ---------------- CENTER PARAMS ----------------
st.sidebar.header("Center A")
dist_a = st.sidebar.slider("Dist A",0,200,50)
road_a = st.sidebar.selectbox("Road A",["Clear","Traffic","Construction","Blocked"])
cap_a = st.sidebar.slider("Cap A",0,100,60)

st.sidebar.header("Center B")
dist_b = st.sidebar.slider("Dist B",0,200,70)
road_b = st.sidebar.selectbox("Road B",["Clear","Traffic","Construction","Blocked"])
cap_b = st.sidebar.slider("Cap B",0,100,40)

# ---------------- LIVE STREAM ----------------
if live:
    temp += random.uniform(-1,1)
    humidity += random.uniform(-2,2)
    vibration += random.uniform(-0.05,0.05)
    distance = max(0,distance-1)

# ---------------- PREDICT ----------------
days_left = reg.predict(np.array([[temp,humidity,vibration,distance]]))[0]

# ---------------- REROUTE ----------------
road_map={"Clear":1,"Traffic":1.5,"Construction":2,"Blocked":999}

def survival_margin(dist,road,cap):
    if road=="Blocked":
        return -999
    travel = dist*road_map[road]/60
    if cap>90:
        travel *= 1.3
    return days_left - travel

sm_o = days_left - (distance/60)
sm_a = survival_margin(dist_a,road_a,cap_a)
sm_b = survival_margin(dist_b,road_b,cap_b)

marg={"Original":sm_o,"Center A":sm_a,"Center B":sm_b}
best=max(marg,key=marg.get)

if all(v<0 for v in marg.values()):
    best="Dump"

# ---------------- SAFE / MEDIUM / RISK ----------------
if days_left > 4:
    risk_level = "SAFE"
elif days_left > 2:
    risk_level = "MEDIUM"
else:
    risk_level = "RISK"

# ---------------- CHAOS ----------------
if st.sidebar.button("🔥 Cooling Failure"):
    temp=40;humidity=90;vibration=0.8
    days_left = reg.predict(np.array([[temp,humidity,vibration,distance]]))[0]
    st.error("Cooling failure simulated")

# ---------------- TOP METRICS ----------------
c1,c2,c3,c4 = st.columns(4)
c1.metric("🌡 Temp",f"{temp:.1f}")
c2.metric("💧 Humidity",f"{humidity:.1f}")
c3.metric("📦 Vibration",f"{vibration:.2f}")
c4.metric("📍 Distance",distance)

# ---------------- GAUGE ----------------
fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=days_left,
    title={'text':"Shelf Life"},
    gauge={'axis':{'range':[0,10]},
           'bar':{'color':"green" if risk_level=="SAFE" else "orange" if risk_level=="MEDIUM" else "red"}}
))
st.plotly_chart(fig,use_container_width=True)

# ---------------- RISK ALERT BADGE ----------------
if risk_level=="SAFE":
    st.success("🟢 SAFE – Product stable")
elif risk_level=="MEDIUM":
    st.warning("🟡 MEDIUM – Monitor closely")
else:
    st.error("🔴 RISK – Immediate action")

# ---------------- CLASSIFIER ----------------
row=pd.DataFrame([[temp,humidity,vibration,distance,
                   dist_a,road_a,cap_a,dist_b,road_b,cap_b]],
columns=["Temp_C","Humidity_Pct","Vibration_G","Distance_KM",
         "Dist_A_KM","Road_A","Cap_A_Pct","Dist_B_KM","Road_B","Cap_B_Pct"])

row=pd.get_dummies(row)
row=row.reindex(columns=cols,fill_value=0)
st.info(f"🤖 AI Suggested Center: {clf.predict(row)[0]}")

# ---------------- MAP ----------------
st.subheader("🗺 Live Route Map")

dest = dest_original
if best=="Center A":
    dest=centerA
elif best=="Center B":
    dest=centerB

def move(start,end,p):
    if valid_coord(start) and valid_coord(end):
        return [start[0]+(end[0]-start[0])*p,
                start[1]+(end[1]-start[1])*p]
    return start

# ultra smooth progress
p=1-distance/500
p=max(0,min(1,p))
truck_pos = move(source,dest,p)

# ---------------- MAP RENDER ----------------
if valid_coord(source):

    m = folium.Map(location=source, zoom_start=7)

    folium.Marker(source,tooltip="Source",icon=folium.Icon(color="blue")).add_to(m)

    if valid_coord(dest_original):
        folium.Marker(dest_original,tooltip="Original",icon=folium.Icon(color="purple")).add_to(m)

    if valid_coord(centerA):
        folium.Marker(centerA,tooltip="Center A",icon=folium.Icon(color="green")).add_to(m)

    if valid_coord(centerB):
        folium.Marker(centerB,tooltip="Center B",icon=folium.Icon(color="red")).add_to(m)

    if valid_coord(truck_pos):
        folium.Marker(truck_pos,tooltip="Truck",icon=folium.Icon(color="orange")).add_to(m)

    if valid_coord(source) and valid_coord(dest):
        color = "green" if risk_level=="SAFE" else "orange" if risk_level=="MEDIUM" else "red"
        folium.PolyLine([source,dest],color=color,weight=6).add_to(m)

    st_folium(m,width=1000)

else:
    st.error("❌ Source location not found")
    
# ---------------- EMERGENCY MARKET PIVOT ENGINE ----------------

st.subheader("🚨 Market Pivot Engine (Emergency Triage)")

secondary_markets = [
    {"name":"Plant Alpha","industry":"Industrial Juice Processor","recovery":0.65,"dist":30},
    {"name":"Market Beta","industry":"Local Wholesale Clearance","recovery":0.40,"dist":20},
    {"name":"BioFuel Gamma","industry":"Ethanol / Fertilizer Plant","recovery":0.15,"dist":15}
]

time_to_dest = distance/60
triage_trigger = days_left < time_to_dest

cargo_value = 700000

if triage_trigger:

    st.error("⚠ Cargo cannot reach original destination → Evaluating rescue network")

    rescue_results = []

    for m in secondary_markets:

        rescue_time = m["dist"]/60
        survival_margin = days_left - rescue_time
        feasible = survival_margin > 0

        score = m["recovery"] * max(survival_margin,0)
        recovered_value = cargo_value * m["recovery"]

        rescue_results.append({
            "Destination": m["name"],
            "Industry": m["industry"],
            "Travel Time": round(rescue_time,2),
            "Survival Margin": round(survival_margin,2),
            "Recovery %": int(m["recovery"]*100),
            "Loss Prevented ₹": int(recovered_value),
            "Feasible": "YES" if feasible else "NO",
            "Score": score
        })

    # Convert to dataframe
    df_rescue = pd.DataFrame(rescue_results)

    # Ranking
    df_rescue = df_rescue.sort_values("Score",ascending=False).reset_index(drop=True)

    # Highlight best feasible
    best = df_rescue[df_rescue["Feasible"]=="YES"].head(1)

    # Display best
    if not best.empty:
        st.success(f"""
         BEST RESCUE → {best.iloc[0]['Destination']}

        Recovery: {best.iloc[0]['Recovery %']}%  
        Loss Prevented: ₹{best.iloc[0]['Loss Prevented ₹']:,}
        """)
    else:
        st.error(" No feasible rescue → Dump required")

    # Ranking table
    st.write("###  Rescue Network Ranking")
    st.dataframe(df_rescue, use_container_width=True)

else:
    st.info("✔ Primary destination reachable — No pivot required")
    