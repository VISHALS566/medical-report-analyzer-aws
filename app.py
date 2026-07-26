import os
import time
import json
import requests
import pandas as pd
import numpy as np
import math
import re
from math import radians, sin, cos, sqrt, asin
from flask import Flask, render_template, request, jsonify, send_file
from dotenv import load_dotenv
from PIL import Image
from fpdf import FPDF
from werkzeug.utils import secure_filename
import boto3
from botocore.exceptions import NoCredentialsError, PartialCredentialsError

# --- AWS S3 CONFIGURATION ---
s3_client = boto3.client('s3')
S3_BUCKET_NAME = "medical-report-storage-vishal"

# --- NEW IMPORTS FOR RAG & AI ---
from pinecone import Pinecone
from langchain_groq import ChatGroq

# Ensure .env is loaded from the exact directory app.py is in
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
load_dotenv(env_path)
app = Flask(__name__)

# --- CONFIGURATION ---
UPLOAD_FOLDER = '/tmp/uploads'
OUTPUT_FOLDER = '/tmp/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
API_NINJAS_KEY = os.getenv("API_NINJAS_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_KEY = "pcsk_6dPaFR_TvSs7euNhKjG8tmiaKoQvJ4xZ7AoGwoZkjPHmxnTae3ELTubUbz4pxmh4toR48n"
HIDDEN_CSV_URL = os.getenv("HIDDEN_CSV_URL1") # Ensure this is set in your .env
LOCALITY_BIN_ID = os.getenv("LOCALITY_BIN_ID")
JSONBIN_KEY = os.getenv("JSONBIN_MASTER_KEY")






# --- INITIALIZE AI CLIENTS ---
# 1. Pinecone (The Database)
try:
    pc = Pinecone(api_key=PINECONE_KEY)
    rag_index = pc.Index("newmedical")
    print("✅ Pinecone 'newmedical' index connected.")
except Exception as e:
    print(f"WARNING: Pinecone connection failed: {e}")
    rag_index = None

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,
    api_key=GROQ_API_KEY
)


def haversine(lat1, lon1, lat2, lon2):
    """Calculates the great circle distance between two points."""
    if any(x == 0 for x in [lat1, lon1, lat2, lon2]): return 0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = sin((lat2-lat1)/2)**2 + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)**2
    return 6371 * 2 * asin(sqrt(a))

def fetch_osrm_data(lat1, lon1, lat2, lon2):
    """Fetches real driving route geometry and distance."""
    try:
        url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
        r = requests.get(url, timeout=3)
        if r.status_code == 200:
            d = r.json()
            if "routes" in d and len(d["routes"]) > 0:
                route = d["routes"][0]
                geometry = route["geometry"]
                distance_km = route["distance"] / 1000
                duration_mins = route["duration"] / 60  
                return geometry, distance_km, duration_mins
    except: pass
    return None, 0, 0

def fetch_jsonbin(bin_id):
    """Fetches locality data from JSONBin.io."""
    if not bin_id or not JSONBIN_KEY: return {}
    url = f"https://api.jsonbin.io/v3/b/{bin_id}/latest"
    headers = {"X-Master-Key": JSONBIN_KEY}
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            return resp.json().get("record", {})
    except: pass
    return {}


def get_ai_coordinates(place_name):
    """
    Asks the LLM for the latitude and longitude of a specific place in Chennai
    using a single string prompt.
    """
    prompt = f"""
    You are a Geospatial Assistant for Chennai, India.
    User will give you a place name (company, college, landmark).
    You must return EXACTLY the Latitude and Longitude in this format:
    lat,lon
    
    Example:
    User: "Tidel Park"
    Output: 12.9892, 80.2483
    
    User: "VIT Chennai"
    Output: 12.8406, 80.1534
    
    If you absolutely do not know, return: 0,0
    DO NOT output any other text. Just the numbers.
    
    User Request: {place_name}
    """
    
    try:
        # Note: Using 'llm' because that's what we named the Groq client in app.py
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        match = re.search(r"(-?\d+\.\d+),\s*(-?\d+\.\d+)", content)
        if match:
            return (float(match.group(1)), float(match.group(2)))
        return (0.0, 0.0)
    except:
        return (0.0, 0.0)
    
# --- NEW LLM TRIAGE FUNCTION ---
def analyze_severity_with_llm(symptoms_text):
    """
    Uses Groq/Llama-3 to classify severity and specialty.
    """
    prompt = f"""
    You are an Emergency Triage AI. Analyze the patient's symptoms and classify them strictly into JSON format.

    INPUT SYMPTOMS: "{symptoms_text}"

    RULES:
    1. Determine the 'specialty' (e.g., Cardiology, Orthopedics, General Medicine, Neurology, Ophthalmology).
    2. Assign a 'severity_score' from 1 (mild) to 10 (life-threatening).
    3. Assign a 'triage_color':
       - RED: Immediate emergency (Stroke, Heart Attack, Severe Trauma, Breathlessness).
       - YELLOW: Urgent but stable (Fractures, High Fever, Persistent Pain).
       - GREEN: Non-urgent (Mild Cold, Skin Rash, Routine).
    4. Set 'is_emergency': true if Red, else false.

    OUTPUT FORMAT (Pure JSON only, no markdown):
    {{
        "score": <int>,
        "color": "<string>",
        "specialty": "<string>",
        "is_emergency": <bool>,
        "alert_msg": "<Short warning message>"
    }}
    """
    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        # Clean markdown if present
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()
        return json.loads(content)
    except Exception as e:
        print(f"LLM Triage Error: {e}")
        return {"score": 5, "color": "YELLOW", "specialty": "General Medicine", "alert_msg": "Consult a doctor."}

class ChennaiGeoEngine:
    def __init__(self):
        self.coords_db = fetch_jsonbin(LOCALITY_BIN_ID)
        if not self.coords_db: self.coords_db = {}

    def get_route_geometry(self, lat1, lon1, lat2, lon2):
        geom, distance, duration = fetch_osrm_data(lat1, lon1, lat2, lon2)
        if distance > 0:
            return geom, distance, duration
        return None, haversine(lat1, lon1, lat2, lon2), 3*haversine(lat1, lon1, lat2, lon2)

    def resolve_location(self, query):
        """Resolves text location to Lat/Lon with LLM Fallback."""
        clean = str(query).lower().strip()
        
        # 1. Check Internal Database (JSONBin)
        for key in self.coords_db:
            if key in clean:
                val = self.coords_db[key]
                return (float(val[0]), float(val[1])), "Database"

        # 2. Check LLM (The logic you requested)
        try:
            print(f"DEBUG: Asking AI for coordinates of '{query}'...")
            llm_lat_lon = get_ai_coordinates(clean)
            if llm_lat_lon and llm_lat_lon != (0.0, 0.0):
                return llm_lat_lon, "LLM Generated"
        except Exception as e:
            print(f"LLM Geo Error: {e}")

        # 3. Check Online (Nominatim Fallback)
        try:
            url = "https://nominatim.openstreetmap.org/search"
            resp = requests.get(url, params={'q': f"{query}, Chennai", 'format': 'json', 'limit': 1}, headers={'User-Agent': 'ReloApp/1.0'}, timeout=2)
            if resp.status_code == 200 and resp.json():
                d = resp.json()[0]
                return (float(d['lat']), float(d['lon'])), "Online"
        except: pass
        
        return (0.0, 0.0), "Unknown"

    def generate_map_html_string(self, user_coords, route_geometry, hospitals_list):
        """Generates a Leaflet Map HTML string."""
        user_data = []
        if user_coords and user_coords[0] != 0:
            user_data.append({
                "lat": user_coords[0],
                "lon": user_coords[1],
                "popup": "<b>Your Location</b>"
            })

        hosp_data = []
        if hospitals_list:
            for h in hospitals_list:
                time_info = h.get('time', 'N/A')
                hosp_data.append({
                    "lat": h['lat'],
                    "lon": h['lon'],
                    "popup": f"<b>{h['name']}</b><br>{h['dist']} km<br>{time_info}"
                })

        route_json = json.dumps(route_geometry) if route_geometry else "null"

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8" />
            <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
            <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
            <style>
                body {{ margin: 0; padding: 0; }}
                #map {{ width: 100%; height: 500px; border-radius: 12px; }}
            </style>
        </head>
        <body>
            <div id="map"></div>
            <script>
                var map = L.map('map').setView([13.05, 80.23], 11);
                L.tileLayer('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png', {{
                    attribution: '© OpenStreetMap © CARTO', maxZoom: 19
                }}).addTo(map);

                var user_loc = {json.dumps(user_data)};
                var hospitals = {json.dumps(hosp_data)};
                var route = {route_json};
                var bounds = L.latLngBounds();

                // Plot User
                user_loc.forEach(function(w) {{
                    var icon = L.icon({{
                        iconUrl: 'https://cdn-icons-png.flaticon.com/512/3005/3005357.png',
                        iconSize: [32, 32], iconAnchor: [16, 32], popupAnchor: [0, -32]
                    }});
                    L.marker([w.lat, w.lon], {{icon: icon}}).addTo(map).bindPopup(w.popup);
                    bounds.extend([w.lat, w.lon]);
                }});

                // Plot Hospitals
                hospitals.forEach(function(h) {{
                    var icon = L.icon({{
                        iconUrl: 'https://cdn-icons-png.flaticon.com/512/4320/4320371.png',
                        iconSize: [24, 24], iconAnchor: [12, 24], popupAnchor: [0, -24]
                    }});
                    L.marker([h.lat, h.lon], {{icon: icon}}).addTo(map).bindPopup(h.popup);
                    bounds.extend([h.lat, h.lon]);
                }});

                // Plot Route
                if (route) {{
                    L.geoJSON(route, {{ style: {{ color: '#3388ff', weight: 5, opacity: 0.7 }} }}).addTo(map);
                }}

                if (user_loc.length > 0 || hospitals.length > 0) {{
                    map.fitBounds(bounds, {{padding: [50, 50]}});
                }}
            </script>
        </body>
        </html>
        """
        return html

class HospitalEngine:
    def __init__(self):
        self.csv_url = HIDDEN_CSV_URL
        self.data = None
        if self.csv_url:
            try:
                print(f"DEBUG: Attempting to load CSV from {self.csv_url}...")
                # Added error_bad_lines=False (for older pandas) or on_bad_lines='skip'
                try:
                    self.data = pd.read_csv(self.csv_url, on_bad_lines='skip')
                except TypeError:
                    self.data = pd.read_csv(self.csv_url, error_bad_lines=False)
                
                # Clean column names
                self.data.columns = [c.strip().lower() for c in self.data.columns]
                print(f"DEBUG: Columns found: {self.data.columns.tolist()}")

                # --- MANUAL MAPPING FOR YOUR CSV ---
                self.name_col = 'name'
                self.addr_col = 'full_address'
                self.lat_col = 'latitude'
                self.lon_col = 'longitude'
                self.spec_col = 'Specialty'
                
                # Verify columns exist
                if self.lat_col not in self.data.columns or self.lon_col not in self.data.columns:
                    raise ValueError(f"Missing lat/lon columns. Found: {self.data.columns.tolist()}")

                # Clean Data
                self.data = self.data.dropna(subset=[self.lat_col, self.lon_col])
                self.data[self.lat_col] = self.data[self.lat_col].astype(float)
                self.data[self.lon_col] = self.data[self.lon_col].astype(float)
                print(f"DEBUG: Successfully loaded {len(self.data)} hospitals from CSV.")

            except Exception as e:
                print(f"❌ ERROR Loading CSV: {e}")
                self.data = None # Trigger fallback below

        # 2. Safety Fallback (If CSV fails, use this so app doesn't break)
        if self.data is None or self.data.empty:
            print("⚠️ WARNING: Using Fallback (Hardcoded) Hospital Data.")
            self.data = pd.DataFrame({
                'name': ['Apollo Main Hospital (Fallback)', 'MIOT International', 'Fortis Malar', 'Billroth Hospital', 'Sri Ramachandra Medical Centre'], 
                'full_address': ['Greams Lane, Chennai', 'Manapakkam, Chennai', 'Gandhi Nagar, Adyar', 'Shenoy Nagar, Chennai', 'Porur, Chennai'],
                'latitude': [13.064, 13.027, 13.006, 13.078, 13.033], 
                'longitude': [80.250, 80.180, 80.257, 80.228, 80.158]
            })
            self.name_col = 'name'
            self.addr_col = 'full_address'
            self.lat_col = 'latitude'
            self.lon_col = 'longitude'

    def find_nearest_n(self, lat, lon, n=5, required_specialty=None):
        if self.data is None or lat == 0: return []
    
        # Work on the full dataset
        df_full = self.data.copy()
        
        # 1. PRE-CALCULATE DISTANCE FOR EVERYONE
        # We need this for sorting later, but we won't filter by it yet.
        df_full["approx_km"] = df_full.apply(lambda r: haversine(lat, lon, r[self.lat_col], r[self.lon_col]), axis=1)
        
        # 2. DEFINE COLUMNS
        last_col_series = df_full.iloc[:, -1].astype(str) # Specialty Column
        name_series = df_full[self.name_col].astype(str)  # Name Column
        
        # 3. DEFINE LISTS
        specialists_df = pd.DataFrame()
        backups_df = pd.DataFrame()

        if required_specialty and required_specialty.lower() != "general medicine":
            target = required_specialty.lower()
            
            # --- A. DEFINE SEARCH TERMS ---
            if "ortho" in target:
                spec_regex = "ortho|bone|fracture|kattu|joint|spine"
            elif "psych" in target:
                spec_regex = "psych|mental|mind"
            elif "cardio" in target:
                spec_regex = "cardio|heart"
            else:
                spec_regex = target

            # --- B. FIND SPECIALISTS (GLOBAL SCAN) ---
            # checking the LAST column for the keyword (e.g. "Ortho")
            mask_specialist = last_col_series.str.contains(spec_regex, case=False, na=False)
            
            specialists_df = df_full[mask_specialist].copy()
            specialists_df['match_type'] = "Specialist"
            specialists_df['match_priority'] = 0 # Top Priority
            
            # Sort specialists by distance immediately
            specialists_df = specialists_df.sort_values("approx_km")

            # --- C. FIND BACKUPS (GENERAL HOSPITALS) ---
            # We search the REST of the data (exclude rows we already found in specialists_df)
            
            # 1. Must contain "General" or "Multi"
            backup_regex = "general|multi|family medicine|internal medicine"
            mask_general = last_col_series.str.contains(backup_regex, case=False, na=False)
            
            # 2. STRICT BLACKLIST (Kill Vasan Eye Care)
            banned_words = "eye|ophthal|opthal|vision|netra|retina|dental|tooth|teeth|skin|derma|hair|opticals|lasik"
            mask_banned_name = name_series.str.contains(banned_words, case=False, na=False)
            mask_banned_spec = last_col_series.str.contains(banned_words, case=False, na=False)
            mask_is_banned = mask_banned_name | mask_banned_spec

            # 3. Exclude already found specialists
            mask_not_specialist = ~df_full.index.isin(specialists_df.index)

            # Apply Logic
            backups_df = df_full[mask_general & (~mask_is_banned) & mask_not_specialist].copy()
            backups_df['match_type'] = "General Hospital (Backup)"
            backups_df['match_priority'] = 1 # Lower Priority
            
            # Sort backups by distance
            backups_df = backups_df.sort_values("approx_km")

            # --- D. COMBINE ---
            # Put Specialists ON TOP, Backups BELOW
            candidates = pd.concat([specialists_df, backups_df])
            
        else:
            # General Medicine Logic
            banned_words = "eye|ophthal|opthal|vision|netra|retina|dental|tooth|teeth|skin|derma|hair"
            mask_banned = last_col_series.str.contains(banned_words, case=False, na=False) | \
                          name_series.str.contains(banned_words, case=False, na=False)
            
            candidates = df_full[~mask_banned].sort_values("approx_km")
            candidates['match_type'] = "Nearest Facility"
            candidates['match_priority'] = 0

        # --- E. FINAL SLICE & API CALL ---
        # Now we have a list: [Ortho 10km, Ortho 50km, General 1km, General 2km...]
        # We take the top N * 2 to send to API
        candidates = candidates.head(n * 2).head(25)

        if candidates.empty: return []

        results = []
        try:
            # OSRM API Call
            coords_str = f"{lon},{lat};" + ";".join([f"{r[self.lon_col]},{r[self.lat_col]}" for _, r in candidates.iterrows()])
            dest_indices = ";".join([str(i+1) for i in range(len(candidates))])
            
            url = f"http://router.project-osrm.org/table/v1/driving/{coords_str}?sources=0&destinations={dest_indices}&annotations=duration,distance"
            resp = requests.get(url, timeout=5)
            
            if resp.status_code == 200:
                data = resp.json()
                durations = data["durations"][0] 
                distances = data["distances"][0] 
            
                for i, (_, row) in enumerate(candidates.iterrows()):
                    if durations[i] is None: continue 

                    # FINAL GATEKEEPER: Double check name one last time
                    name_check = str(row[self.name_col]).lower()
                    if any(x in name_check for x in ["eye", "ophthal", "dental", "skin", "vision"]):
                         continue 

                    results.append({
                        "name": row[self.name_col],
                        "address": str(row[self.addr_col])[:40] + "...",
                        "dist": round(distances[i] / 1000, 2), 
                        "time": f"{int(round(durations[i] / 60, 0))} mins", 
                        "lat": row[self.lat_col],
                        "lon": row[self.lon_col],
                        "match_type": row['match_type'],
                        "match_priority": row['match_priority']
                    })
        except Exception as e:
             # Fallback
             for _, row in candidates.iterrows():
                name_check = str(row[self.name_col]).lower()
                if any(x in name_check for x in ["eye", "ophthal", "dental", "skin", "vision"]):
                         continue
                         
                results.append({
                    "name": row[self.name_col],
                    "address": str(row[self.addr_col])[:40] + "...",
                    "dist": round(row["approx_km"], 2),
                    "time": f"{int(row['approx_km']*3)} mins (Est)",
                    "lat": row[self.lat_col],
                    "lon": row[self.lon_col],
                    "match_type": row['match_type'] + " (Approx)",
                    "match_priority": row['match_priority']
                })

        # IMPORTANT: Sort by Priority (0 vs 1) first, then Driving Distance
        results.sort(key=lambda x: (x['match_priority'], x['dist']))
        
        return results[:n]

    

# Initialize Engines
geo_engine = ChennaiGeoEngine()
hospital_engine = HospitalEngine()

# ==========================================
#  PART 2: PINECONE RAG LOGIC (The Doctor)
# ==========================================

def get_medical_rag_prediction(symptoms):
    """
    1. Embeds symptoms via Pinecone Inference.
    2. Retrieves top medical context.
    3. Asks LLM to identify Top 5 diseases + Descriptions.
    """
    if not rag_index:
        print("DEBUG: Pinecone Index is NOT connected.")
        return [{"disease": "System Error", "description": "Medical Database Unavailable."}]

    try:
        print(f"DEBUG: Embedding symptoms: {symptoms[:50]}...")
        # 1. Embed
        query_embedding = pc.inference.embed(
            model="multilingual-e5-large",
            inputs=[symptoms],
            parameters={"input_type": "query"}
        )
        
        # 2. Retrieve
        print("DEBUG: Querying Pinecone...")
        results = rag_index.query(
            vector=query_embedding.data[0]['values'],
            top_k=5, 
            include_metadata=True
        )
        
        contexts = []
        for match in results['matches']:
            text = match['metadata'].get('Trusted_Text', '')
            contexts.append(text)
        
        context_block = "\n\n".join(contexts)
        
        # 3. Reason (LLM)
        print("DEBUG: Asking LLM...")
        prompt = f"""
        You are a Medical Diagnostic AI.
        Based on the user's symptoms and the trusted context below, identify the Top 5 most likely diseases.
        
        RULES:
        1. OUTPUT ONLY PURE JSON. DO NOT WRITE "Here is the json" or any intro text.
        2. Format: [ {{"disease": "Disease Name", "description": "Short explanation."}} ]
        3. If you don't know, return an empty list: []
        4. At last from trusted sources gather informations and tell to user ( saying the predicted disease name ) combining all of the possible symptoms the user has given and all the possible diseases we have fetched from context.
        
        CONTEXT:
        {context_block}
        
        SYMPTOMS:
        {symptoms}
        """
        
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        # --- DEBUG LOGGING ---
        print(f"DEBUG: LLM Raw Response: {content}") 
        # ---------------------

        # 4. Robust JSON Extraction (Finds the list [ ... ] inside text)
        try:
            start_index = content.find('[')
            end_index = content.rfind(']') + 1
            
            if start_index == -1 or end_index == 0:
                raise ValueError("No JSON list found in response")
                
            clean_json = content[start_index:end_index]
            return json.loads(clean_json)

        except Exception as parse_error:
            print(f"JSON PARSE ERROR: {parse_error}")
            return [{"disease": "AI Format Error", "description": "The system could not process the AI response. Please try again."}]

    except Exception as e:
        print(f"CRITICAL RAG Error: {e}")
        return [{"disease": "System Error", "description": f"An internal error occurred: {str(e)}"}]


# ==========================================
#  PART 3: FLASK ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index1.html')








@app.route('/predict_disease', methods=['POST'])
def predict_disease():
    """
    New Workflow:
    1. Receives Symptoms.
    2. Calls Pinecone RAG to get Disease Predictions.
    3. Returns JSON.
    """
    data = request.json
    symptoms = data.get('symptoms', '')
    
    if not symptoms:
        return jsonify({"success": False, "message": "No symptoms provided."})

    # Call RAG
    predictions = get_medical_rag_prediction(symptoms)
    triage_info = analyze_severity_with_llm(symptoms)
    return jsonify({
        "success": True,
        "predictions": predictions,
        "triage": triage_info
    })

@app.route('/locate_hospitals', methods=['POST'])
def locate_hospitals():
    """
    New Workflow:
    1. Receives User Location (Text like 'Adyar' OR Lat/Lon from Browser).
    2. Geocodes it.
    3. Finds Nearest Hospitals (using CSV data + OSRM).
    4. Generates HTML Map with Route.
    """
    data = request.json
    location_text = data.get('location_text', '')
    lat_in = data.get('Latitude')
    lon_in = data.get('Longitude')
    
    user_coords = (0, 0)

    # 1. Determine User Coordinates
    if lat_in and lon_in:
        user_coords = (float(lat_in), float(lon_in))
    elif location_text:
        user_coords, _ = geo_engine.resolve_location(location_text)
    
    if user_coords == (0, 0):
        return jsonify({"success": False, "message": "Could not determine location."})

    # 2. Find Hospitals
    nearest_hospitals = hospital_engine.find_nearest_n(user_coords[0], user_coords[1], n=5)
    
    # 3. Get Route to Closest Hospital
    route_geom = None
    if nearest_hospitals:
        closest = nearest_hospitals[0]
        route_geom, _, _ = geo_engine.get_route_geometry(
            user_coords[0], user_coords[1], 
            closest['lat'], closest['lon']
        )
    
    # 4. Generate Map
    map_html = geo_engine.generate_map_html_string(user_coords, route_geom, nearest_hospitals)
    
    return jsonify({
        "success": True,
        "user_coords": user_coords,
        "nearest_hospitals": nearest_hospitals,
        "map_html": map_html
    })

# --- UTILS (OCR & PDF) ---

def optimize_image(image_path, max_size_kb=200):
    file_size = os.path.getsize(image_path) / 1024
    if file_size <= max_size_kb: return image_path
    img = Image.open(image_path)
    if img.mode in ("RGBA", "P"): img = img.convert("RGB")
    if img.width > 1024:
        ratio = 1024 / float(img.width)
        img = img.resize((1024, int(float(img.height) * ratio)), Image.Resampling.LANCZOS)
    optimized_filename = f"compressed_{os.path.basename(image_path)}"
    optimized_path = os.path.join(UPLOAD_FOLDER, optimized_filename)
    img.save(optimized_path, optimize=True, quality=40)
    return optimized_path

def get_ocr_text(image_path):
    url = "https://api.api-ninjas.com/v1/imagetotext"
    with open(image_path, "rb") as img_file:
        files = {"image": img_file}
        headers = {"X-Api-Key": API_NINJAS_KEY}
        resp = requests.post(url, files=files, headers=headers)
        if resp.status_code != 200: raise Exception(f"OCR Error: {resp.text}")
        data = resp.json()
        return " ".join([block["text"].strip() for block in data if block["text"].strip()])

def generate_pdf(text_content, filename):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Medical Report Analysis", ln=True, align="C")
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    safe_text = text_content.encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 6, safe_text)
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    pdf.output(filepath)
    return filepath

@app.route('/analyze', methods=['POST'])
def analyze():
    # Helper to clean up old files
    now = time.time()
    for f in os.listdir(UPLOAD_FOLDER):
        if os.stat(os.path.join(UPLOAD_FOLDER,f)).st_mtime < now - 600: os.remove(os.path.join(UPLOAD_FOLDER,f))

    if 'file' not in request.files: return jsonify({"error": "No file"}), 400
    file = request.files['file']
    if file.filename == '': return jsonify({"error": "No file"}), 400

    filename = f"{int(time.time())}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # --- AWS S3 INTEGRATION: UPLOAD & DOWNLOAD ---
    try:
        s3_client.upload_file(filepath, S3_BUCKET_NAME, filename)
        print(f"✅ Successfully uploaded {filename} to S3 bucket {S3_BUCKET_NAME}")
        
        # Simulate cloud processing by downloading it back from S3
        s3_client.download_file(S3_BUCKET_NAME, filename, filepath)
        print(f"✅ Successfully downloaded {filename} from S3 bucket {S3_BUCKET_NAME} for analysis")
    except Exception as e:
        print(f"⚠️ S3 Error (Continuing locally): {e}")

    try:
        final_path = optimize_image(filepath)
        raw_text = get_ocr_text(final_path)
        
        prompt = f"""
        You are a Medical Report Interpretation AI. You will analyze ANY type of medical document (blood test, scan report, radiology, ECG, discharge summary, PCR, microbiology, biopsy, or any hospital report) and produce two sections:

SECTION 1: PATIENT EXPLANATION
SECTION 2: DOCTOR SUMMARY

Follow these rules exactly:

GENERAL RULES:

NO markdown. Pure text only.
Do not add facts not found in the report.
Do not guess diagnoses, severities, or abnormal values.
Expand medical abbreviations when needed.
Keep the tone calm, neutral, and medically safe.
If reference ranges are missing, explicitly say so.
If meaning is unclear, say “cannot be determined from this report.”
Never dump a long list of numbers without grouping.
Always separate raw values (findings) and value changes (trends).

SECTION 1: PATIENT EXPLANATION (simple, friendly, non-technical)

Write in short paragraphs. Include:
What kind of test/report this is.
What this type of test usually checks for.
A simple explanation of the important values and trends in the report.
Only interpret what is clearly supported by the given data.
Mention when results cannot be judged because reference ranges or clinical context are missing.
End with: “Only your doctor can confirm what these results mean for you.
The explanation must be easy enough for a person with no medical background.
Use everyday language and avoid medical terms unless necessary.
Keep sentences short and direct.
Never repeat all numbers unless they are essential to explain a trend.

SECTION 2: DOCTOR SUMMARY (fast-reading, point-based clinical notes)

Write in short numbered points, like a clinician's quick-review summary.
Include:
Report type (e.g., biochemistry, CBC, radiology, ECG).
Key findings explicitly mentioned in the report.
Trends or comparisons if multiple samples exist.
Relevant systems involved (hepatic, renal, hematologic, etc.).
Possible meaning of trends ONLY based on data (e.g., “trend suggests resolving leukocytosis”).
Limitations such as missing reference ranges, missing history, missing timestamps.
Any recommendations given in the report (if present).
Clinical follow-up required (e.g., “clinical correlation needed”).
Keep the doctor section concise, high-signal, and strictly based on the provided data.
Group raw values by system (Hepatic, Renal, Electrolytes, Hematology).
Show changes using “X→Y” format instead of listing both numbers separately.
Do not mix Findings and Trends. Findings = raw values. Trends = changes only.
Keep the doctor summary highly structured and compressed for speed-reading.
        REPORT: {raw_text}
        """
        response = llm.invoke(prompt)
        analysis_text = response.content
        
        # Suggest hospitals based on analysis text (using RAG/CSV engine now)
        # Note: We just send the analysis text to the frontend, allowing user to click "Find Hospitals" there
        
        pdf_filename = f"Report_{int(time.time())}.pdf"
        generate_pdf(analysis_text, pdf_filename)

        return jsonify({
            "success": True,
            "analysis": analysis_text,
            "pdf_url": f"/download/{pdf_filename}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/update_map_route', methods=['POST'])
def update_map_route():
    """
    Generates a new map with a route to a SPECIFIC hospital selected by the user.
    """
    data = request.json
    user_coords = data.get('user_coords') # [lat, lon]
    target_hospital = data.get('target_hospital') # {lat, lon, name...}
    all_hospitals = data.get('all_hospitals') # List of all hospitals to keep markers

    if not user_coords or not target_hospital:
        return jsonify({"success": False, "error": "Missing data"})

    # Calculate Route to the SELECTED hospital
    route_geom, _, _ = geo_engine.get_route_geometry(
        user_coords[0], user_coords[1], 
        target_hospital['lat'], target_hospital['lon']
    )

    # Generate new Map HTML
    map_html = geo_engine.generate_map_html_string(user_coords, route_geom, all_hospitals)

    return jsonify({
        "success": True,
        "map_html": map_html
    })

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(os.path.join(OUTPUT_FOLDER, filename), as_attachment=True)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)