import pandas as pd
import os
import time
from cerebras.cloud.sdk import Cerebras
from dotenv import load_dotenv

# 1. Setup
load_dotenv()
API_KEY = os.getenv("CEREBRAS_API_KEY")

if not API_KEY:
    print("❌ Error: CEREBRAS_API_KEY not found in .env")
    exit()

client = Cerebras(api_key=API_KEY)

# 2. Load Data
CSV_URL = os.getenv("HIDDEN_CSV_URL1") 

print("📥 Downloading Hospital Data...")
try:
    df = pd.read_csv(CSV_URL, on_bad_lines='skip')
    df.columns = [c.strip().lower() for c in df.columns]
    print(f"✅ Loaded {len(df)} hospitals.")
except Exception as e:
    print(f"❌ Could not load CSV: {e}")
    exit()

# 3. Define the Multi-Label AI Function
def get_specialties_cerebras(hospital_name, address):
    prompt = f"""
    You are an expert Medical Data Analyst for Chennai.
    Identify UP TO 3 medical specialties for this hospital.
    
    Hospital: {hospital_name}
    Address: {address}
    
    Choose from: [General, Cardiology, Orthopedics, Pediatrics, Oncology, Maternity, Eye, Dental, Nephrology, Neurology, Multi-Specialty, Ayush, Diagnostics, ENT, Pulmonology]
    
    Rules:
    - If it is a large famous chain (Apollo, MIOT), start with "Multi-Specialty", then add top 2 known strengths (e.g., "Multi-Specialty, Cardiology, Oncology").
    - If the name implies specific care (e.g. "Ortho & Trauma"), include both "Orthopedics" and "General".
    - If unsure, just return "General".
    
    OUTPUT FORMAT: Comma-separated list ONLY. No periods.
    Example: Cardiology, General
    """
    
    try:
        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b",
            temperature=0.1,
            max_completion_tokens=20, # Increased slightly for multiple words
            top_p=1,
            stream=False
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"   ⚠️ API Error: {e}")
        time.sleep(1) 
        return "General"

# 4. Run the Loop
print("🚀 Cerebras is tagging multiple specialties...")

specialties = []
total = len(df)

for index, row in df.iterrows():
    name = str(row.get('name', '')) 
    addr = str(row.get('full_address', '')) 
    
    if not name or name == 'nan':
        specialties.append("General")
        continue

    # Get multi-tags
    tags = get_specialties_cerebras(name, addr)
    specialties.append(tags)
    
    if index % 20 == 0:
        print(f"   [{index}/{total}] {name} -> {tags}")
    
    time.sleep(0.1)

# 5. Save Data
df['Specialty'] = specialties # Now contains strings like "Cardiology, General"

output_file = "chennai_hospitals_enriched.csv"
df.to_csv(output_file, index=False)

print(f"\n🎉 Done! Saved new data to '{output_file}'")