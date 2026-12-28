import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
import plotly.graph_objects as go

st.set_page_config(
    page_title="Pakistan Epidemiological & Capacity Surveillance",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal clinical light theme styling (no emojis, blue primary #2F62B0, burgundy #9B2C4A)
st.markdown("""
<style>
    .main { background-color: #F4F6F9; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
    h1, h2, h3 { color: #1F2933; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .stMetric { background: #FFFFFF; padding: 14px 16px; border-radius: 8px; border: 1px solid #E4E7EB; }
    div[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E4E7EB; }
</style>
""", unsafe_allow_html=True)

SEED = 0
COLS = {
    'Date': 'date', 'Province': 'province', 'District': 'district',
    'Vent Number of Ventilators allocated for COVID': 'vent_alloc',
    'Vent Number of the allocated COVID Ventilators currently Occupied (by COVID patients)': 'vent_occ',
    'Oxygen No. of Beds with Oxygen Facility allocated for COVID': 'o2_alloc',
    'Oxygen No. of the allocated Beds with Oxygen Facility currently Occupied (by COVID patients)': 'o2_occ',
    'Oxygen Patients on Low Flow Oxygen': 'o2_low',
    'Oxygen Patients on High Flow Oxygen': 'o2_high',
    'Situation Covid-19 Lab Tests in Last 24 hours': 'tests',
    'Situation COVID-19 Lab. Confirmed Cases in Last 24 hours': 'cases',
    'Situation Admitted In Hospital': 'in_hosp',
    'Situation New Patients Admitted in Hospital in last 24 Hour': 'new_adm'
}
STOCK = ['vent_alloc', 'vent_occ', 'o2_alloc', 'o2_occ', 'o2_low', 'o2_high', 'in_hosp']
FLOW = ['tests', 'cases', 'new_adm']
IF_FEATS = ['lc_z', 'lc_g7', 'lc_g3', 'la_g7', 'lo_g7', 'pos_g7']
ML_FEATS = [
    'lc', 'la', 'lo', 'lv', 'pos7', 'high_share', 'l_o2_alloc', 'l_vent_alloc',
    'lc_g7', 'lc_g3', 'la_g7', 'lo_g7', 'lo_g3', 'lv_g7', 'pos_g7', 'lc_z'
]

def std_name(s):
    return s.astype(str).str.strip().str.replace(r'\s+', ' ', regex=True).str.title().str.replace(' And ', ' & ')

def clean_district_df(raw_d):
    rename_map = {k: v for k, v in COLS.items() if k in raw_d.columns}
    d = raw_d.rename(columns=rename_map).copy()
    required = ['date', 'district']
    for r in required:
        if r not in d.columns:
            st.error(f"Missing required column: {r}")
            st.stop()
    if 'province' not in d.columns:
        d['province'] = 'Unknown'
    for col in STOCK + FLOW:
        if col not in d.columns:
            d[col] = np.nan
        else:
            d[col] = pd.to_numeric(d[col], errors='coerce')
            d.loc[d[col] < 0, col] = np.nan

    d['district'] = std_name(d['district'])
    d['province'] = std_name(d['province'])
    pk = d.district.str.upper().isin(['PK', 'PAKISTAN']) | d.province.str.upper().isin(['PK', 'PAKISTAN'])
    d = d[~pk].copy()
    d['date'] = pd.to_datetime(d['date'], errors='coerce')
    d = d.dropna(subset=['date']).drop_duplicates(['date', 'district'], keep='last').copy()

    for occ, alloc in [('o2_occ', 'o2_alloc'), ('vent_occ', 'vent_alloc')]:
        over = d[occ] > d[alloc]
        d.loc[over, alloc] = d.loc[over, occ]
    d.loc[d['cases'] > d['tests'], 'tests'] = np.nan

    parts = []
    for name, g in d.groupby('district'):
        g = g.sort_values('date').set_index('date').asfreq('D')
        g['district'] = name
        g['province'] = g['province'].ffill().bfill()
        g[STOCK] = g[STOCK].ffill(limit=21)
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)

def add_features(df):
    df = df.sort_values(['district', 'date']).copy()
    g = df.groupby('district')
    r7 = lambda c: g[c].transform(lambda s: s.rolling(7, min_periods=4).mean())
    df['cases7'], df['adm7'], df['tests7'] = r7('cases'), r7('new_adm'), r7('tests')
    df['pos7'] = (df['cases7'] / df['tests7'].replace(0, np.nan)).clip(0, 1)
    df['lc'], df['la'] = np.log1p(df['cases7'].fillna(0)), np.log1p(df['adm7'].fillna(0))
    df['lo'], df['lv'] = np.log1p(df['o2_occ'].fillna(0)), np.log1p(df['vent_occ'].fillna(0))
    df['l_o2_alloc'] = np.log1p(df['o2_alloc'].fillna(0))
    df['l_vent_alloc'] = np.log1p(df['vent_alloc'].fillna(0))
    g = df.groupby('district')
    for c in ['lc', 'la', 'lo', 'lv']:
        df[f'{c}_g7'] = df[c] - g[c].shift(7)
        df[f'{c}_g3'] = df[c] - g[c].shift(3)
    df['pos_g7'] = df['pos7'] - g['pos7'].shift(7)
    base_m = g['lc'].transform(lambda s: s.shift(8).rolling(28, min_periods=14).mean())
    base_s = g['lc'].transform(lambda s: s.shift(8).rolling(28, min_periods=14).std())
    df['lc_z'] = (df['lc'] - base_m) / base_s.clip(lower=0.15)
    df['high_share'] = (df['o2_high'] / df['o2_occ'].replace(0, np.nan)).fillna(0.5)
    df['high_share'] = df.groupby('district')['high_share'].transform(lambda s: s.rolling(14, min_periods=1).mean()).fillna(0.5).clip(0, 1)
    return df

def run_cusum(df, k=0.5, h=4.0):
    s_all = np.zeros(len(df))
    a_all = np.zeros(len(df), bool)
    z = df['lc_z'].fillna(0).values
    for _, idx in df.groupby('district').indices.items():
        s = 0.0
        for i in idx:
            s = max(0.0, s + z[i] - k)
            s_all[i] = s
            if s > h:
                a_all[i] = True
                s = 0.0
    return s_all, a_all

@st.cache_resource(show_spinner="Running detection and forecasting models...")
def train_and_score(df_in):
    df = add_features(df_in)
    df['cusum_stat'], df['alert_cusum'] = run_cusum(df)

    # Isolation Forest (fitted on full history available up to 90% of timeline for live scoring)
    x_all = df[IF_FEATS].fillna(0)
    iforest = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED).fit(x_all)
    thr = np.quantile(-iforest.score_samples(x_all), 0.95)
    df['if_score'] = -iforest.score_samples(x_all)
    flag = (df['if_score'] > thr) & (df['lc_g7'].fillna(0) > 0.1)
    df['alert_if'] = flag.astype(float).groupby(df['district']).transform(lambda s: s.rolling(2, min_periods=2).sum()) >= 2

    # Gradient-boosted quantile models (P50 & P90) for oxygen beds at 7, 14, 21 days
    models = {}
    for target, log_col in [('o2_occ', 'lo'), ('vent_occ', 'lv')]:
        for h in [7, 14, 21]:
            y = df.groupby('district')[log_col].shift(-h) - df[log_col]
            valid = y.notna() & df[log_col].notna()
            X_tr = df.loc[valid, ML_FEATS].fillna(0)
            y_tr = y.loc[valid]
            for q in [0.5, 0.9]:
                m = HistGradientBoostingRegressor(
                    loss='quantile', quantile=q, max_iter=150, learning_rate=0.05, random_state=SEED
                )
                m.fit(X_tr, y_tr)
                models[(target, h, q)] = m
    return df, models

# Sidebar
st.sidebar.title("Live Prediction Engine")
st.sidebar.caption("Pakistan Epidemiological & Capacity Surveillance")

uploaded = st.sidebar.file_uploader("Upload District Data (.xlsx or .csv)", type=["xlsx", "csv"])
delivery_delay = st.sidebar.select_slider("Supply Delivery Delay (days)", options=[7, 14, 21], value=14)
rising_buffer = st.sidebar.checkbox("Add 20% rising-case buffer to P90", value=False)

if uploaded is None:
    st.title("Pakistan Epidemiological & Capacity Surveillance")
    st.subheader("Live Outbreak Detection & Oxygen Forecasting Engine")
    st.info(
        "Upload your **COVID_Pakistan_Data_BMES-826.xlsx** (District Daily sheet) or a daily surveillance CSV "
        "in the sidebar to run live **CUSUM**, **Isolation Forest**, and **P50/P90 gradient-boosted forecasts**."
    )
    st.markdown("""
    **What this live engine computes:**
    * **Early-Warning Alarms:** CUSUM statistical threshold and Isolation Forest multi-signal anomaly detection.
    * **Demand Forecasting:** 7-, 14-, and 21-day P50 (likely) and P90 (safe) forecasts for oxygen beds and ventilators.
    * **Oxygen Cylinder Ordering:** Converts forecast bed occupancy into weekly J-type cylinder targets (`L + 7` days).
    """)
    st.stop()

# Load & clean
if uploaded.name.endswith('.xlsx'):
    xls = pd.ExcelFile(uploaded)
    sheet = 'District Daily' if 'District Daily' in xls.sheet_names else xls.sheet_names[0]
    raw_df = pd.read_excel(uploaded, sheet_name=sheet)
else:
    raw_df = pd.read_csv(uploaded)

dist_clean = clean_district_df(raw_df)
df_scored, models = train_and_score(dist_clean)

districts = sorted(df_scored['district'].unique())
sel_dist = st.sidebar.selectbox("Select District", districts, index=districts.index('Lahore') if 'Lahore' in districts else 0)

sub = df_scored[df_scored['district'] == sel_dist].sort_values('date').copy()
latest = sub.iloc[-1]

# Compute live forecasts for selected district
latest_X = pd.DataFrame([latest[ML_FEATS].fillna(0)])
fc = {}
for target, log_col in [('o2_occ', 'lo'), ('vent_occ', 'lv')]:
    base_val = latest[log_col]
    fc[target] = {}
    for h in [7, 14, 21]:
        p50 = max(0, float(np.expm1(base_val + models[(target, h, 0.5)].predict(latest_X)[0])))
        p90 = max(0, float(np.expm1(base_val + models[(target, h, 0.9)].predict(latest_X)[0])))
        if rising_buffer and (latest['lc_g7'] > 0.1):
            p90 *= 1.2
        fc[target][h] = (round(p50), round(p90))

# Header KPIs
st.title(f"{sel_dist} — Live Prediction & Capacity")
st.caption(f"Latest record: {latest['date'].strftime('%d %b %Y')} | Province: {latest['province']}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest Cases (7d avg)", f"{int(latest['cases7']) if pd.notna(latest['cases7']) else 0:,}")
c2.metric("Oxygen Beds Occupied", f"{int(latest['o2_occ']) if pd.notna(latest['o2_occ']) else 0:,}",
          f"Allocated: {int(latest['o2_alloc']) if pd.notna(latest['o2_alloc']) else 0:,}")
c3.metric("CUSUM Status", "ALARM" if latest['alert_cusum'] else "Normal", f"Stat: {latest['cusum_stat']:.2f} / 4.00")
c4.metric("Isolation Forest", "ALARM" if latest['alert_if'] else "Normal", f"Score: {latest['if_score']:.2f}")

# Forecast Table
st.subheader("Live Demand Forecast (P50 Likely vs. P90 Safe)")
rows = []
for h in [7, 14, 21]:
    o50, o90 = fc['o2_occ'][h]
    v50, v90 = fc['vent_occ'][h]
    hs = float(latest['high_share'])
    cyl_p50 = round(((o50 * (1 - hs) * 10) + (o50 * hs * 30)) * 1440 / 6800)
    cyl_p90 = round(((o90 * (1 - hs) * 10) + (o90 * hs * 30)) * 1440 / 6800)
    rows.append({
        'Horizon': f'{h} days ahead',
        'Oxygen Beds (P50)': o50,
        'Oxygen Beds (P90)': o90,
        'Est. Cylinders/day (P50)': cyl_p50,
        'Est. Cylinders/day (P90)': cyl_p90,
        'Ventilators (P50)': v50,
        'Ventilators (P90)': v90
    })
fc_df = pd.DataFrame(rows)
st.dataframe(fc_df, use_container_width=True, hide_index=True)

# Target stock recommendation
horizon_cover = delivery_delay + 7
st.info(
    f"**Recommended Order Target ({horizon_cover}-day cover = {delivery_delay}-day delivery + 7-day review):** "
    f"Base planning on the **P90 (safe)** forecast, not P50. "
    f"Estimated daily P90 oxygen demand at +{delivery_delay} days is "
    f"**{fc_df.loc[fc_df['Horizon']==f'{delivery_delay} days ahead', 'Est. Cylinders/day (P90)'].values[0]:,} J-type cylinders/day**."
)

# Trajectory chart with alarms
st.subheader(f"{sel_dist} — Historical Cases, Oxygen Beds & Alarms")
fig = go.Figure()
fig.add_trace(go.Scatter(x=sub['date'], y=sub['cases7'], name='Cases (7d avg)', line=dict(color='#5B6673', width=1.8)))
fig.add_trace(go.Scatter(x=sub['date'], y=sub['o2_occ'], name='Oxygen Beds Occupied', line=dict(color='#9B2C4A', width=2.2)))

cusum_pts = sub[sub['alert_cusum']]
if not cusum_pts.empty:
    fig.add_trace(go.Scatter(x=cusum_pts['date'], y=cusum_pts['o2_occ'], mode='markers',
                             name='CUSUM Alarm', marker=dict(color='#B7791F', size=7, symbol='diamond')))
if_pts = sub[sub['alert_if']]
if not if_pts.empty:
    fig.add_trace(go.Scatter(x=if_pts['date'], y=if_pts['o2_occ'], mode='markers',
                             name='Isolation Forest Alarm', marker=dict(color='#1A9180', size=7, symbol='circle')))

fig.update_layout(
    template='plotly_white', height=420, margin=dict(l=20, r=20, t=20, b=20),
    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
    hovermode='x unified'
)
st.plotly_chart(fig, use_container_width=True)
