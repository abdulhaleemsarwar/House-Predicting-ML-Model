"""
================================================================================
NYC HOME VALUE ESTIMATOR
--------------------------------------------------------------------------------
A production-quality Gradio (Blocks) application that predicts NYC residential
sale prices from property characteristics using a Random Forest Regressor
trained on NYC PLUTO / sales data.

Run:
    python app.py

On first run the script trains the model (~2-4 min) and caches it to
`model_cache.joblib` next to this file. Subsequent launches load instantly.

Author: Abdul Haleem
================================================================================
"""

import os
import time
import warnings
from datetime import datetime

import gradio as gr
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIG
# ==============================================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Look for the dataset next to this script first (deployment-friendly),
# fall back to the sandbox upload path used during development.
_CANDIDATE_DATA_PATHS = [
    os.path.join(APP_DIR, "nyc_housing_base.csv"),
    "/mnt/user-data/uploads/nyc_housing_base.csv",
    "nyc_housing_base.csv",
]
DATA_PATH = next((p for p in _CANDIDATE_DATA_PATHS if os.path.exists(p)), _CANDIDATE_DATA_PATHS[0])
MODEL_CACHE_PATH = os.path.join(APP_DIR, "model_cache.joblib")

TARGET = "sale_price"
NUM_COLS = [
    "borough_x", "block", "lot", "zip_code", "yearbuilt", "lotarea",
    "bldgarea", "resarea", "comarea", "unitsres", "unitstotal",
    "numfloors", "latitude", "longitude", "landuse", "building_age",
]
CAT_COLS = ["borough_y", "bldgclass"]
FEATURE_COLS = NUM_COLS + CAT_COLS

BOROUGH_LABELS = {
    "MN": "Manhattan", "BX": "The Bronx", "BK": "Brooklyn",
    "QN": "Queens", "SI": "Staten Island",
}
BOROUGH_CHOICES = [(f"{name} ({code})", code) for code, name in BOROUGH_LABELS.items()]

# NYC PLUTO standard land-use categories (1-11)
LANDUSE_LABELS = {
    1: "One & Two Family Buildings", 2: "Multi-Family Walk-Up Buildings",
    3: "Multi-Family Elevator Buildings", 4: "Mixed Residential & Commercial",
    5: "Commercial & Office Buildings", 6: "Industrial & Manufacturing",
    7: "Transportation & Utility", 8: "Public Facilities & Institutions",
    9: "Open Space & Outdoor Recreation", 10: "Parking Facilities",
    11: "Vacant Land",
}
LANDUSE_CHOICES = [(f"{v} — {k}", k) for k, v in LANDUSE_LABELS.items()]

BOROUGH_X_CHOICES = [(f"Borough Code {i}", i) for i in range(1, 6)]

PROJECT_NAME = "NYC Home Value Estimator"
AUTHOR_NAME = "Abdul Haleem"
ALGORITHM_NAME = "Random Forest Regressor (scikit-learn)"
DATASET_NAME = "nyc_housing_base.csv (NYC property sales & PLUTO features)"


# ==============================================================================
# 2. DATA LOADING
# ==============================================================================

def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df[FEATURE_COLS + [TARGET]].copy()


# ==============================================================================
# 3. MODEL TRAINING / CACHING
# ==============================================================================

def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUM_COLS),
        ("cat", categorical_pipe, CAT_COLS),
    ])


def train_and_cache_model(df: pd.DataFrame) -> dict:
    """Train several candidate regressors, keep the best one, cache to disk."""
    X, y = df[FEATURE_COLS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": Lasso(alpha=0.1, max_iter=5000),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        ),
    }

    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = Pipeline([("processor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        results[name] = {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": float(r2_score(y_test, y_pred)),
        }
        fitted[name] = pipe

    best_name = max(results, key=lambda n: results[n]["R2"])
    best_pipe = fitted[best_name]

    feature_importance = None
    if best_name == "Random Forest Regressor":
        ohe = best_pipe.named_steps["processor"].named_transformers_["cat"].named_steps["encoder"]
        cat_names = list(ohe.get_feature_names_out(CAT_COLS))
        names = NUM_COLS + cat_names
        importances = best_pipe.named_steps["model"].feature_importances_
        top = sorted(zip(names, importances), key=lambda t: -t[1])[:12]
        feature_importance = top

    artifact = {
        "pipeline": best_pipe,
        "best_model_name": best_name,
        "results": results,
        "feature_importance": feature_importance,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "test_size": len(X_test),
        "train_size": len(X_train),
    }
    joblib.dump(artifact, MODEL_CACHE_PATH)
    return artifact


def get_model_artifact(df: pd.DataFrame) -> dict:
    if os.path.exists(MODEL_CACHE_PATH):
        try:
            return joblib.load(MODEL_CACHE_PATH)
        except Exception:
            pass
    return train_and_cache_model(df)


print("Loading dataset...")
DF = load_dataset()
print("Loading / training model (first run may take a few minutes)...")
ARTIFACT = get_model_artifact(DF)
PIPELINE = ARTIFACT["pipeline"]
BEST_MODEL_NAME = ARTIFACT["best_model_name"]
RESULTS = ARTIFACT["results"]
FEATURE_IMPORTANCE = ARTIFACT["feature_importance"]
print(f"Ready. Best model: {BEST_MODEL_NAME} (R2={RESULTS[BEST_MODEL_NAME]['R2']:.3f})")

# Field ranges derived straight from the data (drives defaults + validation)
RANGES = {c: {"min": float(DF[c].min()), "max": float(DF[c].max()), "median": float(DF[c].median())}
          for c in NUM_COLS}

# In-memory prediction history: list[dict]
HISTORY_COLUMNS = ["Time", "Borough", "Building Class", "Year Built", "Total Units", "Predicted Price"]


# ==============================================================================
# 4. CHART BUILDERS (matplotlib -> gr.Plot)
# ==============================================================================

PALETTE = {
    "ink": "#132436", "brass": "#C9A24B", "teal": "#2A9D8F",
    "clay": "#B4694A", "mist": "#E7E2D6", "grid": "#324a5f",
}


def _style_axes(ax, fig):
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["grid"])
    ax.spines["bottom"].set_color(PALETTE["grid"])
    ax.tick_params(colors="#5b6b7a", labelsize=9)
    ax.title.set_color(PALETTE["ink"])
    ax.xaxis.label.set_color("#5b6b7a")
    ax.yaxis.label.set_color("#5b6b7a")


def chart_price_distribution():
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.hist(DF[TARGET].clip(upper=DF[TARGET].quantile(0.99)), bins=40,
            color=PALETTE["brass"], edgecolor="white", linewidth=0.4)
    ax.set_title("Sale Price Distribution (99th pct clipped)", fontsize=11, weight="bold")
    ax.set_xlabel("Sale Price (USD)")
    ax.set_ylabel("Number of Sales")
    _style_axes(ax, fig)
    fig.tight_layout()
    return fig


def chart_borough_counts():
    counts = DF["borough_y"].map(BOROUGH_LABELS).value_counts()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.barh(counts.index[::-1], counts.values[::-1], color=PALETTE["teal"])
    ax.set_title("Transactions by Borough", fontsize=11, weight="bold")
    ax.set_xlabel("Number of Sales")
    _style_axes(ax, fig)
    fig.tight_layout()
    return fig


def chart_price_vs_age():
    sample = DF.sample(n=min(3000, len(DF)), random_state=1)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.scatter(sample["building_age"], sample[TARGET].clip(upper=DF[TARGET].quantile(0.99)),
               s=8, alpha=0.35, color=PALETTE["clay"], linewidths=0)
    ax.set_title("Sale Price vs. Building Age", fontsize=11, weight="bold")
    ax.set_xlabel("Building Age (years)")
    ax.set_ylabel("Sale Price (USD)")
    _style_axes(ax, fig)
    fig.tight_layout()
    return fig


def chart_feature_importance():
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    if FEATURE_IMPORTANCE:
        names, vals = zip(*FEATURE_IMPORTANCE)
        ax.barh(list(names)[::-1], list(vals)[::-1], color=PALETTE["brass"])
        ax.set_title(f"Top Feature Importances — {BEST_MODEL_NAME}", fontsize=11, weight="bold")
        ax.set_xlabel("Relative Importance")
    else:
        ax.text(0.5, 0.5, "Feature importance not available\nfor this model type.",
                ha="center", va="center", fontsize=10, color="#5b6b7a")
        ax.set_xticks([]); ax.set_yticks([])
    _style_axes(ax, fig)
    fig.tight_layout()
    return fig


def chart_model_comparison():
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    names = list(RESULTS.keys())
    r2s = [RESULTS[n]["R2"] for n in names]
    colors = [PALETTE["brass"] if n == BEST_MODEL_NAME else PALETTE["mist"] for n in names]
    bars = ax.bar(names, r2s, color=colors, edgecolor=PALETTE["ink"], linewidth=0.6)
    ax.set_title("Model Comparison — R² on Held-Out Test Set", fontsize=11, weight="bold")
    ax.set_ylabel("R² Score")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    for b, v in zip(bars, r2s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontsize=8, color=PALETTE["ink"])
    _style_axes(ax, fig)
    fig.tight_layout()
    return fig


# ==============================================================================
# 5. PREDICTION LOGIC
# ==============================================================================

NON_NEGATIVE_COLS = [c for c in NUM_COLS if c not in ("latitude", "longitude")]


def _validate(values: dict) -> list:
    """Return a list of human-readable validation errors, empty if all good."""
    errors = []
    for c in NUM_COLS:
        v = values.get(c)
        if v is None:
            errors.append(f"**{c}** is required.")
            continue
        if c in NON_NEGATIVE_COLS and v < 0:
            errors.append(f"**{c}** cannot be negative.")
    if values.get("latitude") is not None and not (40.4 <= values["latitude"] <= 41.0):
        errors.append("**Latitude** should fall within the NYC area (≈40.4–41.0).")
    if values.get("longitude") is not None and not (-74.3 <= values["longitude"] <= -73.6):
        errors.append("**Longitude** should fall within the NYC area (≈-74.3 to -73.6).")
    if values.get("yearbuilt") and values["yearbuilt"] > datetime.now().year:
        errors.append("**Year Built** cannot be in the future.")
    if values.get("unitsres") is not None and values.get("unitstotal") is not None:
        if values["unitsres"] > values["unitstotal"]:
            errors.append("**Residential Units** cannot exceed **Total Units**.")
    if not values.get("borough_y"):
        errors.append("**Borough** is required.")
    if not values.get("bldgclass"):
        errors.append("**Building Class** is required.")
    return errors


def predict_price(borough_x, block, lot, zip_code, yearbuilt, lotarea, bldgarea,
                   resarea, comarea, unitsres, unitstotal, numfloors, latitude,
                   longitude, landuse, building_age, borough_y, bldgclass, history):
    values = dict(
        borough_x=borough_x, block=block, lot=lot, zip_code=zip_code, yearbuilt=yearbuilt,
        lotarea=lotarea, bldgarea=bldgarea, resarea=resarea, comarea=comarea,
        unitsres=unitsres, unitstotal=unitstotal, numfloors=numfloors, latitude=latitude,
        longitude=longitude, landuse=landuse, building_age=building_age,
        borough_y=borough_y, bldgclass=bldgclass,
    )

    errors = _validate(values)
    if errors:
        msg = "### ⚠️ Please fix the following before predicting:\n" + "\n".join(f"- {e}" for e in errors)
        return gr.update(), gr.update(value=msg, visible=True), history, gr.update()

    row = pd.DataFrame([values])[FEATURE_COLS]

    try:
        pred = float(PIPELINE.predict(row)[0])
    except Exception as e:
        msg = f"### ❌ Prediction failed\nSomething went wrong while scoring this input: `{e}`"
        return gr.update(), gr.update(value=msg, visible=True), history, gr.update()

    r2 = RESULTS[BEST_MODEL_NAME]["R2"]
    mae = RESULTS[BEST_MODEL_NAME]["MAE"]
    low, high = max(0, pred - mae), pred + mae

    result_md = f"""
<div class="result-card">
  <div class="result-label">Estimated Sale Price</div>
  <div class="result-value">${pred:,.0f}</div>
  <div class="result-range">Likely range: ${low:,.0f} – ${high:,.0f} (±1 MAE)</div>
  <div class="result-confidence">Model confidence (R²): {r2:.1%}</div>
</div>
"""
    success_note = gr.update(value="✅ Prediction complete — see the result card above the history table.", visible=True)

    new_row = {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Borough": BOROUGH_LABELS.get(borough_y, borough_y),
        "Building Class": bldgclass,
        "Year Built": int(yearbuilt) if yearbuilt else "",
        "Total Units": int(unitstotal) if unitstotal is not None else "",
        "Predicted Price": f"${pred:,.0f}",
    }
    history = history if isinstance(history, list) else []
    history = [new_row] + history
    history = history[:10]
    history_df = pd.DataFrame(history, columns=HISTORY_COLUMNS)

    return gr.update(value=result_md, visible=True), success_note, history, gr.update(value=history_df, visible=True)


def load_sample():
    """Pull one real (random) row from the dataset to autofill the form."""
    row = DF.sample(1).iloc[0]
    return (
        int(row["borough_x"]), int(row["block"]), int(row["lot"]), float(row["zip_code"]),
        int(row["yearbuilt"]), float(row["lotarea"]), float(row["bldgarea"]),
        float(row["resarea"]), float(row["comarea"]), float(row["unitsres"]),
        float(row["unitstotal"]), float(row["numfloors"]), float(row["latitude"]),
        float(row["longitude"]), int(row["landuse"]), float(row["building_age"]),
        row["borough_y"], row["bldgclass"],
        gr.update(value="🎲 Sample property loaded — click **Predict Sale Price** to estimate it.", visible=True),
    )


def clear_form():
    m = RANGES
    return (
        1, int(m["block"]["median"]), int(m["lot"]["median"]), m["zip_code"]["median"],
        int(m["yearbuilt"]["median"]), m["lotarea"]["median"], m["bldgarea"]["median"],
        m["resarea"]["median"], m["comarea"]["median"], m["unitsres"]["median"],
        m["unitstotal"]["median"], m["numfloors"]["median"], m["latitude"]["median"],
        m["longitude"]["median"], 1, m["building_age"]["median"],
        "MN", "A1",
        gr.update(value="", visible=False),
        gr.update(
            value='<div class="result-card"><div class="result-label">Estimated Sale Price</div>'
                  '<div class="result-value">—</div>'
                  '<div class="result-range">Fill in the form and click Predict</div></div>'
        ),
    )


# ==============================================================================
# 6. THEME + CSS  (Brownstone & Brass — a warm-ink NYC real-estate palette)
# ==============================================================================

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.amber,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#0F1B2B",
    body_background_fill_dark="#0F1B2B",
    block_background_fill="#16283B",
    block_background_fill_dark="#16283B",
    block_border_color="#243B52",
    block_border_color_dark="#243B52",
    block_label_text_color="#B8C4D1",
    block_label_text_color_dark="#B8C4D1",
    block_title_text_color="#E9E4D8",
    block_title_text_color_dark="#E9E4D8",
    body_text_color="#DCE3EA",
    body_text_color_dark="#DCE3EA",
    body_text_color_subdued="#8FA0B3",
    input_background_fill="#0F1E2E",
    input_background_fill_dark="#0F1E2E",
    input_border_color="#2C4560",
    input_border_color_dark="#2C4560",
    button_primary_background_fill="#C9A24B",
    button_primary_background_fill_hover="#DDB868",
    button_primary_text_color="#16283B",
    button_secondary_background_fill="#22384F",
    button_secondary_background_fill_hover="#2C4560",
    button_secondary_text_color="#E9E4D8",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500..700&family=Inter:wght@400;500;600;700&display=swap');

.gradio-container { max-width: 1280px !important; margin: auto; }

#hero {
    background: linear-gradient(135deg, #16283B 0%, #1B3049 55%, #23405C 100%);
    border: 1px solid #2C4560;
    border-radius: 18px;
    padding: 34px 36px 28px 36px;
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
}
#hero::after {
    content: "";
    position: absolute; right: -40px; bottom: -60px; width: 320px; height: 180px;
    background: linear-gradient(180deg, transparent, rgba(201,162,75,0.10));
    clip-path: polygon(0% 100%, 4% 60%, 10% 60%, 12% 40%, 18% 40%, 20% 70%, 28% 70%,
        30% 30%, 36% 30%, 38% 55%, 46% 55%, 48% 20%, 54% 20%, 56% 65%, 64% 65%,
        66% 45%, 72% 45%, 74% 75%, 82% 75%, 84% 50%, 90% 50%, 92% 80%, 100% 80%, 100% 100%);
    opacity: 0.6;
}
#hero h1 {
    font-family: 'Fraunces', serif !important;
    font-weight: 600 !important;
    font-size: 2.35rem !important;
    color: #F3EEE1 !important;
    margin: 0 0 6px 0 !important;
    letter-spacing: -0.01em;
}
#hero .subtitle {
    color: #C9A24B; font-size: 1.05rem; font-weight: 600; margin-bottom: 10px;
}
#hero .desc { color: #AEBBC8; font-size: 0.95rem; line-height: 1.55; max-width: 780px; }
#hero .badges { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
    display: inline-block; background: #22384F; border: 1px solid #2C4560;
    color: #DCE3EA; padding: 4px 12px; border-radius: 999px; font-size: 0.78rem;
}

.section-card {
    background: #16283B; border: 1px solid #243B52; border-radius: 14px;
    padding: 18px 18px 6px 18px; margin-bottom: 14px;
}
.section-heading {
    font-weight: 700; color: #E9E4D8; font-size: 0.95rem;
    margin-bottom: 2px; display: flex; align-items: center; gap: 8px;
}

.result-card {
    background: linear-gradient(160deg, #1B3049, #22384F);
    border: 1px solid #C9A24B55; border-radius: 16px;
    padding: 26px; text-align: center; margin-top: 6px;
}
.result-label { color: #AEBBC8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em; }
.result-value {
    font-family: 'Fraunces', serif; font-weight: 600; font-size: 2.6rem;
    color: #E9C97A; margin: 6px 0;
}
.result-range { color: #DCE3EA; font-size: 0.9rem; }
.result-confidence { color: #7FC9BC; font-size: 0.85rem; margin-top: 6px; }

#predict-btn { font-size: 1.05rem !important; font-weight: 700 !important; height: 52px !important; }

footer.footer-block {
    margin-top: 24px; padding: 18px 8px; border-top: 1px solid #243B52;
    color: #7E8FA1; font-size: 0.82rem; text-align: center; line-height: 1.7;
}
footer.footer-block b { color: #C9A24B; }

.gr-tab-item, button[role="tab"] { font-weight: 600 !important; }
"""


# ==============================================================================
# 7. UI LAYOUT
# ==============================================================================

with gr.Blocks(theme=THEME, css=CUSTOM_CSS, title=PROJECT_NAME, fill_width=False) as demo:

    history_state = gr.State([])

    # ---------------------------------------------------------------- Hero
    gr.HTML(f"""
    <div id="hero">
      <h1>🏙️ {PROJECT_NAME}</h1>
      <div class="subtitle">Predicting NYC residential sale prices from property characteristics</div>
      <div class="desc">
        This tool estimates a property's likely sale price using a
        <b>{BEST_MODEL_NAME}</b> trained on {len(DF):,} real NYC property
        sales, combining location (borough, coordinates, zip code), physical
        characteristics (lot & building area, floors, units), and building
        classification. Fill in the details on the left, or load a random
        sample property, and get an instant estimate with a confidence range.
      </div>
      <div class="badges">
        <span class="badge">📊 {len(DF):,} properties</span>
        <span class="badge">🧠 {BEST_MODEL_NAME}</span>
        <span class="badge">🎯 R² {RESULTS[BEST_MODEL_NAME]['R2']:.1%}</span>
        <span class="badge">🗽 All 5 boroughs</span>
      </div>
    </div>
    """)

    with gr.Tabs():

        # ============================================================ TAB 1: PREDICTION
        with gr.Tab("🔮 Prediction"):
            with gr.Row():
                # -------- Inputs (left column)
                with gr.Column(scale=6):

                    with gr.Group(elem_classes=["section-card"]):
                        gr.Markdown('<div class="section-heading">📍 Location</div>')
                        with gr.Row():
                            borough_y = gr.Dropdown(BOROUGH_CHOICES, value="MN", label="Borough",
                                                     info="Which NYC borough is the property in?")
                            borough_x = gr.Dropdown(BOROUGH_X_CHOICES, value=1, label="Borough Code",
                                                     info="Numeric borough reference code used by the model")
                        with gr.Row():
                            zip_code = gr.Number(value=RANGES["zip_code"]["median"], label="ZIP Code",
                                                  minimum=10000, maximum=11700, precision=0)
                            landuse = gr.Dropdown(LANDUSE_CHOICES, value=1, label="Land Use Category")
                        with gr.Row():
                            latitude = gr.Number(value=round(RANGES["latitude"]["median"], 5), label="Latitude",
                                                  minimum=40.4, maximum=41.0)
                            longitude = gr.Number(value=round(RANGES["longitude"]["median"], 5), label="Longitude",
                                                   minimum=-74.3, maximum=-73.6)
                        with gr.Row():
                            block = gr.Number(value=int(RANGES["block"]["median"]), label="Tax Block",
                                               minimum=1, maximum=17000, precision=0)
                            lot = gr.Number(value=int(RANGES["lot"]["median"]), label="Tax Lot",
                                            minimum=1, maximum=4000, precision=0)

                    with gr.Group(elem_classes=["section-card"]):
                        gr.Markdown('<div class="section-heading">🏗️ Building Characteristics</div>')
                        with gr.Row():
                            yearbuilt = gr.Slider(1800, 2025, value=int(RANGES["yearbuilt"]["median"]),
                                                   step=1, label="Year Built")
                            building_age = gr.Slider(0, 225, value=int(RANGES["building_age"]["median"]),
                                                      step=1, label="Building Age (years)")
                        with gr.Row():
                            numfloors = gr.Slider(1, 55, value=RANGES["numfloors"]["median"],
                                                   step=1, label="Number of Floors")
                            bldgclass = gr.Dropdown(sorted(DF["bldgclass"].unique().tolist()), value="A1",
                                                     label="Building Class Code",
                                                     info="NYC DOF building classification", filterable=True)
                        with gr.Row():
                            unitsres = gr.Number(value=RANGES["unitsres"]["median"], label="Residential Units",
                                                  minimum=0, maximum=2000)
                            unitstotal = gr.Number(value=RANGES["unitstotal"]["median"], label="Total Units",
                                                    minimum=0, maximum=2000)

                    with gr.Group(elem_classes=["section-card"]):
                        gr.Markdown('<div class="section-heading">📐 Area (sq ft)</div>')
                        with gr.Row():
                            lotarea = gr.Number(value=RANGES["lotarea"]["median"], label="Lot Area", minimum=0)
                            bldgarea = gr.Number(value=RANGES["bldgarea"]["median"], label="Building Area", minimum=0)
                        with gr.Row():
                            resarea = gr.Number(value=RANGES["resarea"]["median"], label="Residential Area", minimum=0)
                            comarea = gr.Number(value=RANGES["comarea"]["median"], label="Commercial Area", minimum=0)

                    with gr.Row():
                        clear_btn = gr.Button("🔄 Clear / Reset", variant="secondary", scale=1)
                        sample_btn = gr.Button("🎲 Load Sample Property", variant="secondary", scale=1)
                        predict_btn = gr.Button("🏷️ Predict Sale Price", variant="primary", scale=2,
                                                 elem_id="predict-btn")

                # -------- Output (right column)
                with gr.Column(scale=4):
                    notification = gr.Markdown(visible=False)
                    result_display = gr.HTML(
                        value='<div class="result-card"><div class="result-label">Estimated Sale Price</div>'
                              '<div class="result-value">—</div>'
                              '<div class="result-range">Fill in the form and click Predict</div></div>',
                        visible=True,
                    )
                    with gr.Group(elem_classes=["section-card"]):
                        gr.Markdown("**🕘 Prediction History** _(this session, most recent first)_")
                        history_table = gr.Dataframe(
                            headers=HISTORY_COLUMNS, value=pd.DataFrame(columns=HISTORY_COLUMNS),
                            interactive=False, wrap=True, visible=True,
                        )

        # ============================================================ TAB 2: DATASET OVERVIEW
        with gr.Tab("📊 Dataset Overview"):
            gr.Markdown(f"""
### Dataset Snapshot
**{DATASET_NAME}** — {len(DF):,} property sales across {DF['borough_y'].nunique()} boroughs,
{len(FEATURE_COLS)} input features, target column **`{TARGET}`**.

| Statistic | Value |
|---|---|
| Rows | {len(DF):,} |
| Min sale price | ${DF[TARGET].min():,.0f} |
| Median sale price | ${DF[TARGET].median():,.0f} |
| Mean sale price | ${DF[TARGET].mean():,.0f} |
| Max sale price | ${DF[TARGET].max():,.0f} |
| Distinct building classes | {DF['bldgclass'].nunique()} |
""")
            with gr.Row():
                gr.Plot(chart_price_distribution())
                gr.Plot(chart_borough_counts())
            with gr.Row():
                gr.Plot(chart_price_vs_age())

        # ============================================================ TAB 3: MODEL INFO
        with gr.Tab("🧠 Model Information"):
            metrics_rows = "\n".join(
                f"| {name} | {'⭐ ' if name == BEST_MODEL_NAME else ''}{ 'Yes' if name==BEST_MODEL_NAME else 'No'} "
                f"| ${res['MAE']:,.0f} | ${res['RMSE']:,.0f} | {res['R2']:.3f} |"
                for name, res in RESULTS.items()
            )
            gr.Markdown(f"""
### Model Comparison
Four regression models were trained on a 75/25 train-test split and evaluated
on the held-out test set. **{BEST_MODEL_NAME}** was selected as the production
model based on the highest R².

| Model | Selected | MAE | RMSE | R² |
|---|---|---|---|---|
{metrics_rows}

**Algorithm:** {ALGORITHM_NAME}
**Preprocessing:** median imputation + standard scaling for numeric features,
most-frequent imputation + one-hot encoding for categorical features
(`borough_y`, `bldgclass`), assembled with `ColumnTransformer` inside an
sklearn `Pipeline`.
""")
            with gr.Row():
                gr.Plot(chart_model_comparison())
                gr.Plot(chart_feature_importance())

        # ============================================================ TAB 4: ABOUT
        with gr.Tab("ℹ️ About"):
            gr.Markdown(f"""
### About This Project

**{PROJECT_NAME}** is an end-to-end machine learning application that predicts
residential property sale prices in New York City. It was built as part of an
AI/ML portfolio to demonstrate a complete workflow: data cleaning, feature
preprocessing, model comparison, hyperparameter awareness, and deployment
through an interactive Gradio interface.

**How it works**
1. Property details are collected through the form on the **Prediction** tab.
2. Inputs are validated (e.g. residential units can't exceed total units).
3. The trained **{BEST_MODEL_NAME}** pipeline transforms and scores the input.
4. The app returns an estimated price, an uncertainty range based on the
   model's mean absolute error, and logs the result to the session history.

**Tech stack:** Python, pandas, scikit-learn, Gradio, Matplotlib.

**Limitations:** predictions are estimates based on historical sales patterns
and should not be used as a substitute for a professional appraisal.
""")

    # ---------------------------------------------------------------- Footer
    gr.HTML(f"""
    <footer class="footer-block">
      <b>{PROJECT_NAME}</b> &nbsp;·&nbsp; Algorithm: <b>{ALGORITHM_NAME}</b>
      &nbsp;·&nbsp; Dataset: <b>{DATASET_NAME}</b> &nbsp;·&nbsp; Author: <b>{AUTHOR_NAME}</b><br>
      Built with Python, scikit-learn &amp; Gradio — for portfolio / demonstration purposes only.
    </footer>
    """)

    # ---------------------------------------------------------------- Events
    input_components = [
        borough_x, block, lot, zip_code, yearbuilt, lotarea, bldgarea, resarea,
        comarea, unitsres, unitstotal, numfloors, latitude, longitude, landuse,
        building_age, borough_y, bldgclass,
    ]

    predict_btn.click(
        fn=predict_price,
        inputs=input_components + [history_state],
        outputs=[result_display, notification, history_state, history_table],
        show_progress="full",
    )

    sample_btn.click(
        fn=load_sample,
        inputs=None,
        outputs=input_components + [notification],
    )

    clear_btn.click(
        fn=clear_form,
        inputs=None,
        outputs=input_components + [notification, result_display],
    )


if __name__ == "__main__":
    demo.launch()
