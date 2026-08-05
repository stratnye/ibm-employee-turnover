"""
IBM Employee Segmentation
--------------------------
A Dash application for the IBM HR analytics team that uses K-Means
clustering to uncover distinct employee segments, evaluates clustering
quality (Elbow Method + Silhouette Score), visualizes the resulting
personas, and lets HR leadership simulate which segment a hypothetical
employee would belong to.

Deployment note: exposes a single Dash app instance named `app`
(with `server = app.server` for WSGI hosts) so Plotly Cloud can
auto-detect this file as the main entry point.
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import dash
from dash import Dash, dcc, html, Input, Output, State, ALL, ctx, no_update
import dash_bootstrap_components as dbc
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------

APP_TITLE = "IBM Employee Segmentation"
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IBM_Dataset.csv")

# Valid ranges per the data dictionary — used to defend against bad/real-world
# data (out-of-range values, corrupted rows, etc.)
NUMERIC_RANGES = {
    "Age": (18, 60),
    "Education": (1, 5),
    "JobLevel": (1, 5),
    "JobSatisfaction": (1, 4),
    "MonthlyIncome": (1009, 19999),
    "TotalWorkingYears": (0, 40),
    "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, 40),
    "YearsInCurrentRole": (0, 18),
    "YearsWithCurrManager": (0, 17),
}
NUMERIC_FEATURES = list(NUMERIC_RANGES.keys())

# Categorical variables per the data dictionary. Per the brief, these are
# encoded and included as clustering inputs (not just used for descriptive
# profiling afterward).
DEPARTMENT_CATEGORIES = ["Human Resources", "Research & Development", "Sales"]
GENDER_CATEGORIES = ["Female", "Male"]
CATEGORICAL_FEATURES = ["Department", "Gender"]

FEATURE_LABELS = {
    "Age": "Age",
    "Education": "Education Level",
    "JobLevel": "Job Level",
    "JobSatisfaction": "Job Satisfaction",
    "MonthlyIncome": "Monthly Income ($)",
    "TotalWorkingYears": "Total Working Years",
    "WorkLifeBalance": "Work-Life Balance",
    "YearsAtCompany": "Years at Company",
    "YearsInCurrentRole": "Years in Current Role",
    "YearsWithCurrManager": "Years with Current Manager",
}

EDU_LABELS = {1: "Below College", 2: "College", 3: "Bachelor's", 4: "Master's", 5: "Doctorate"}
JOBLEVEL_LABELS = {1: "Entry", 2: "Junior", 3: "Mid", 4: "Senior", 5: "Executive"}
SAT_LABELS = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
WLB_LABELS = {1: "Bad", 2: "Good", 3: "Better", 4: "Best"}

# Traits used to build a descriptive persona name from a cluster's z-scores
# on the numeric features. (negative_label, positive_label)
TRAITS = {
    "Age": ("Younger", "More Tenured in Career"),
    "MonthlyIncome": ("Lower-Earning", "High-Earning"),
    "JobLevel": ("Junior-Level", "Senior-Level"),
    "TotalWorkingYears": ("Early-Career", "Veteran"),
    "YearsAtCompany": ("Recently Hired", "Long-Tenured"),
    "JobSatisfaction": ("Less-Satisfied", "Highly Satisfied"),
    "WorkLifeBalance": ("Work-Life Strained", "Work-Life Balanced"),
    "Education": ("Less Formally Educated", "Highly Educated"),
    "YearsInCurrentRole": ("Role Newcomers", "Role-Stable"),
    "YearsWithCurrManager": ("New-to-Manager", "Manager-Stable"),
}

RANDOM_STATE = 42
K_RANGE = list(range(2, 11))  # k = 2 .. 10
# The brief asks the app to "determine and justify" k but does not specify
# a selection rule. We select the k (>= 3) with the highest silhouette
# score, deliberately excluding the trivial k=2 split, which would just
# reproduce the binary Attrition label and offer little segmentation value.
MIN_BUSINESS_K = 3

# Features with meaningfully skewed distributions (skewness > 1: a long
# right-hand tail of high earners / veterans / senior staff pulling the
# average up). We log1p-transform these before scaling so a small number
# of extreme values don't disproportionately pull K-Means cluster centers
# toward them. log1p (rather than plain log) safely handles the zeros
# present in YearsAtCompany/TotalWorkingYears. Persona names, bullet
# points, and KPI values still use the original, untransformed numbers so
# descriptions stay human-readable — only the clustering math sees the
# log scale.
LOG_TRANSFORM_FEATURES = ["MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "JobLevel"]

PALETTE = [
    "#0f62fe", "#8a3ffc", "#24a148", "#ff832b", "#da1e28",
    "#08bdba", "#d02670", "#4589ff", "#a56eff", "#009d9a",
]

# A pool of candidate emojis, each tagged with the trait direction(s) it
# represents (in z-score space, plus a synthetic "attr" key for attrition
# deviation from the company average). Used to assign every persona a
# unique, thematically-fitting emoji — see assign_unique_emojis().
EMOJI_LIBRARY = [
    ("🚨", {"attr": 1.0}),
    ("👔", {"JobLevel": 1.0, "YearsAtCompany": 0.6}),
    ("🌱", {"Age": -1.0, "JobLevel": -0.6, "TotalWorkingYears": -0.6}),
    ("🌟", {"JobSatisfaction": 1.0, "WorkLifeBalance": 0.8}),
    ("💼", {"MonthlyIncome": 1.0, "JobLevel": 0.5}),
    ("🎖️", {"TotalWorkingYears": 1.0, "YearsWithCurrManager": 0.4}),
    ("🆕", {"YearsAtCompany": -1.0, "YearsInCurrentRole": -0.6, "YearsWithCurrManager": -0.6}),
    ("🎓", {"Education": 1.0}),
    ("🤝", {"YearsWithCurrManager": 1.0, "YearsInCurrentRole": 0.6}),
    ("🏆", {"JobLevel": 1.0, "JobSatisfaction": 0.5}),
    ("🛡️", {"WorkLifeBalance": 1.0}),
    ("⏳", {"TotalWorkingYears": -0.6, "YearsAtCompany": 0.5}),
    ("🔧", {"JobLevel": -0.5, "YearsInCurrentRole": 0.5}),
    ("📈", {"MonthlyIncome": 0.6, "TotalWorkingYears": 0.6}),
    ("🧭", {"YearsInCurrentRole": -0.5, "JobLevel": 0.3}),
    ("🌤️", {"WorkLifeBalance": 0.6, "Age": -0.3}),
    ("🕰️", {"Age": 1.0}),
    ("🧑‍🎓", {"Education": 1.0, "Age": -0.4}),
    ("⚖️", {}),
    ("🧩", {}),
    ("📊", {}),
    ("🛠️", {}),
]


# ---------------------------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------------------------

def load_and_clean_data(path=DATA_PATH):
    """Load the raw CSV and defensively clean it for downstream modeling.

    - Strips BOM / whitespace from column names and text values
    - Coerces numeric columns, drops rows that fail to parse
    - Normalizes categorical text (e.g. Attrition casing) and restricts
      Department/Gender to their known valid categories
    - Clips out-of-range rows per the published data dictionary
    - Drops exact duplicate rows
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]

    required_cols = NUMERIC_FEATURES + ["Attrition"] + CATEGORICAL_FEATURES
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"IBM_Dataset.csv is missing required column(s): {missing}")

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["Attrition"] + CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()

    df["Attrition"] = df["Attrition"].str.title()
    df = df[df["Attrition"].isin(["Yes", "No"])]
    df = df[df["Department"].isin(DEPARTMENT_CATEGORIES)]
    df = df[df["Gender"].isin(GENDER_CATEGORIES)]

    df = df.dropna(subset=required_cols).copy()

    for col, (lo, hi) in NUMERIC_RANGES.items():
        df = df[(df[col] >= lo) & (df[col] <= hi)]

    df = df.drop_duplicates().reset_index(drop=True)

    if len(df) < 20:
        raise ValueError(
            "Fewer than 20 valid employee records remain after data cleaning; "
            "cannot reliably fit a clustering model."
        )

    return df


# ---------------------------------------------------------------------------
# 3. FEATURE ENCODING FOR CLUSTERING
# ---------------------------------------------------------------------------

def encode_categoricals(df):
    """One-hot encode Department and binary-encode Gender.

    Returns a DataFrame of 0/1 columns, always including every known
    category (even if absent from `df`) so a single simulated row can be
    encoded the same way as the full training set.
    """
    dept_dummies = pd.DataFrame(0, index=df.index, columns=[f"Dept_{d}" for d in DEPARTMENT_CATEGORIES])
    for d in DEPARTMENT_CATEGORIES:
        dept_dummies[f"Dept_{d}"] = (df["Department"] == d).astype(int)

    gender_col = pd.DataFrame({"Gender_Male": (df["Gender"] == "Male").astype(int)}, index=df.index)

    return pd.concat([dept_dummies, gender_col], axis=1)


ENCODED_CATEGORICAL_COLUMNS = [f"Dept_{d}" for d in DEPARTMENT_CATEGORIES] + ["Gender_Male"]
CLUSTER_MATRIX_COLUMNS = NUMERIC_FEATURES + ENCODED_CATEGORICAL_COLUMNS


def build_cluster_matrix(df, fit_scaler=None):
    """Build the full clustering feature matrix: log-transformed + scaled
    numeric features, concatenated with one-hot/binary encoded categorical
    features (left as 0/1, since they are already on a common scale).

    If `fit_scaler` is None, fits and returns a new StandardScaler (used
    at startup on the training data). Otherwise uses the provided,
    already-fit scaler (used by the simulator on a single new row).
    """
    numeric = df[NUMERIC_FEATURES].copy()
    for feat in LOG_TRANSFORM_FEATURES:
        numeric[feat] = np.log1p(numeric[feat])

    if fit_scaler is None:
        scaler = StandardScaler()
        numeric_scaled = scaler.fit_transform(numeric.values)
    else:
        scaler = fit_scaler
        numeric_scaled = scaler.transform(numeric.values)

    categorical = encode_categoricals(df).values

    matrix = np.hstack([numeric_scaled, categorical])
    return matrix, scaler


# ---------------------------------------------------------------------------
# 4. CLUSTERING PIPELINE
# ---------------------------------------------------------------------------

def compute_diagnostics(X_scaled, k_range=K_RANGE, random_state=RANDOM_STATE):
    """Fit K-Means for each k and return WCSS (inertia) + silhouette score."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        rows.append({"k": k, "wcss": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def choose_optimal_k(diagnostics_df, min_k=MIN_BUSINESS_K):
    """Pick the k (>= min_k) with the highest silhouette score."""
    candidates = diagnostics_df[diagnostics_df["k"] >= min_k]
    if candidates.empty:
        candidates = diagnostics_df
    best_row = candidates.loc[candidates["silhouette"].idxmax()]
    return int(best_row["k"])


def fit_final_model(df, X_scaled, k, random_state=RANDOM_STATE):
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(X_scaled)
    df = df.copy()
    df["Cluster"] = labels
    return df, km


def compute_pca_3d(X_scaled, random_state=RANDOM_STATE):
    pca = PCA(n_components=3, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    return coords, pca


# ---------------------------------------------------------------------------
# 5. PERSONA GENERATION
# ---------------------------------------------------------------------------

def assign_unique_emojis(cluster_traits):
    """Greedily assign each cluster the best-matching, still-unused emoji.

    cluster_traits: dict of cluster_id -> combined z-score dict (numeric
    features + a synthetic 'attr' key for attrition deviation). Clusters
    with the most distinctive profile (largest |z|) get first pick, so the
    most "extreme" personas claim their best thematic match while every
    cluster still ends up with a unique emoji.
    """
    def distinctiveness(traits):
        return max((abs(v) for v in traits.values()), default=0.0)

    order = sorted(cluster_traits.keys(), key=lambda cid: distinctiveness(cluster_traits[cid]), reverse=True)

    used = set()
    assignment = {}
    for cid in order:
        traits = cluster_traits[cid]
        best_emoji, best_score = None, None
        for emoji, vec in EMOJI_LIBRARY:
            if emoji in used:
                continue
            score = sum(weight * traits.get(feat, 0.0) for feat, weight in vec.items()) if vec else -999.0
            if best_score is None or score > best_score:
                best_emoji, best_score = emoji, score
        if best_emoji is None:
            best_emoji = f"🔹{cid}"
        used.add(best_emoji)
        assignment[cid] = best_emoji
    return assignment


def format_feature_value(feat, value):
    """Human-readable representation of a feature's mean value."""
    if feat == "MonthlyIncome":
        return f"${value:,.0f}"
    if feat == "Education":
        return f"{value:.1f} ({EDU_LABELS.get(int(round(value)), 'N/A')})"
    if feat == "JobLevel":
        return f"{value:.1f} ({JOBLEVEL_LABELS.get(int(round(value)), 'N/A')})"
    if feat == "JobSatisfaction":
        return f"{value:.1f} ({SAT_LABELS.get(int(round(value)), 'N/A')})"
    if feat == "WorkLifeBalance":
        return f"{value:.1f} ({WLB_LABELS.get(int(round(value)), 'N/A')})"
    return f"{value:.1f}"


def build_personas(df, overall_mean, overall_std, overall_attrition):
    """Build a descriptive persona (name, emoji, bullet points, KPIs) for
    every cluster present in df['Cluster'], derived entirely from the data
    so the app remains correct if the underlying dataset changes.

    Bullets are structured as {"text": ..., "color": "green"|"red"|None}:
    - For every field except attrition, green = above the company average,
      red = below average.
    - For attrition specifically, this is inverted: green = below-average
      (good/low risk), red = above-average (bad/high risk).
    Every persona gets a unique emoji (see assign_unique_emojis)."""
    draft = {}
    cluster_traits = {}
    for cluster_id in sorted(df["Cluster"].unique()):
        cid = int(cluster_id)
        cdf = df[df["Cluster"] == cluster_id]
        z = (cdf[NUMERIC_FEATURES].mean() - overall_mean) / overall_std
        z_sorted = z.reindex(z.abs().sort_values(ascending=False).index)

        name_parts = []
        for feat in z_sorted.index:
            if len(name_parts) >= 2:
                break
            val = z_sorted[feat]
            if abs(val) < 0.25:
                continue
            neg_label, pos_label = TRAITS[feat]
            name_parts.append(pos_label if val > 0 else neg_label)
        base_name = " & ".join(name_parts) if name_parts else "Balanced Workforce Segment"

        attr_rate = float((cdf["Attrition"] == "Yes").mean())
        if attr_rate > overall_attrition * 1.25:
            risk_tag = " (High Attrition Risk)"
        elif attr_rate < overall_attrition * 0.6:
            risk_tag = " (Low Attrition Risk)"
        else:
            risk_tag = ""
        full_name = base_name + risk_tag

        attr_rel = (attr_rate - overall_attrition) / overall_attrition if overall_attrition > 0 else 0.0
        traits = z.to_dict()
        traits["attr"] = float(np.clip(attr_rel, -3, 3))
        cluster_traits[cid] = traits

        female_pct = float((cdf["Gender"] == "Female").mean() * 100)
        male_pct = 100 - female_pct
        top_dept = cdf["Department"].mode().iat[0] if not cdf["Department"].mode().empty else "N/A"

        bullets = []
        for feat in NUMERIC_FEATURES:
            cluster_val = float(cdf[feat].mean())
            pop_val = float(overall_mean[feat])
            color = "green" if cluster_val > pop_val else ("red" if cluster_val < pop_val else None)
            text = (
                f"{FEATURE_LABELS[feat]}: {format_feature_value(feat, cluster_val)} "
                f"vs. company avg {format_feature_value(feat, pop_val)}"
            )
            bullets.append({"text": text, "color": color})

        # Attrition color is inverted relative to every other bullet:
        # a LOWER-than-average attrition rate is the desirable outcome (green).
        attr_color = "red" if attr_rate > overall_attrition else ("green" if attr_rate < overall_attrition else None)
        bullets.append({
            "text": f"Attrition Rate: {attr_rate*100:.1f}% vs. company avg {overall_attrition*100:.1f}%",
            "color": attr_color,
        })
        bullets.append({"text": f"Most common department: {top_dept}", "color": None})
        bullets.append({"text": f"Gender mix: {female_pct:.0f}% Female / {male_pct:.0f}% Male", "color": None})

        draft[cid] = {
            "cluster": cid,
            "name": full_name,
            "bullets": bullets,
            "size": int(len(cdf)),
            "attrition_rate": attr_rate,
            "avg_income": float(cdf["MonthlyIncome"].mean()),
        }

    emoji_assignment = assign_unique_emojis(cluster_traits)
    for cid in draft:
        draft[cid]["emoji"] = emoji_assignment[cid]

    return draft


# ---------------------------------------------------------------------------
# 6. BUILD EVERYTHING ONCE AT STARTUP
# ---------------------------------------------------------------------------

df_clean = load_and_clean_data()

X_scaled_full, scaler = build_cluster_matrix(df_clean)

diagnostics_df = compute_diagnostics(X_scaled_full)
OPTIMAL_K = choose_optimal_k(diagnostics_df)

df_clustered, kmeans_model = fit_final_model(df_clean, X_scaled_full, OPTIMAL_K)

pca_coords, pca_model = compute_pca_3d(X_scaled_full)
df_clustered["PC1"] = pca_coords[:, 0]
df_clustered["PC2"] = pca_coords[:, 1]
df_clustered["PC3"] = pca_coords[:, 2]

OVERALL_MEAN = df_clustered[NUMERIC_FEATURES].mean()
OVERALL_STD = df_clustered[NUMERIC_FEATURES].std().replace(0, 1)
OVERALL_ATTRITION = float((df_clustered["Attrition"] == "Yes").mean())

PERSONAS = build_personas(df_clustered, OVERALL_MEAN, OVERALL_STD, OVERALL_ATTRITION)
CLUSTER_IDS = sorted(PERSONAS.keys())
CLUSTER_COLOR_MAP = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(CLUSTER_IDS)}

# Centroids in the *full encoded/scaled feature space*, used by the
# simulator to find the nearest cluster for a hypothetical employee.
CENTROIDS_SCALED = kmeans_model.cluster_centers_  # shape (k, n_features), ordered by cluster label 0..k-1


# ---------------------------------------------------------------------------
# 7. FIGURE BUILDERS
# ---------------------------------------------------------------------------

def make_diagnostics_figure(diag_df, optimal_k):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=diag_df["k"], y=diag_df["wcss"], name="WCSS (Elbow)",
        mode="lines+markers", yaxis="y1",
        line=dict(color="#0f62fe", width=3), marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=diag_df["k"], y=diag_df["silhouette"], name="Silhouette Score",
        mode="lines+markers", yaxis="y2",
        line=dict(color="#da1e28", width=3, dash="dot"), marker=dict(size=8),
    ))
    fig.add_vline(x=optimal_k, line_width=2, line_dash="dash", line_color="#24a148")
    fig.add_annotation(
        x=optimal_k, y=1.05, yref="paper", showarrow=False,
        text=f"Selected k = {optimal_k}", font=dict(color="#24a148", size=13, weight="bold"),
    )
    fig.update_layout(
        xaxis=dict(title="Number of Clusters (k)", dtick=1),
        yaxis=dict(title=dict(text="WCSS (Inertia)", font=dict(color="#0f62fe")), tickfont=dict(color="#0f62fe")),
        yaxis2=dict(title=dict(text="Silhouette Score", font=dict(color="#da1e28")), tickfont=dict(color="#da1e28"),
                     overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        margin=dict(t=70, l=60, r=60, b=50),
        plot_bgcolor="white", paper_bgcolor="white",
        height=460,
    )
    return fig


def make_3d_scatter(df_plot, highlight_cluster=None):
    fig = go.Figure()
    for cid in CLUSTER_IDS:
        sub = df_plot[df_plot["Cluster"] == cid]
        if highlight_cluster is not None and cid != highlight_cluster:
            opacity = 0.15
        else:
            opacity = 0.85
        fig.add_trace(go.Scatter3d(
            x=sub["PC1"], y=sub["PC2"], z=sub["PC3"],
            mode="markers",
            name=f"{PERSONAS[cid]['emoji']} Cluster {cid}",
            marker=dict(size=4, color=CLUSTER_COLOR_MAP[cid], opacity=opacity),
            text=[f"{PERSONAS[cid]['name']}" for _ in range(len(sub))],
            hovertemplate="%{text}<br>PC1=%{x:.2f}, PC2=%{y:.2f}, PC3=%{z:.2f}<extra></extra>",
        ))
    fig.update_layout(
        scene=dict(
            xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3",
        ),
        margin=dict(t=10, l=0, r=0, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="left", x=0),
        height=520,
    )
    return fig


# ---------------------------------------------------------------------------
# 8. DASH APP
# ---------------------------------------------------------------------------

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title=APP_TITLE,
    suppress_callback_exceptions=True,
)
server = app.server  # exposed for WSGI-based deployment (e.g. Plotly Cloud)


def kpi_card(title, value, subtitle=None, color="primary"):
    return dbc.Card(
        dbc.CardBody([
            html.Div(title, className="text-muted small text-uppercase fw-bold"),
            html.H2(value, className="mb-0", style={"color": "#161616"}),
            html.Div(subtitle or "", className="text-muted small"),
        ]),
        className="shadow-sm border-0 h-100",
        style={"borderLeft": f"5px solid var(--bs-{color})"},
    )


def render_bullets(bullets):
    """Render structured persona bullets, coloring above-average data
    points green and below-average red (inverted for attrition)."""
    items = []
    for b in bullets:
        style = {}
        if b.get("color") == "green":
            style = {"color": "#198754", "fontWeight": 600}
        elif b.get("color") == "red":
            style = {"color": "#dc3545", "fontWeight": 600}
        items.append(html.Li(b["text"], style=style))
    return html.Ul(items, className="mb-0 ps-3")


def persona_card_body(cid):
    p = PERSONAS[cid]
    return html.Div([
        html.Div(
            f"{p['size']:,} employees • {p['attrition_rate']*100:.1f}% attrition rate",
            className="text-muted small mb-2",
        ),
        render_bullets(p["bullets"]),
    ])


def persona_accordion():
    items = []
    for cid in CLUSTER_IDS:
        p = PERSONAS[cid]
        items.append(
            dbc.AccordionItem(
                persona_card_body(cid),
                title=[
                    html.Span(p["emoji"], style={"fontSize": "1.3rem", "marginRight": "0.5rem"}),
                    html.Span(p["name"], className="fw-semibold"),
                ],
                item_id=str(cid),
            )
        )
    return dbc.Accordion(
        items,
        id="cluster-accordion",
        active_item=str(CLUSTER_IDS[0]),
        always_open=False,
    )


def diagnostics_tab():
    return dbc.Container([
        html.H4("Clustering Diagnostics", className="mt-4 mb-1"),
        html.P(
            "To choose the number of employee segments (k), we evaluate K-Means "
            "solutions for k = 2 through k = 10 using two complementary metrics: "
            "the Elbow Method (within-cluster sum of squares, WCSS) and the "
            "Silhouette Score (how well-separated and cohesive the clusters are). "
            f"The app selects k = {OPTIMAL_K}, the value with the strongest "
            "silhouette score among interpretable, business-relevant segmentations "
            "(k ≥ 3) — avoiding a trivial 2-way split that would simply mirror the "
            "Attrition label.",
            className="text-muted",
        ),
        dcc.Graph(figure=make_diagnostics_figure(diagnostics_df, OPTIMAL_K), config={"displayModeBar": False}),
        dbc.Row([
            dbc.Col(kpi_card("Selected k", str(OPTIMAL_K), "Employee segments", "success"), md=4),
            dbc.Col(kpi_card(
                "Silhouette @ k",
                f"{diagnostics_df.loc[diagnostics_df['k'] == OPTIMAL_K, 'silhouette'].iat[0]:.3f}",
                "Higher is better (max 1.0)", "info"), md=4),
            dbc.Col(kpi_card(
                "WCSS @ k",
                f"{diagnostics_df.loc[diagnostics_df['k'] == OPTIMAL_K, 'wcss'].iat[0]:,.0f}",
                "Within-cluster sum of squares", "primary"), md=4),
        ], className="mt-3 mb-4 g-3"),
    ], fluid=True)


def segmentation_tab():
    default_cluster = CLUSTER_IDS[0]
    return dbc.Container([
        dbc.Row([
            dbc.Col([
                html.H5("Employee Segments", className="mt-4 mb-2"),
                html.P("Click a segment to expand its persona.", className="text-muted small"),
                persona_accordion(),
            ], md=4),
            dbc.Col([
                html.H4("Employee Segmentation", className="mt-4"),
                dbc.Row(id="segmentation-kpis", className="g-3 mb-3"),
                dcc.Graph(id="cluster-3d-scatter", config={"displayModeBar": True}),
            ], md=8),
        ]),
        dcc.Store(id="selected-cluster-store", data=default_cluster),
    ], fluid=True)


def simulator_tab():
    sliders = []
    for feat in NUMERIC_FEATURES:
        lo, hi = NUMERIC_RANGES[feat]
        default = int(round(OVERALL_MEAN[feat]))
        step = 100 if feat == "MonthlyIncome" else 1
        marks = {int(lo): str(int(lo)), int(hi): str(int(hi))}
        sliders.append(html.Div([
            html.Label(FEATURE_LABELS[feat], className="fw-semibold small"),
            dcc.Slider(
                id={"type": "sim-slider", "index": feat},
                min=lo, max=hi, step=step, value=default,
                marks=marks,
                tooltip={"placement": "top", "always_visible": False},
            ),
        ], className="mb-4"))

    # Department and Gender are clustering inputs too (per the brief's
    # instruction to encode categorical variables), so the simulator needs
    # a way to set them. Sliders don't apply to categories, so we use
    # dropdowns for these two instead.
    categorical_inputs = html.Div([
        html.Div([
            html.Label("Department", className="fw-semibold small"),
            dcc.Dropdown(
                id="sim-department",
                options=[{"label": d, "value": d} for d in DEPARTMENT_CATEGORIES],
                value=DEPARTMENT_CATEGORIES[0],
                clearable=False,
            ),
        ], className="mb-4"),
        html.Div([
            html.Label("Gender", className="fw-semibold small"),
            dcc.Dropdown(
                id="sim-gender",
                options=[{"label": g, "value": g} for g in GENDER_CATEGORIES],
                value=GENDER_CATEGORIES[0],
                clearable=False,
            ),
        ], className="mb-4"),
    ])

    return dbc.Container([
        html.H4("Cluster Assignment Simulator", className="mt-4 mb-1"),
        html.P(
            "Set an employee's characteristics below to see which existing "
            "segment they most closely resemble, and that segment's observed "
            "attrition rate. This identifies the closest peer group — it does "
            "not predict whether this specific individual will leave.",
            className="text-muted",
        ),
        dbc.Row([
            dbc.Col(html.Div([categorical_inputs] + sliders), md=6),
            dbc.Col(html.Div(id="simulator-output"), md=6),
        ], className="g-4"),
    ], fluid=True)


app.layout = dbc.Container([
    dbc.NavbarSimple(brand=f"🏢 {APP_TITLE}", color="dark", dark=True, fluid=True, className="mb-2"),
    dcc.Tabs(id="main-tabs", value="tab-diagnostics", children=[
        dcc.Tab(label="Clustering Diagnostics", value="tab-diagnostics"),
        dcc.Tab(label="Employee Segmentation", value="tab-segmentation"),
        dcc.Tab(label="Simulator", value="tab-simulator"),
    ]),
    html.Div(id="tab-content"),
], fluid=True, style={"backgroundColor": "#f4f4f4", "minHeight": "100vh", "paddingBottom": "2rem"})


# ---------------------------------------------------------------------------
# 9. CALLBACKS
# ---------------------------------------------------------------------------

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab_value):
    if tab_value == "tab-diagnostics":
        return diagnostics_tab()
    if tab_value == "tab-segmentation":
        return segmentation_tab()
    if tab_value == "tab-simulator":
        return simulator_tab()
    return html.Div("Unknown tab.")


@app.callback(
    Output("selected-cluster-store", "data"),
    Input("cluster-accordion", "active_item"),
    prevent_initial_call=True,
)
def update_selected_cluster(active_item):
    # Collapsing the open item sends active_item=None; keep showing the
    # last-selected segment rather than clearing the view.
    if not active_item:
        raise dash.exceptions.PreventUpdate
    try:
        return int(active_item)
    except (TypeError, ValueError):
        raise dash.exceptions.PreventUpdate


@app.callback(
    Output("segmentation-kpis", "children"),
    Output("cluster-3d-scatter", "figure"),
    Input("selected-cluster-store", "data"),
)
def update_segmentation_view(selected_cluster):
    if selected_cluster is None or selected_cluster not in PERSONAS:
        selected_cluster = CLUSTER_IDS[0]

    persona = PERSONAS[selected_cluster]

    kpis = [
        dbc.Col(kpi_card("Cluster Size", f"{persona['size']:,}", "employees", "primary"), md=4),
        dbc.Col(kpi_card("Attrition Rate", f"{persona['attrition_rate']*100:.1f}%",
                          f"Company avg {OVERALL_ATTRITION*100:.1f}%", "danger"), md=4),
        dbc.Col(kpi_card("Avg Monthly Income", f"${persona['avg_income']:,.0f}", "USD", "success"), md=4),
    ]

    fig = make_3d_scatter(df_clustered, highlight_cluster=selected_cluster)

    return kpis, fig


@app.callback(
    Output("simulator-output", "children"),
    Input({"type": "sim-slider", "index": ALL}, "value"),
    Input("sim-department", "value"),
    Input("sim-gender", "value"),
    State({"type": "sim-slider", "index": ALL}, "id"),
)
def run_simulator(slider_values, department, gender, slider_ids):
    if not slider_values or any(v is None for v in slider_values) or not department or not gender:
        return dbc.Alert("Adjust the inputs to simulate an employee.", color="secondary")

    feat_order = [i["index"] for i in slider_ids]
    input_dict = dict(zip(feat_order, slider_values))
    row = {f: input_dict[f] for f in NUMERIC_FEATURES}
    row["Department"] = department
    row["Gender"] = gender
    x_row_df = pd.DataFrame([row])

    x_scaled, _ = build_cluster_matrix(x_row_df, fit_scaler=scaler)
    distances = np.linalg.norm(CENTROIDS_SCALED - x_scaled, axis=1)
    predicted_cluster = int(np.argmin(distances))

    if predicted_cluster not in PERSONAS:
        return dbc.Alert("Could not determine a matching segment.", color="warning")

    persona = PERSONAS[predicted_cluster]

    return dbc.Card(
        dbc.CardBody([
            html.Div("This employee profile is closest to:", className="text-muted small text-uppercase fw-bold"),
            html.Div([
                html.Span(persona["emoji"], style={"fontSize": "2.8rem"}),
                html.H3(persona["name"], className="d-inline-block ms-2 align-middle"),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(kpi_card("Segment Size", f"{persona['size']:,}", "employees", "primary"), md=6),
                dbc.Col(kpi_card("Segment Attrition Rate", f"{persona['attrition_rate']*100:.1f}%",
                                  f"Company avg {OVERALL_ATTRITION*100:.1f}%", "danger"), md=6),
            ], className="g-3 mb-3"),
            html.Hr(),
            html.H6("Segment Profile"),
            render_bullets(persona["bullets"]),
        ]),
        className="shadow-sm border-0",
        style={"borderTop": f"4px solid {CLUSTER_COLOR_MAP[predicted_cluster]}"},
    )


# ---------------------------------------------------------------------------
# 10. ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
