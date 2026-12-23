"""Member 4: dashboard. It loads what Members 1, 2 and 3 saved and never trains a model.

Run  : python -m streamlit run app.py
Look : colours and fonts are in .streamlit/config.toml. Light and dark mode: menu at the top right.
"""
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from contract import RISK_LEVELS, load, risk_label, split_by_time
from member1_preprocess import build_series
from priority import LOW_GROUP, SAFE_COVER, add_priority
from risk import RULE, build_features
from transfers import plan_transfers

KEYS = ["district", "month", "commodity"]

st.set_page_config(page_title="AnnaSuraksha", page_icon=":material/grain:", layout="wide")

# One set of chart colours for each mode, so everything stays readable
DARK = st.context.theme.type == "dark"
if DARK:
    GREEN, OCHRE, MUTED, GRID, TEXT = "#6fb39c", "#d9a55b", "#8b9691", "#2c3431", "#e4e9e6"
    RISK = {"High": "#e08a80", "Medium": "#d9a55b", "Low": "#6fb39c"}
    RISK_FILL = {"High": "#4a2a27", "Medium": "#463a23", "Low": "#21392f"}
    RISK_TEXT = {"High": "#f0b3ab", "Medium": "#ecc98f", "Low": "#a5d3c3"}
else:
    GREEN, OCHRE, MUTED, GRID, TEXT = "#1f5c4a", "#c0812b", "#8a9691", "#e6ebe8", "#1c2723"
    RISK = {"High": "#b3392c", "Medium": "#c0812b", "Low": "#2f7d64"}
    RISK_FILL = {"High": "#f8e3e0", "Medium": "#f8edda", "Low": "#e0efe9"}
    RISK_TEXT = {"High": "#8f2a20", "Medium": "#7a4f12", "Low": "#1f5c4a"}
GROUP_COLOUR = {LOW_GROUP: OCHRE, "Large districts": GREEN, "Typical districts": MUTED}


# ---------- Data ----------

@st.cache_data
def read_files():
    """Read and check every file. Raises an error with a clear message if something is wrong."""
    processed = load("data/processed.csv", "processed")
    forecast = load("outputs/forecast.csv", "forecast")
    risk = load("outputs/risk.csv", "risk")
    clusters = load("outputs/clusters.csv", "clusters")
    profile = pd.read_csv("outputs/cluster_profile.csv")
    next_stock = pd.read_csv("data/next_month_stock.csv", parse_dates=["month"])
    draws = pd.read_csv("outputs/risk_draws.csv")

    stock = pd.concat([processed[KEYS + ["available_stock"]], next_stock[KEYS + ["available_stock"]]])
    table = (forecast.merge(risk.drop(columns="model"), on=KEYS)
             .merge(stock, on=KEYS)
             .merge(clusters, on="district")
             .merge(profile[["district", "share_given"]], on="district"))
    if len(table) != len(forecast):
        raise ValueError("The output files do not match each other. Run all the scripts again, in order.")

    # Second opinion: the same risk rule, but on Member 1's forecast instead of last month's demand
    table["forecast_risk"] = [risk_label(s, d) for s, d in zip(table["available_stock"], table["forecast_qty"])]
    table["check"] = (table["risk_level"] != table["forecast_risk"]).map({True: "Disagree", False: "Agree"})

    table = add_priority(table)

    # Next month only: in how many of the simulated stock draws is this district High?
    high_share = 100 * (draws["risk_level"] == "High").groupby(draws["district"]).mean()
    table["high_share"] = table["district"].map(high_share).where(table["month"] == table["month"].max())
    return processed, table, profile, draws


try:
    processed, table, profile, draws = read_files()
except FileNotFoundError as error:
    st.error(f"File not found: {error.filename}. Run the scripts in the README first.")
    st.stop()
except KeyError as error:
    st.error(f"A file is missing the column {error}. Run the scripts in the README again.")
    st.stop()
except ValueError as error:
    st.error(f"A file has a problem. {error}")
    st.stop()

MONTHS = sorted(table["month"].unique(), reverse=True)
DISTRICTS = sorted(table["district"].unique())
FIRST, LAST = processed["month"].min(), processed["month"].max()
_, VAL, TEST = split_by_time(processed)
CHOSEN = table["model"].iloc[0]                     # the forecast model that forecast.py picked


# ---------- Shared parts ----------

def show(fig, height, key, **options):
    """Give every chart the same quiet look."""
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=30, b=0), font_color=TEXT,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, title_text=""))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return st.plotly_chart(fig, key=key, config={"displaylogo": False,
                           "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}, **options)


def header(title, text):
    st.title(title)
    st.caption(text)


def period(rows):
    return f"{rows['month'].min():%B %Y} to {rows['month'].max():%B %Y}"


def missing_months():
    """Months where at least 5 districts have no record."""
    found = processed.groupby("month").size().reindex(pd.date_range(FIRST, LAST, freq="MS"), fill_value=0)
    return ", ".join(f"{m:%b %Y}" for m in found.index[found <= len(DISTRICTS) - 5])


def biggest_jump():
    """The district and month with the biggest change in the test months."""
    change = processed.sort_values("month").groupby("district")["distributed"].diff().abs()
    row = processed.loc[change[processed["month"] >= TEST["month"].min()].idxmax()]
    return f"{row['district']}, {row['month']:%B %Y}"


def month_name(m):
    return f"{m:%B %Y}" + (" (forecast)" if m == MONTHS[0] else " (test month)")


def risk_style(value):
    return f"background-color: {RISK_FILL[value]}; color: {RISK_TEXT[value]}; font-weight: 600"


# ---------- Pages ----------

def overview():
    header("AnnaSuraksha: district overview", "Which districts to check first, and how much extra grain they may need.")
    st.info("**Stock is simulated**, so risk levels show how the tool works and are not real shortages. "
            f"Grain given out and allocation are real records, up to {LAST:%B %Y}. A person should check before acting.",
            icon=":material/info:")

    a, b, c = st.columns([1, 1, 1])
    month = a.selectbox("Month", MONTHS, format_func=month_name)
    levels = b.multiselect("Risk level", RISK_LEVELS, placeholder="All levels")
    groups = c.multiselect("District group", sorted(table["cluster_name"].unique()), placeholder="All groups")
    now = table[table["month"] == month]
    if levels:
        now = now[now["risk_level"].isin(levels)]
    if groups:
        now = now[now["cluster_name"].isin(groups)]
    if now.empty:
        st.warning("No district matches these filters. Remove one to see results.")
        return

    a, b, c, d = st.columns(4)
    a.metric("Districts at high risk", f"{(now['risk_level'] == 'High').sum()} of {len(now)}", border=True)
    b.metric("Forecast demand", f"{now['forecast_qty'].sum():,.0f} t", border=True)
    c.metric("Stock, simulated", f"{now['available_stock'].sum():,.0f} t", border=True)
    d.metric("Extra needed", f"{now['extra_needed'].sum():,.0f} t", border=True,
             help=f"Grain needed so that every district has at least {SAFE_COVER:g} times its forecast demand.")

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.subheader("Stock compared with demand")
        top = now.head(15).iloc[::-1]                 # plotly draws from the bottom up
        fig = go.Figure()
        for r in top.itertuples():                    # the line between the two dots is the gap
            fig.add_shape(type="line", y0=r.district, y1=r.district, x0=r.available_stock, x1=r.forecast_qty,
                          line=dict(color=RISK[r.risk_level], width=3), layer="below")
        fig.add_scatter(x=top["available_stock"], y=top["district"], mode="markers", name="Stock, simulated",
                        marker=dict(color=GREEN, size=11), hovertemplate="%{y}<br>Stock: %{x:,.0f} t<extra></extra>")
        fig.add_scatter(x=top["forecast_qty"], y=top["district"], mode="markers", name="Forecast demand",
                        marker=dict(color=OCHRE, size=11, symbol="diamond"),
                        hovertemplate="%{y}<br>Forecast demand: %{x:,.0f} t<extra></extra>")
        fig.update_xaxes(title="Tonnes", tickformat=",")
        fig.update_yaxes(showgrid=False)
        show(fig, 430, "stock_demand")
        st.caption("Top 15 by priority. The line shows the gap, coloured by risk level. "
                   "Demand to the right of stock means stock may run out.")

    with right.container(border=True):
        st.subheader("Risk by district group")
        counts = now.groupby(["cluster_name", "risk_level"]).size().unstack(fill_value=0)
        fig = go.Figure([go.Bar(y=counts.index, x=counts[level], name=level, orientation="h", marker_color=RISK[level],
                                hovertemplate="%{y}<br>" + level + " risk: %{x} districts<extra></extra>")
                         for level in RISK_LEVELS if level in counts])
        fig.update_layout(barmode="stack", bargap=0.45)
        fig.update_xaxes(title="Number of districts", dtick=5)
        show(fig, 235, "risk_groups")

    with right.container(border=True):
        st.subheader("Priority rule")
        st.markdown(f"1. Risk level: High, then Medium, then Low\n2. Inside a level, the group *{LOW_GROUP}* first\n"
                    "3. Then the district that needs the most extra grain")

    st.subheader("Priority list")
    clash = now[now["check"] == "Disagree"]
    if clash.empty:
        st.caption("Risk model and forecast agree for every district shown.")
    else:
        st.warning(f"Risk model and forecast disagree for {len(clash)}: {', '.join(clash['district'])}. Check these by hand.")
    if month == MONTHS[0]:
        st.caption("The new allocation is not known yet, so this forecast is almost the same as last month's demand.")
        high = (draws["risk_level"] == "High").groupby(draws["draw"]).sum()
        st.caption(f"The risk levels come from one random stock draw. Over {len(high)} draws, the number of High districts in the "
                   f"whole state was {high.mean():.0f} on average, and between {high.min()} and {high.max()}. "
                   "'High in draws' shows how often each district was High.")
    columns = ["priority", "district", "risk_level", "forecast_risk", "check", "forecast_qty", "available_stock", "cover", "extra_needed",
               "share_given", "why"]
    if month == MONTHS[0]:
        columns.insert(3, "high_share")
    shown = now[columns].round({"forecast_qty": 0, "available_stock": 0, "extra_needed": 0})
    st.dataframe(shown.style.map(risk_style, subset=["risk_level", "forecast_risk"]), hide_index=True, height=420, column_config={
        "priority": st.column_config.NumberColumn("Priority", width="small"),
        "district": "District", "risk_level": "Risk (model)", "forecast_risk": "Risk (forecast)", "check": "Check", "why": "Reason",
        "high_share": st.column_config.NumberColumn("High in draws", format="%.0f%%"),
        "forecast_qty": st.column_config.NumberColumn("Forecast demand (t)", format="localized", step=1),
        "available_stock": st.column_config.NumberColumn("Stock, simulated (t)", format="localized", step=1),
        "cover": st.column_config.NumberColumn("Stock / demand", format="%.2f"),
        "extra_needed": st.column_config.NumberColumn("Extra needed (t)", format="localized", step=1),
        "share_given": st.column_config.NumberColumn("Share given out", format="%.1f%%")})
    st.download_button("Download list as CSV", now[columns].round(2).to_csv(index=False),
                       f"priority_{month:%Y_%m}.csv", "text/csv", icon=":material/download:")


def district():
    header("District detail", "History, forecast and risk for one district.")
    name = st.selectbox("District", DISTRICTS)
    rows = table[table["district"] == name].sort_values("month")
    latest = rows.iloc[-1]

    a, b, c, d = st.columns(4)
    a.metric(f"Forecast, {latest['month']:%b %Y}", f"{latest['forecast_qty']:,.0f} t", border=True)
    b.metric("Risk, on simulated stock", latest["risk_level"], border=True)
    c.metric("Priority", f"{latest['priority']} of {len(DISTRICTS)}", border=True)
    d.metric("Share of allocation given out", f"{latest['share_given']:.1f}%", border=True,
             help=f"Real records, {VAL['month'].max() - pd.DateOffset(months=11):%B %Y} to {VAL['month'].max():%B %Y}.")

    with st.container(border=True):
        st.subheader("Allocation and grain given out")
        # asfreq leaves a gap in the line where records are missing
        history = processed[processed["district"] == name].set_index("month")[["allocated", "distributed"]].asfreq("MS")
        hover = "%{y:,.0f} t"
        fig = go.Figure([
            go.Scatter(x=history.index, y=history["allocated"], name="Allocated", hovertemplate=hover,
                       line=dict(color=MUTED, width=1.5, dash="dot")),
            go.Scatter(x=history.index, y=history["distributed"], name="Given out", hovertemplate=hover,
                       line=dict(color=GREEN, width=2.5)),
            go.Scatter(x=rows["month"], y=rows["forecast_qty"], name="Forecast", mode="markers", hovertemplate=hover,
                       marker=dict(color=OCHRE, size=9, symbol="diamond"))])
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(title="Tonnes", rangemode="tozero", tickformat=",")
        years = st.segmented_control("Period", ["1 year", "2 years", "All"], default="All", label_visibility="collapsed")
        if years in ("1 year", "2 years"):
            start = latest["month"] - pd.DateOffset(years=int(years[0]))
            fig.update_xaxes(range=[start, latest["month"] + pd.DateOffset(days=20)])
        fig.update_xaxes(hoverformat="%B %Y")
        show(fig, 400, "history")
        st.caption("Gaps are months with missing records. Drag across the chart to zoom, double-click to reset.")

    with st.container(border=True):
        st.subheader("How close were the forecasts?")
        tested = rows.dropna(subset=["actual_qty"])
        result = pd.DataFrame({"Month": tested["month"].dt.strftime("%b %Y"), "Forecast (t)": tested["forecast_qty"],
                               "Actual (t)": tested["actual_qty"],
                               "Difference (%)": 100 * (tested["forecast_qty"] / tested["actual_qty"] - 1)})
        st.dataframe(result.style.format({"Forecast (t)": "{:,.0f}", "Actual (t)": "{:,.0f}", "Difference (%)": "{:+.1f}"}),
                     hide_index=True)


def groups():
    header("District groups", "Districts grouped by size and by how much of their allocation was given out. Real records only.")
    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.subheader("Size and share given out")
        fig = go.Figure()
        for name, rows in profile.groupby("cluster_name"):
            fig.add_scatter(x=rows["demand"], y=rows["share_given"], mode="markers", name=name, text=rows["district"],
                            marker=dict(color=GROUP_COLOUR.get(name, MUTED), size=12, line=dict(width=1, color=GRID)),
                            hovertemplate="<b>%{text}</b><br>%{x:,.0f} t a month<br>%{y:.1f}% given out<extra></extra>")
        fig.update_xaxes(title="Tonnes given out per month", tickformat=",")
        fig.update_yaxes(title="Share of allocation given out", ticksuffix="%")
        show(fig, 430, "clusters")
        st.caption("Click a name in the legend to hide or show a group.")
    with right.container(border=True):
        st.subheader("What each group looks like")
        for name, rows in profile.groupby("cluster_name"):
            st.markdown(f"**{name}** ({len(rows)} districts)  \n{rows['demand'].mean():,.0f} t a month on average, "
                        f"{rows['share_given'].mean():.1f}% given out")
            st.caption(", ".join(rows["district"]))
    with st.container(border=True):
        st.subheader("Grain allocated but not given out")
        rows = profile.sort_values("not_given_out", ascending=False)
        fig = go.Figure(go.Bar(x=rows["district"], y=rows["not_given_out"],
                               marker_color=[GROUP_COLOUR.get(n, MUTED) for n in rows["cluster_name"]],
                               customdata=rows["cluster_name"],
                               hovertemplate="<b>%{x}</b><br>%{y:,.0f} t a month<br>%{customdata}<extra></extra>"))
        fig.update_yaxes(title="Tonnes per month", tickformat=",")
        fig.update_xaxes(tickangle=-45)
        show(fig, 360, "not_given")
        st.caption("Same colours as above. This does not prove that people went without food: some families may not have collected.")


def scenario():
    header("Try your own numbers", f"Change the inputs for {MONTHS[0]:%B %Y} and see what the saved models say.")
    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.subheader("Inputs")
        name = st.selectbox("District", DISTRICTS)
        past = processed[processed["district"] == name].sort_values("month")
        planned = table[(table["district"] == name) & (table["month"] == MONTHS[0])].iloc[0]
        alloc = st.number_input("Allocation (tonnes)", step=100.0, format="%.0f",
                                value=float(round(past["allocated"].iloc[-1])), key=f"alloc_{name}")
        stock = st.number_input("Stock at the start of the month (tonnes)", step=100.0, format="%.0f",
                                value=float(round(planned["available_stock"])), key=f"stock_{name}")
        if alloc <= 0:
            st.error("Allocation must be more than 0 tonnes.")
            return
        if stock < 0:
            st.error("Stock cannot be negative. Use 0 if there is none.")
            return
        usual = past["allocated"].tail(12).median()
        if stock > usual * 3:
            st.warning(f"This stock is far above a normal month's allocation for {name} (about {usual:,.0f} t). "
                       "Check that it is in tonnes.")
        if not usual / 3 < alloc < usual * 3:
            st.warning(f"This allocation is far from normal for {name} (about {usual:,.0f} t). Do not trust the result.")

    with right.container(border=True):
        st.subheader("Result")
        try:
            forecaster, classifier = joblib.load("models/forecast.joblib"), joblib.load("models/risk.joblib")
            # Each model gets features from the code it was trained with
            ahead = build_series(past, next_alloc=alloc).tail(1)
            demand = ahead["lag_1"].iloc[0] * forecaster["model"].predict(ahead[forecaster["features"]])[0]
            new = pd.DataFrame({"month": [MONTHS[0]], "allocated": [alloc], "available_stock": [stock]})
            features = build_features(pd.concat([past, new])).tail(1)
            level = classifier["model"].predict(features[classifier["features"]])[0]
        except Exception:            # a damaged or outdated model file can fail in many ways
            st.error("A saved model is missing or does not fit. Run forecast.py and risk.py again.")
            return
        if demand <= 0:
            st.error("The model predicts no demand for these inputs, so the result cannot be trusted. Try a larger allocation.")
            return
        x, y, w, z = st.columns(4)
        x.metric("Forecast demand", f"{demand:,.0f} t")
        y.metric("Risk", risk_label(stock, demand), help="From stock / forecast demand.")
        w.metric("Risk model says", level, help="Second opinion from the Random Forest.")
        z.metric("Stock / demand", f"{stock / demand:.2f}")
        fig = go.Figure(go.Bar(x=[stock, demand], y=["Stock", "Forecast demand"], orientation="h", width=0.5,
                               marker_color=[GREEN, OCHRE], hovertemplate="%{y}: %{x:,.0f} t<extra></extra>"))
        fig.add_vline(x=SAFE_COVER * demand, line=dict(color=MUTED, dash="dash"),
                      annotation_text=f"Safe level ({SAFE_COVER:g} x demand)", annotation_position="top")
        fig.update_xaxes(title="Tonnes", tickformat=",", rangemode="tozero")
        show(fig, 230, "scenario")
        if level != risk_label(stock, demand):
            st.warning("The risk model disagrees. Go by the main risk level, and check this district by hand. "
                       "The model can be wrong for unusual numbers, such as no stock at all.")
        st.caption("Risk uses stock / forecast demand. The risk model uses last month's demand and past trends.")


def transfers():
    header("Transfer planner", f"Which districts could send grain to others in {MONTHS[0]:%B %Y}.")
    st.info("**Stock is simulated**, so these moves show how the tool works and are not real advice. "
            "Distance, transport cost and storage are not included. A person must check before food is moved.",
            icon=":material/info:")
    level = st.radio("Bring every district up to", [1.0, SAFE_COVER], horizontal=True, format_func={
        1.0: "Forecast demand (1.0)", SAFE_COVER: f"Safe level ({SAFE_COVER:g} x demand)"}.get)
    now = table[table["month"] == MONTHS[0]]
    moves, short = plan_transfers(now, level)
    moved, missing = moves["tonnes"].sum(), short.sum()
    gap = now["available_stock"] - level * now["forecast_qty"]

    a, b, c, d = st.columns(4)
    a.metric("Grain needed", f"{moved + missing:,.0f} t", border=True)
    b.metric("Spare grain available", f"{gap.clip(lower=0).sum():,.0f} t", border=True,
             help="What districts hold above the chosen level.")
    c.metric("Covered by transfers", f"{moved:,.0f} t", border=True)
    d.metric("New supply needed", f"{missing:,.0f} t", border=True)
    st.caption(f"{(gap < 0).sum()} of {len(now)} districts are below the chosen level. "
               "Transfers stop when every need is met or the spare grain runs out.")

    st.subheader("Suggested moves")
    if moves.empty:
        st.caption("No moves to suggest.")
    else:
        st.dataframe(moves, hide_index=True, column_config={
            "from": "From", "to": "To", "tonnes": st.column_config.NumberColumn("Tonnes", format="localized", step=1)})
        st.download_button("Download moves as CSV", moves.round(2).to_csv(index=False),
                           f"transfers_{MONTHS[0]:%Y_%m}.csv", "text/csv", icon=":material/download:")
    st.caption("The most urgent district in the priority list is served first. The district with the biggest surplus gives first. "
               "No district gives so much that it falls below the chosen level.")
    if not short.empty:
        st.subheader("Still short after the moves")
        st.warning(f"Transfers alone are not enough: {len(short)} districts still need {missing:,.0f} t of new supply.")
        st.dataframe(short.rename("tonnes").reset_index(), hide_index=True, column_config={
            "district": "District", "tonnes": st.column_config.NumberColumn("Still needed (t)", format="localized", step=1)})


def quality():
    header("Model quality", f"Models were picked on {period(VAL)}, then tested on {period(TEST)}.")
    try:
        demand, risk = pd.read_csv("outputs/forecast_metrics.csv"), pd.read_csv("outputs/risk_metrics.csv")
        confusion = pd.read_csv("outputs/risk_confusion.csv", index_col="truth")
        silhouette = pd.read_csv("outputs/cluster_metrics.csv")
        repeats = pd.read_csv("outputs/risk_draws_metrics.csv").set_index(["model", "measure"])["mean"]
        exams = demand["exam"][demand["exam"].str.startswith("test")].unique()
    except KeyError as error:
        st.error(f"A file is missing the column {error}. Run the scripts in the README again.")
        return
    except FileNotFoundError as error:
        st.error(f"File not found: {error.filename}. Run the scripts in the README again.")
        return
    except ValueError as error:
        st.error(f"A file has a problem. {error}")
        return

    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Demand forecast: error in the test")
        p, q = st.columns(2)
        exam = p.selectbox("Test", exams, format_func=str.capitalize)
        kind = q.selectbox("Measure", ["MAE", "median_error", "error_pct"], format_func={
            "MAE": "Average error (t)", "median_error": "Median error (t)", "error_pct": "Error, % of demand"}.get)
        unit, digits = ("%", 2) if kind == "error_pct" else (" t", 0)
        test = demand[demand["exam"] == exam].iloc[::-1]
        fig = go.Figure(go.Bar(x=test[kind], y=test["model"], orientation="h", width=0.5,
                               marker_color=[GREEN if m == CHOSEN else MUTED for m in test["model"]], textposition="outside",
                               texttemplate="%{x:." + str(digits) + "f}" + unit,
                               hovertemplate="%{y}<br>%{x:.2f}" + unit + "<extra></extra>"))
        fig.update_xaxes(title="Lower is better", range=[0, test[kind].max() * 1.25])
        show(fig, 260, "mae")
        st.caption("Green is our model. It does not beat the allocation rule, which uses no machine learning. Both have a lower "
                   f"average error than 'same as last month' because of one event: {biggest_jump()}. Without that row, or when "
                   "the new allocation is not known, our model is no better than 'same as last month'.")
    with right.container(border=True):
        st.subheader("Shortage risk: test results")
        fig = go.Figure(go.Heatmap(z=confusion.values, x=confusion.columns, y=confusion.index, showscale=False,
                                   colorscale=[[0, "rgba(0,0,0,0)"], [1, "#2f6b58" if DARK else "#a9d3c4"]],
                                   texttemplate="%{z}", textfont=dict(size=15, color=TEXT),
                                   hovertemplate="%{y}, %{x}: %{z}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(fig, 260, "confusion")
        st.caption("Correct answers are on the diagonal. Scores are high because stock is simulated and demand is steady. "
                   f"Over {draws['draw'].nunique()} stock draws, the average macro F1 is {repeats['Random Forest', 'macro_F1']:.2f} for the "
                   f"model and {repeats[RULE, 'macro_F1']:.2f} for a simple stock / last demand rule, so the model adds almost nothing.")

    with st.expander("All scores"):
        st.markdown("**Demand forecast** (tonnes)")
        st.dataframe(demand.round(3), hide_index=True)
        st.markdown("**Shortage risk**")
        st.dataframe(risk.round(3), hide_index=True)
        st.markdown("**District groups** (silhouette: 1 is very clear, 0 is overlapping)")
        st.dataframe(silhouette.round(3), hide_index=True)

    with st.container(border=True):
        st.subheader("Assumptions")
        st.markdown("""
- **Risk levels:** stock / demand below 1.0 is High, 1.0 to 1.2 is Medium, above 1.2 is Low. The team chose these limits.
- **Demand** means grain given out. If a shop ran out, the real need was higher.
- **Next month's allocation** is assumed to be the same as the last known month.
- **Months with missing records** in 5 or more districts: """ + missing_months() + """. The missing records are left out.
""")


# ---------- Menu ----------

page = st.navigation([
    st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(district, title="District detail", icon=":material/location_on:"),
    st.Page(groups, title="District groups", icon=":material/category:"),
    st.Page(scenario, title="Try your own numbers", icon=":material/tune:"),
    st.Page(transfers, title="Transfer planner", icon=":material/local_shipping:"),
    st.Page(quality, title="Model quality", icon=":material/fact_check:")])
with st.sidebar:
    st.markdown("**AnnaSuraksha**  \nFood shortage prediction for Karnataka")
    st.caption("Source: Annavitran, Government of India, through India Data Portal. " + period(processed) + ".")
page.run()