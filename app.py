import json, os
import pandas as pd, streamlit as st, torch
from PIL import Image
import insights
from core import TILE, TILE_HA, CLASSES, build, detect_loss, overlay

st.set_page_config(page_title="Forest Monitor", page_icon="🌳", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@700&display=swap');
.hero{background:linear-gradient(120deg,#0b2a20,#1f6b45 60%,#7a8f2a);box-shadow:0 8px 30px rgba(63,143,95,.35);color:#f1f7ee;padding:2rem;border-radius:18px 18px 70px 18px;margin-bottom:1rem}
.hero h1{font-family:Fraunces,Georgia,serif;color:#f1f7ee;font-size:2.4rem;padding:0 0 .5rem}
.hero p{margin:0;max-width:65ch;font-size:1.1rem}
[data-testid="stMetric"]{border-left:6px solid #3f8f5f;background:rgba(63,143,95,.12);padding:1rem;border-radius:8px}
.stTabs [data-baseweb="tab-list"]{gap:.5rem}
.stTabs [data-baseweb="tab"]{background:rgba(63,143,95,.14);border-radius:999px;padding:0 1.2rem}
.gauge{height:18px;border-radius:9px;background:linear-gradient(90deg,#3f8f5f,#e6b422,#c0392b);position:relative;margin:.3rem 0 1.8rem}
.gauge b{position:absolute;top:-5px;width:6px;height:28px;background:#fff;border:1px solid #000;border-radius:3px}
</style>
<div class="hero"><h1>Where has the forest gone?</h1>
<p>AI forest monitoring and deforestation detection. Compare two satellite images to find lost forest,
check the area's risks and see what to do next.</p></div>""", unsafe_allow_html=True)
for col, text in zip(st.columns(3), ["**1. Add two images** of the same place, old and new",
        "**2. See the loss** marked in red, with hectares and CO2",
        "**3. Act on it** using the area risks and action plan"]):
    col.info(text)

@st.cache_resource
def load(name):
    m = build(name)
    m.load_state_dict(torch.load(f"artifacts/{name}.pt", map_location="cpu"))
    return m.eval()

def write_report(facts):
    try:
        key = os.getenv("ANTHROPIC_API_KEY") or st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        key = None
    if key:
        try:
            import anthropic
            msg = anthropic.Anthropic(api_key=key).messages.create(
                model="claude-haiku-5-5", max_tokens=1000,
                messages=[{"role": "user", "content":
                    "Write a short forest monitoring report with findings, limitations and "
                    f"next steps. Use only these model estimates: {json.dumps(facts)}"}])
            return "".join(b.text for b in msg.content if b.type == "text")
        except Exception as e:
            st.warning(f"LLM unavailable: {e}")
    d = facts.get("detection", facts)
    lines = ["### 🌳 Forest monitoring report"]
    if "latitude" in facts:
        lines += [f"**Location:** {facts['latitude']}, {facts['longitude']}",
                  f"**Fire weather score:** {facts['fire_score']}/100",
                  "**Health check:** " + "; ".join(facts["health_risks"])]
    if "forest_lost_ha" in d:
        lines.append(f"**Uploaded images:** {d['forest_lost_ha']} ha of {d['forest_before_ha']} ha forest lost "
                     f"({d['loss_percent']}%), about {d['potential_co2_t']} t CO2 (assumed factor)")
    if facts.get("actions"):
        lines.append("**What to do:**\n" + "\n".join(f"- {x}" for x in facts["actions"]))
    lines.append("*Rule-based summary, no LLM. Verify on the ground.*")
    return "\n\n".join(lines)

detect, area, green = st.tabs(["🛰️ Find forest loss", "🔥 Area risks and action plan", "🌱 Why this is Green AI"])
with detect:
    name = st.sidebar.selectbox("AI model", ["mobilenet", "resnet50"],
        format_func={"mobilenet": "Light and efficient (MobileNet)", "resnet50": "Large (ResNet50)"}.get)
    if not os.path.exists(f"artifacts/{name}.pt"):
        st.error("Model weights missing. Run train.py first.")
    threshold = st.sidebar.slider("How sure the AI must be", 0.0, 0.95, 0.5, help="Higher means fewer but safer red tiles")
    factor = st.sidebar.number_input("CO2 stored per hectare (tonnes, assumed)", 50, 1000, 300)
    c1, c2 = st.columns(2)
    f1 = c1.file_uploader("Before image", ["png", "jpg", "jpeg"])
    f2 = c2.file_uploader("After image", ["png", "jpg", "jpeg"])
    demo = st.checkbox("Try it with a sample scene (simulated)", value=True)
    if demo:
        f1, f2 = "artifacts/demo_before.png", "artifacts/demo_after.png"
    if f1 and f2 and os.path.exists(f"artifacts/{name}.pt"):
        before, after = Image.open(f1).convert("RGB"), Image.open(f2).convert("RGB")
        if before.size != after.size or min(before.size) < TILE:
            st.error("Both images must be the same size, at least 64x64, and aligned."); st.stop()
        was, lost, classes = detect_loss(load(name), before, after, threshold)
        c1.image(before, caption="Before", use_container_width=True)
        c2.image(overlay(after, lost), caption="After (red = forest loss)", use_container_width=True)
        ha, total = lost.sum() * TILE_HA, was.sum() * TILE_HA
        pct = 100 * ha / total if total else 0
        if ha:
            st.error(f"Forest loss found: {pct:.1f}% of the detected forest. Red squares need checking on the ground.")
        elif total:
            st.success("No forest loss detected between these two images.")
        else:
            st.warning("No forest was recognised in the first image.")
        if total:
            gone = max(1, round(pct)) if ha else 0
            st.subheader("Your forest as 100 trees")
            st.markdown(f'<div style="font-size:1.5rem;line-height:1.6;max-width:36rem;word-break:break-all">'
                        f'{"🌳" * (100 - gone)}{"🪵" * gone}</div>', unsafe_allow_html=True)
            st.caption(f"{gone} of every 100 trees' worth of forest area is flagged as lost. Not a tree count.")
            e1, e2 = st.columns(2)
            e1.info(f"⚽ Lost area is about **{ha / 0.714:,.0f} football pitches**")
            e2.info(f"🚗 The assumed CO2 is about **{ha * factor / 4.6:,.0f} cars driven for a year**")
        with st.expander("🔍 Fade between before and after", expanded=True):
            mix = st.slider("Before ⟷ After", 0, 100, 50)
            st.image(Image.blend(before, after, mix / 100), width=420)
        m1, m2, m3 = st.columns(3)
        m1.metric("Forest before (ha)", f"{total:,.0f}")
        m2.metric("Forest lost (ha)", f"{ha:,.0f}", f"-{pct:.1f}%")
        m3.metric("Potential CO2 (t)", f"{ha * factor:,.0f}")
        became = pd.Series([CLASSES[i] for i in classes[lost]]).value_counts()
        if len(became):
            st.subheader("What the lost forest became"); st.bar_chart(became)
        facts = {"forest_before_ha": round(float(total)), "forest_lost_ha": round(float(ha)),
                 "loss_percent": round(float(pct), 1), "potential_co2_t": round(float(ha * factor)),
                 "new_land_cover_tiles": became.to_dict(), "simulated_demo": demo}
        st.session_state["facts"] = facts
        if st.button("Generate report"):
            report = write_report(facts)
            st.markdown(report)
            st.download_button("Download report", report, "forest_report.md")
with area:
    st.write("Enter a location, then press the button to check fire weather, forest health and recorded wildlife.")
    x, y = st.columns(2)
    lat = x.number_input("Latitude", -89.0, 89.0, 11.66, format="%.4f")
    lon = y.number_input("Longitude", -179.0, 179.0, 76.63, format="%.4f")
    if st.button("Analyse area"):
        st.session_state["place"] = (lat, lon)
    if "place" in st.session_state:
        lat, lon = st.session_state["place"]
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), size=1000, zoom=9)
        score, risks = 0, []
        try:
            wx = st.cache_data(ttl=3600)(insights.weather)(lat, lon)
            fire, risks = insights.fire_risk(wx), insights.health_risks(wx)
            score = int(fire.max())
            level = "High" if score >= 60 else "Moderate" if score >= 35 else "Low"
            st.subheader(f"Wildfire weather this week: {level} ({score}/100)")
            st.markdown(f'<div class="gauge"><b style="left:{min(score, 98)}%"></b></div>', unsafe_allow_html=True)
            st.bar_chart(fire.rename("fire score"))
            week = wx.tail(7)
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Max temperature", f"{week.temp.mean():.1f} °C")
            w2.metric("Humidity", f"{week.humidity.mean():.0f}%")
            w3.metric("Rain, 7 days", f"{week.rain.sum():.0f} mm")
            w4.metric("Wind", f"{week.wind.mean():.0f} km/h")
            st.subheader("Forest health risks from recent weather")
            for risk, fix in risks:
                st.warning(f"**{risk}**: {fix}")
            if not risks:
                st.info("No weather trigger. This does not rule out disease.")
        except Exception as e:
            st.error(f"Weather data unavailable: {e}")
        for label, kingdom in [("Animals", 1), ("Plants", 6)]:
            st.subheader(f"{label} recorded within about 25 km")
            try:
                table = st.cache_data(ttl=86400)(insights.species_table)(lat, lon, kingdom)
                st.dataframe(table, hide_index=True)
            except Exception as e:
                st.error(f"Species data unavailable: {e}")
        st.caption("GBIF counts are observation records, not numbers of individuals or population trends.")
        facts = st.session_state.get("facts", {})
        became = facts.get("new_land_cover_tiles", {})
        plan = insights.action_plan(facts.get("loss_percent", 0), became, score)
        st.subheader("Action plan")
        st.caption("Uses the latest result from the detection tab. Make sure it is the same area.")
        st.markdown("\n".join(f"- {p}" for p in plan))
        if st.button("Generate area report"):
            st.markdown(write_report({"latitude": lat, "longitude": lon, "fire_score": score,
                "health_risks": [r for r, _ in risks], "detection": facts, "actions": plan}))

with green:
    if os.path.exists("artifacts/metrics.json"):
        df = pd.DataFrame(json.load(open("artifacts/metrics.json"))).T
        small, big = df.loc["mobilenet"], df.loc["resnet50"]
        st.write("A smaller model does nearly the same job with far less storage and energy.")
        a, b, c = st.columns(3)
        a.metric("Accuracy of light model", f"{small.test_accuracy:.1%}",
                 f"{100*(small.test_accuracy-big.test_accuracy):.2f} points vs large")
        b.metric("Model size", f"{small.size_mb:.1f} MB", f"{big.size_mb/small.size_mb:.0f}x smaller", delta_color="off")
        c.metric("Training CO2", f"{small.train_kg_co2*1000:.2f} g",
                 f"{100*(1-small.train_kg_co2/big.train_kg_co2):.0f}% less", delta_color="off")
        for col, key, title in zip(st.columns(3), ["test_accuracy", "size_mb", "train_kg_co2"],
                                   ["Accuracy", "Size (MB)", "Training CO2 (kg)"]):
            col.subheader(title); col.bar_chart(df[key])
        with st.expander("All measurements"):
            st.dataframe(df)
