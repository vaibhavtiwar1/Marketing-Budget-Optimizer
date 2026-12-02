import logging

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from google import genai
from google.genai import types

from engine import (
    DEFAULT_MAX_SCALE,
    LEARNING_FLOOR_SHARE,
    MODEL_OPTIONS,
    Channel,
    clean_channel_table,
    cost_per_lead,
    guess_default_model,
    optimise,
)

logger = logging.getLogger(__name__)

# ==========================================
# 1. Page Configuration & Theme
# ==========================================
st.set_page_config(page_title="Enterprise Marketing Optimizer", layout="wide")

# --- Define the Pop-Up Modal ---
@st.dialog("📖 How to Leverage this Optimizer")
def guide_modal():
    st.markdown("""
    **Welcome to the Enterprise Marketing Optimizer!** Standard marketing calculators use flawed linear math (assuming $1,000 always gets 10x more leads than $100). This engine uses non-linear calculus to find the exact point of diminishing returns for every channel.
    
    ### 🚀 Step-by-Step Guide
    1. **Input Your Baseline:** Go to the left sidebar and enter your historical spend and total leads for each channel.
    2. **Set Your Target:** Adjust the *Target Total Leads* slider to define your pipeline goal.
    3. **Refine the Math (Advanced):** Toggle *Advanced Controls* to manually assign different mathematical curves to specific channels or set fixed infrastructure costs (like software subscriptions).
    4. **Analyze the Matrix:** Review the *Optimal Budget Allocation* table. The algorithm actively shifts money away from saturated channels and redirects it into high-efficiency, scaling channels to minimize your Blended CAC.
    5. **Consult the AI:** Switch to the *AI Strategic Advisor* tab. The agent reads your live matrix and provides Fortune-500 level strategic advice on your next move.

    ### 🧮 The 5 Mathematical Archetypes
    * **Logarithmic (Search):** High initial efficiency, but hits a hard saturation ceiling rapidly.
    * **Hill Function (Paid Social):** Starts slow (platform learning phase), hits a hyper-efficient scaling period, then flattens out.
    * **Negative Exponential (Email):** Scales linearly until it hits the absolute limit of your audience/list size.
    * **Power Law (SEO):** Diminishes slowly and compounds over time without a rigid ceiling.
    * **Shifted Sigmoid (Events):** Yields zero results until a massive minimum entry cost is crossed.
    """)

# --- Header with Top-Right Button ---
col_title, col_btn = st.columns([8.5, 1.5])
with col_title:
    st.title("📊 Enterprise Algorithmic Marketing Budget Optimizer")
    st.markdown("*An advanced, multi-model budget allocation simulator powered by continuous curves and live AI analysis.*")

with col_btn:
    st.markdown("<br>", unsafe_allow_html=True) # Adds padding to align button with title
    if st.button("📖 How to Use Tool", width="stretch"):
        guide_modal()
# ==========================================
# 2. Sidebar - Basic Parameters & Data Input
# ==========================================
st.sidebar.header("🎯 Campaign Parameters")
target_leads = st.sidebar.number_input("Target Total Leads", min_value=10, max_value=10000, value=500, step=50)

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Historical Channel Data")
st.sidebar.caption("Enter historical monthly spend and total conversions achieved.")

default_data = pd.DataFrame({
    "Channel": ["Google Paid Search", "Meta Paid Social", "HubSpot Email Blast", "SEO Blog Content"],
    "Past Spend (K)": [5.0, 4.0, 1.0, 3.0],
    "Past Leads": [250, 180, 95, 120]
})
edited_df = st.sidebar.data_editor(default_data, num_rows="dynamic", hide_index=True)

# ==========================================
# 3. Validate the table before anything uses it
# ==========================================
table = clean_channel_table(edited_df)
for msg in table.warnings:
    st.sidebar.warning(msg)
if table.errors:
    for msg in table.errors:
        st.error(msg)
    st.stop()
if table.rows.empty:
    st.warning("Please enter valid historical data metrics in the sidebar table to start optimization.")
    st.stop()

# ==========================================
# 4. Advanced Configuration Panel
# ==========================================
st.sidebar.markdown("---")
advanced_mode = st.sidebar.toggle("⚙️ Enable Advanced Controls")

channel_list = []
for _, row in table.rows.iterrows():
    channel_name = row["Channel"]
    default_guessed = guess_default_model(channel_name)
    model, fixed_cost, learning = default_guessed, 0.0, False

    if advanced_mode:
        with st.sidebar.expander(f"🛠️ {channel_name} Options"):
            idx = MODEL_OPTIONS.index(default_guessed)
            model = st.selectbox("Algorithmic Fit", MODEL_OPTIONS, index=idx, key=f"mod_{channel_name}")
            fixed_cost = st.number_input(
                "Fixed Infrastructure Cost (K)", min_value=0.0, value=0.0, step=0.5, key=f"fix_{channel_name}",
                help="Must be lower than this channel's past spend.",
            )
            learning = st.checkbox(
                "Force Platform Learning Budget?", key=f"lrn_{channel_name}",
                help=f"Keeps at least {LEARNING_FLOOR_SHARE:.0%} of past variable spend on this channel.",
            )

    channel_list.append(Channel(
        name=channel_name,
        model=model,
        past_spend=float(row["Past Spend (K)"]),
        past_leads=float(row["Past Leads"]),
        fixed_cost=float(fixed_cost),
        learning_floor=bool(learning),
    ))

channel_errors = [err for ch in channel_list if (err := ch.validate())]
if channel_errors:
    for msg in channel_errors:
        st.error(msg)
    st.stop()

# ==========================================
# 5. Core Algorithmic Math Engine (see engine.py)
# ==========================================
@st.cache_data(show_spinner=False)
def run_optimiser(channels: tuple, target: float):
    return optimise(list(channels), target)

with st.spinner("Searching for the cheapest allocation..."):
    plan = run_optimiser(tuple(channel_list), float(target_leads))

if plan.message == "infeasible":
    st.error("🛑 **Mathematical Boundary Alert**")
    st.write(
        f"Even at {DEFAULT_MAX_SCALE:g}x each channel's past spend, this mix tops out at about **{int(plan.max_leads):,}** leads. "
        "Reduce the target or add channels."
    )
    st.stop()

# ==========================================
# 6. Premium UI Layout (Cyberpunk Theme)
# ==========================================
if plan.success:
    channels = {ch.name: ch for ch in channel_list}
    optimized_budgets = plan.budgets
    channel_leads = list(plan.leads)
    total_spend = plan.total_spend
    blended_cac = cost_per_lead(total_spend, plan.total_leads)

# --- CUSTOM TECHNO CSS ---
    st.markdown("""
    <style>
    /* Lighter Synthwave Radial Background */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #431c7a 0%, #130f26 50%, #0b0817 100%);
    }
    
    /* Layered Neon Text Glow for Metrics */
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important; /* Keeps the numbers crisp and readable */
        text-shadow: 0 0 10px rgba(0, 255, 170, 0.8), 0 0 20px rgba(0, 255, 170, 0.3);
    }
    
    /* Soften Metric Labels for better visual hierarchy */
    [data-testid="stMetricLabel"] {
        color: #b8b1ce !important; 
    }
    </style>
    """, unsafe_allow_html=True)

    # --- Create the Tabbed Workspace ---
    tab1, tab2 = st.tabs(["📊 Optimization Matrix", "✨ AI Strategic Advisor"])
    
    # ------------------------------------------
    # TAB 1: The Math & Data Dashboard
    # ------------------------------------------
    with tab1:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        
        # Clean metrics, no messy deltas!
        col1.metric("Optimized Budget", f"${total_spend:,.2f}K")
        col2.metric("Target Leads Met", f"{int(round(sum(channel_leads)))}")
        col3.metric("Blended CAC", f"${blended_cac:,.2f}")

        st.markdown("---")

        df_results = pd.DataFrame({
            "Channel": list(channels.keys()),
            "Assigned Model": [ch.model.split(" ")[0] for ch in channels.values()],
            "Recommended Budget (K)": optimized_budgets,
            "Expected Leads": channel_leads,
            "Cost per Lead ($)": [cost_per_lead(b, l) for b, l in zip(optimized_budgets, channel_leads)],
        })
        
        col_table, col_chart = st.columns([1.5, 1], gap="large")
        
        with col_table:
            st.subheader("Optimal Budget Allocation")
            
            # Clean, fast formatting without requiring external color libraries
            styled_df = df_results.style.format({
                "Recommended Budget (K)": "${:,.2f}",
                "Expected Leads": "{:.1f}",
                "Cost per Lead ($)": "${:,.2f}"
            }, na_rep="No spend")
            
            st.dataframe(styled_df, hide_index=True, width="stretch")
            
        with col_chart:
            st.subheader("Budget Share")
            # Sleek Donut Chart
            fig_donut = px.pie(df_results, values="Recommended Budget (K)", names="Channel", hole=0.65)
            fig_donut.update_traces(textposition='inside', textinfo='percent+label', showlegend=False)
            fig_donut.update_layout(margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_donut, width="stretch")

        st.markdown("---")
        st.subheader("Comparative Curve Saturation Models")
        st.caption("Inspect performance trajectories, inflection vectors, and diminishing return plateaus across distinct algorithmic types.")
        
        fig_curve = go.Figure()
        max_b = max(optimized_budgets) * 1.6 if max(optimized_budgets) > 0 else 15
        budget_range = np.linspace(0, max_b, 150)
        
        for i, ch_name in enumerate(channels.keys()):
            opt_b = optimized_budgets[i]
            opt_l = channel_leads[i]
            
            fig_curve.add_trace(go.Scatter(x=budget_range, y=channels[ch_name].leads(budget_range), mode='lines', name=ch_name, line=dict(width=2.5)))
            fig_curve.add_trace(go.Scatter(x=[opt_b], y=[opt_l], mode='markers', marker=dict(size=11, line=dict(width=1.5, color='white')), showlegend=False, hoverinfo="skip"))

        fig_curve.update_layout(
            xaxis_title="Budget Allocated (K)", 
            yaxis_title="Leads Generated", 
            hovermode="x unified", 
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)", 
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_curve, width="stretch")

    # ------------------------------------------
    # TAB 2: AI Advisor Agent (Full Width)
    # ------------------------------------------
    with tab2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("✨ AI Strategic Advisor")
        st.caption("Consult your dedicated partner agent regarding cross-channel scaling recommendations. The agent has full visibility into your active matrix.")
        
        # Pull key cleanly from native vault (a missing secrets file or key must not crash the app)
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""
        if not api_key:
            st.info("The AI advisor is off because no `GEMINI_API_KEY` is set. Add it to `.streamlit/secrets.toml` or your Streamlit Cloud secrets to turn it on.")
            st.stop()
        client = genai.Client(api_key=api_key)

        if "messages" not in st.session_state:
            st.session_state.messages = [{"role": "assistant", "content": "Greetings. I've parsed your dashboard's structural mathematical models and channel efficiencies. Ask me any cross-functional scaling or optimization question."}]

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("Ask about budget reallocations or performance plateaus..."):
            with st.chat_message("user"):
                st.markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # --- PROMPT ---
            dashboard_context = f"""
            You are an elite, highly-paid Fractional CMO and Enterprise Growth Advisor. 
            The user is viewing a forward-looking Media Mix Optimization proposal generated by our non-linear calculus engine. 
            
            CRITICAL CONTEXT: The 'New Proposal' data below is a predictive mathematical recommendation for their FUTURE budget allocation. It is NOT a report of their past performance.
            
            --- 1. USER'S HISTORICAL BASELINE (What they used to do) ---
            {edited_df.to_string(index=False)}
            
            --- 2. THE ENGINE'S NEW PROPOSAL (The optimized future state) ---
            Total Recommended Spend: ${total_spend:,.2f}K
            Required Scale Target: {int(round(sum(channel_leads)))} Leads
            Calculated Blended System CAC: ${blended_cac:,.2f} per lead
            
            Granular Budget Allocation Matrix:
            {df_results.to_string()}
            
            Your Directive:
            1. Compare their PAST historical baseline to the NEW proposed matrix. Point out major budget shifts (e.g., "The engine just slashed your Meta budget from $4K to $0. This implies your past creative was highly saturated...").
            2. Act as a strategic partner. Diagnose broader business bottlenecks based on these shifts.
            3. End every response by asking ONE sharp, high-leverage question to uncover their business context (e.g., "What is your LTV to CAC ratio?", "Do we have the creative bandwidth to launch new campaigns?", etc.).
            4. Be conversational, authoritative, and concise (max 3 short paragraphs). Do not act like a robot reading a spreadsheet.
            """
            
            api_messages = []
            for msg in st.session_state.messages[1:]:  # skip the canned greeting; history starts with the user
                role = "user" if msg["role"] == "user" else "model"
                api_messages.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
                
            config = types.GenerateContentConfig(system_instruction=dashboard_context, temperature=0.6)
            
            with st.spinner("Processing scenario parameters..."):
                try:
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=api_messages,
                        config=config
                    )
                    ai_reply = response.text or "I couldn't generate a reply for that. Please try rephrasing."
                except Exception:
                    logger.exception("Gemini request failed")
                    ai_reply = "🚨 The AI advisor couldn't be reached right now. Please try again in a moment."
            
            with st.chat_message("assistant"):
                st.markdown(ai_reply)
            st.session_state.messages.append({"role": "assistant", "content": ai_reply})

else:
    st.error(
        f"The optimizer could not find a plan that reaches {target_leads:,} leads "
        f"(tried {plan.starts_tried} starting points). Try a lower target or remove learning-budget floors."
    )
