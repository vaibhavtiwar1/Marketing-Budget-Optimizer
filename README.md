# 📊 Enterprise Algorithmic Media Mix Budget Optimizer

> An advanced, multi-model budget allocation simulator powered by non-linear calculus and live AI strategic analysis.

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-8E75B2?style=for-the-badge&logo=googlebard&logoColor=white)

---

## 🧠 About The Project

Most marketing calculators use static, linear projections (e.g., *"If $100 gets 10 leads, then $10,000 gets 1,000 leads"*). In the real world, this logic fails due to channel saturation, audience fatigue, and platform learning phases.

This application solves that problem by applying continuous-curve calculus to marketing budget allocation. Using the `scipy.optimize` SLSQP algorithm, it calculates the exact mathematical point of diminishing returns for every channel in a marketing mix, automatically shifting budget to minimize Blended CAC. 

It also features a live **AI Strategic Advisor** (powered by Gemini 2.5 Flash) that actively reads the generated optimization matrix to provide context-aware, Fortune-500 level scaling advice.

### ✨ Key Features
* **Non-Linear Optimization Engine:** Automatically minimizes Blended CAC by reallocating budget based on historical performance boundaries.
* **Intelligent Curve Assignment:** Auto-detects channel types (e.g., "Search", "Social", "Email") and assigns the correct mathematical saturation model.
* **Interactive AI Copilot:** A built-in Google Gemini agent that reads the live Pandas DataFrame to offer data-driven strategy.
* **Dynamic Visualizations:** Sleek, borderless Plotly donut charts and interactive line graphs tracking marginal return drop-offs.
* **Premium Cyberpunk UI:** Custom Synthwave CSS styling, frosted glass pop-ups, and neon typography for a polished SaaS feel.

---

## 🧮 The 5 Mathematical Archetypes

The engine supports five distinct continuous-curve models, allowing it to mimic real-world consumer behavior across different mediums:

1. **Logarithmic (Search / Retargeting):** High initial intent means the first dollar is highly efficient, but it hits a hard saturation ceiling rapidly as search volume exhausts.
2. **Hill Function / S-Curve (Paid Social):** Starts slow during the algorithm's "learning phase", hits a hyper-efficient scaling period, and eventually flattens due to creative fatigue.
3. **Negative Exponential (Email / SMS):** Scales linearly out of the gate until it hits the absolute limit of your existing database/audience size.
4. **Power Law (SEO / Content):** Diminishes very slowly and compounds over time without a rigid ceiling.
5. **Shifted Sigmoid (Events / PR):** Yields zero results until a massive minimum entry cost (e.g., a trade show sponsorship) is crossed.

Each curve is scaled to the channel's own past spend, so the plan is the same whether spend is entered in K, pounds or millions. The curve shape constants are assumptions and live at the top of `engine.py`.

---

## 🛠️ Run locally

```bash
pip install -r requirements-dev.txt
streamlit run app.py          # add GEMINI_API_KEY to .streamlit/secrets.toml to enable the AI advisor
pytest                        # engine + headless app tests
```

---
https://vaibhavtiwar1-marketing-budget-optimizer-app-srt8k5.streamlit.app/
