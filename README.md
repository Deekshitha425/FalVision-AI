1.Done when, step by step
Step Done when
1. Run locally A fresh setup works by following your written notes
2. Question bank 50 questions with SQL and expected result, checked by the mentor
3. Accuracy score One command prints pass or fail per question and a total
4. Semantic layer Score rises and no passing question starts failing
5. Question path At least 45 of 50 correct; unclear questions get a clarifying question
6. Show the working Every answer shows SQL, filters and data date
7. Dashboards A saved tile reloads with fresh results
8. Handover Tests pass; the mentor runs it from the README without help

2. What exists today
Area Current state
Backend FastAPI and PostgreSQL; DuckDB runs the queries
Screen Next.js 16, React 19, Recharts and ECharts
Query path Semantic layer, then rules, then the AI model
Known gaps Term meanings are written in code; only Sales and Finance covered; two tests reported failing

3. The data
Files under uploads/csv in the project.
File Columns
SalesTransaction.csv customer_id, billing_date, MaterialNumber, MaterialDescription, MaterialGroupDescription, ProductLine, Brand, Category, Colour, ColourType, net_sales_value, net_sales_qty, UnitofWeight, GEWEI, ActualInvoicedQuantity, SalesUnit_VRKME
CustomerMaster.csv BU, customer_id, customer_name, city, State, Zone, Territory, creation_date
CustomerSale.csv customer_id, sales_month, monthly_net_sales, monthly_net_qty, monthly_return_ratio

4. The question bank file
One entry per question, kept in the repo. Field names are fixed.
Field Type Rule
id string Stable, such as Q001
question string Exactly as a business user would type it
sql string Your reference query
expected array Rows the query returns on the masked data
order_matters boolean True for rankings
tolerance number Allowed difference for amounts, default 0.5%
follows string or null Id of the previous question, for follow-ups

5. Calls your scoring script uses
These exist in the current code.
Call Send What you read back
POST on the query route question, domain_id, session_id, show_trace, max_rows sql_executed,
POST on the query route question, domain_id, session_id, show_trace, max_rows sql_executed, result, confidence, planner_used, warnings
GET /trace/ Trace id How the answer was built
POST /feedback A rating of an answer Stored for later reviw

6. Rules your code must follow
Generated SQL is read-only: SELECT only, checked before it runs.
Every query has a row limit and a time limit.
Row-level access rules apply to generated SQL as they do to dashboards.
A number on screen comes from the database, never from the model's text.
A wrong answer that looks confident counts as worse than "I am not sure".







# फल Vision AI 🌿

> **AI-Powered Fruit Quality Detection for Smarter Farming**

A production-quality AgriTech web application built with TensorFlow and Streamlit that classifies fruit quality in real-time using MobileNetV2 transfer learning.

---

## 📸 Features

| Feature | Description |
|---|---|
| 🔬 Deep Learning | MobileNetV2 backbone, 2-phase transfer learning |
| ⚡ Real-Time | Sub-100ms inference per image |
| 📊 Analytics | Session-level prediction history & distribution charts |
| 💡 AI Insights | Dynamic quality-based recommendations |
| 🍎 Fruit Info | Nutrition, storage & handling per detected fruit |
| 🎨 Premium UI | Glassmorphism cards, animated progress bars, green AgriTech theme |

---

## 🏗️ Project Structure

```
FalVisionAI/
├── app.py                  # Main Streamlit application
├── style.css               # Complete custom CSS design system
├── requirements.txt
├── README.md
├── model/
│   └── falvision_model.keras   # Trained MobileNetV2 model
├── utils/
│   ├── __init__.py
│   ├── predictor.py        # Model loading & inference pipeline
│   ├── analytics.py        # Session-state analytics
│   └── fruit_info.py       # Fruit data & AI insight generation
└── assets/                 # Static assets (optional icons/banners)
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Architecture | MobileNetV2 (ImageNet pretrained) |
| Head | GAP → BatchNorm → Dropout(0.3) → Dense(3, softmax) |
| Total Layers | 158 |
| Input Shape | (224, 224, 3) — float32 normalised to [0, 1] |
| Output Classes | 3 |
| Training | 2-phase transfer learning |

### Class Labels (alphabetical / index order)

| Index | Raw Class | Display Label |
|---|---|---|
| 0 | `bad_quality` | ❌ Bad Quality |
| 1 | `good_quality` | ✅ Good Quality |
| 2 | `mixed_quality` | ⚠️ Mixed Quality |

---

## 🚀 Local Setup

```bash
# 1. Clone / download the project
cd FalVisionAI

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---



---

*Built with 💚 for AgriTech Innovation · Powered by TensorFlow & Streamlit*
