import pandas as pd
import streamlit as st

st.set_page_config(page_title="Which model should the bank deploy?", layout="wide")
st.title("Which model should the bank deploy?")
st.caption("Business First ML  |  Credit default case  |  Results on 6,000 test customers the models never saw")

scores = pd.read_csv("scores.csv")
model_names = [c for c in scores.columns if c not in ("actual_default", "gender")]

# ---- The settings a user can change
st.sidebar.header("Your settings")
model = st.sidebar.selectbox("Model", model_names, index=model_names.index("5. XGBoost") if "5. XGBoost" in model_names else 0)
cutoff = st.sidebar.slider("Cutoff: flag a customer at or above this risk", 0.05, 0.95, 0.50, 0.05)
cost_missed = st.sidebar.slider("Cost of one missed defaulter (units)", 1, 20, 5)
cost_false = st.sidebar.slider("Cost of one false alarm (units)", 1, 20, 1)

# ---- Model results at this cutoff
risk = scores[model]
flagged = risk >= cutoff
defaulter = scores["actual_default"] == 1
caught = int((flagged & defaulter).sum())
missed = int((~flagged & defaulter).sum())
false_alarms = int((flagged & ~defaulter).sum())
precision = caught / max(caught + false_alarms, 1)
recall = caught / max(caught + missed, 1)
f1 = 2 * precision * recall / max(precision + recall, 1e-9)

st.subheader("Model results")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Recall: defaulters caught", f"{recall:.0%}")
c2.metric("Precision: flags that were right", f"{precision:.0%}")
c3.metric("F1 score", f"{f1:.2f}")
c4.metric("Customers flagged", f"{int(flagged.sum()):,}")

# ---- Business outcome at this cutoff
total_cost = cost_missed * missed + cost_false * false_alarms
st.subheader("Business outcome")
b1, b2, b3 = st.columns(3)
b1.metric("Defaulters missed", f"{missed:,}")
b2.metric("Good customers wrongly flagged", f"{false_alarms:,}")
b3.metric("Total cost of mistakes (units)", f"{total_cost:,}")

# ---- Which cutoff is cheapest for this model?
cutoffs = [round(0.05 * i, 2) for i in range(1, 20)]
costs = []
for c in cutoffs:
    f = risk >= c
    costs.append(cost_missed * int((~f & defaulter).sum()) + cost_false * int((f & ~defaulter).sum()))
best = cutoffs[costs.index(min(costs))]
st.subheader("Total cost at every cutoff")
st.line_chart(pd.DataFrame({"Total cost": costs}, index=cutoffs))
st.write(f"For this model and these costs, the cheapest cutoff is **{best:.0%}**, with a total cost of **{min(costs):,} units**.")

# ---- Fairness view
st.subheader("Fairness check: share of each group flagged")
fair = pd.DataFrame({
    "Share flagged": scores.assign(flagged=flagged).groupby("gender")["flagged"].mean(),
    "Actual default rate": scores.groupby("gender")["actual_default"].mean(),
}).round(3)
st.dataframe(fair)
