import streamlit as st
import pandas as pd
import joblib

## Page setup
st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦", layout="centered")

## Load the trained model and its column order
@st.cache_resource

def load_model():
    return joblib.load("model.pkl"), joblib.load("model_columns.pkl")

model, model_columns = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

## --- Centered header ---
st.markdown("<h1 style='text-align:center;'>🏦 Term Deposit Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Estimate how likely a client is to "
            "subscribe to a term deposit after a marketing call.</p>", unsafe_allow_html=True)
st.info("👉 Fill in the client's details below, then click Predict to see how likely they are to subscribe.")
with st.expander("ℹ️ How to use this app"):
    st.write("1. Enter the client's profile using the dropdowns and sliders.\n"
             "2. Click **Predict**.\n"
             "3. The app shows the subscription probability and a recommended priority.")
st.divider()

## --- Sidebar ---
with st.sidebar:
    st.header("About")
    st.write("Powered by a tuned Random Forest model trained on a Portuguese bank's "
             "marketing campaign data.")
    st.metric("Model recall", "64%")
    st.caption("Catches about 64% of real subscribers.")
    st.write("💡 Use it to decide which clients the call centre should prioritise.")

## --- Inputs in two columns ---
st.subheader("👤 Client profile")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 95, 40)
    job = st.selectbox("Job", ['admin.','blue-collar','entrepreneur','housemaid','management',
                               'retired','self-employed','services','student','technician',
                               'unemployed','unknown'])
    marital = st.selectbox("Marital status", ['divorced','married','single','unknown'])
    education = st.selectbox("Education", ['basic.4y','basic.6y','basic.9y','high.school',
                                           'illiterate','professional.course',
                                           'university.degree','unknown'])
    default = st.selectbox("Credit in default?", ['no','unknown','yes'])
    housing = st.selectbox("Housing loan?", ['no','unknown','yes'])
with col2:
    loan = st.selectbox("Personal loan?", ['no','unknown','yes'])
    contact = st.selectbox("Contact type", ['cellular','telephone'])
    month = st.selectbox("Last contact month", ['mar','apr','may','jun','jul','aug',
                                                'sep','oct','nov','dec'])
    day_of_week = st.selectbox("Last contact day", ['mon','tue','wed','thu','fri'])
    poutcome = st.selectbox("Previous campaign outcome", ['failure','nonexistent','success'])
    was_contacted_before = st.selectbox("Contacted in a previous campaign?", ['No','Yes'])

## --- Advanced inputs tucked away ---
with st.expander("⚙️ Advanced: campaign & economic indicators"):
    campaign = st.slider("Contacts during this campaign", 1, 50, 2)
    previous = st.slider("Contacts before this campaign", 0, 7, 0)
    emp_var_rate = st.number_input("Employment variation rate", value=1.1, step=0.1,
    help="Whether national employment is rising or falling (economic indicator).")
    cons_price_idx = st.number_input("Consumer price index", value=93.9, step=0.1,
    help="A measure of general price levels / inflation.")
    cons_conf_idx = st.number_input("Consumer confidence index", value=-36.4, step=0.1,
    help="How optimistic people feel about the economy (more negative = more pessimistic).")
    euribor3m = st.number_input("Euribor 3-month rate", value=4.8, step=0.1,
    help="A European interest rate — affects how attractive saving is.")
    nr_employed = st.number_input("Number employed", value=5191.0, step=10.0,
    help="Number of people employed nationally, in thousands.")

st.divider()

## --- Predict ---
st.markdown("""
<style>
    div.stButton > button[kind="secondary"] {
        background-color: #1E88E5;
        color: white;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

if st.button("🔮  Predict", type="secondary", use_container_width=True):
    raw = {
        'age': age, 'campaign': campaign,
        'pdays': 0 if was_contacted_before == 'No' else 6,
        'previous': previous,
        'emp.var.rate': emp_var_rate, 'cons.price.idx': cons_price_idx,
        'cons.conf.idx': cons_conf_idx, 'euribor3m': euribor3m, 'nr.employed': nr_employed,
        'was_contacted_before': 0 if was_contacted_before == 'No' else 1,
        'job': job, 'marital': marital, 'education': education,
        'default': default, 'housing': housing, 'loan': loan,
        'contact': contact, 'month': month, 'day_of_week': day_of_week,
        'poutcome': poutcome
    }
    row = pd.get_dummies(pd.DataFrame([raw])).reindex(columns=model_columns, fill_value=0)

    pred = model.predict(row)[0]
    prob = float(model.predict_proba(row)[0][1])

    st.divider()
    st.subheader("📊 Result")

    st.divider()
    csv = pd.DataFrame([raw]).to_csv(index=False)
    st.download_button(
        label="⬇️ Download this prediction",
        data=csv,
        file_name="prediction.csv",
        mime="text/csv",
        use_container_width=True,
        type="primary"      # this line makes it a filled accent-colour button
    )

    if pred == 1:
        st.success("✅ **Likely to Subscribe**")
    else:
        st.warning("❌ **Not Likely to Subscribe**")

    st.metric("Subscription probability", f"{prob:.1%}")
    st.progress(prob)
    st.session_state.history.append({
        "Age": age, "Job": job, "Month": month,
        "Probability": f"{prob:.0%}",
        "Prediction": "Subscribe" if pred == 1 else "No"
    })
    col_a, col_b = st.columns(2)
    col_a.caption("0%")
    col_b.markdown("<div style='text-align:right;'>100%</div>", unsafe_allow_html=True)

    if prob >= 0.5:
        st.write("📞 **High priority** — call this client first.")
    elif prob >= 0.25:
        st.write("📋 **Medium priority** — contact if time allows.")
    else:
        st.write("⏳ **Low priority** — focus on more promising clients first.")

    st.write("**Your selection:**")
    st.dataframe(pd.DataFrame([raw]).T.rename(columns={0: "Value"}))

else:
    st.info("Fill in the client profile above, then click Predict.")

def clear_history():
    st.session_state.history = []

if st.session_state.history:
    st.divider()
    st.subheader("🕓 Prediction history")
    st.dataframe(pd.DataFrame(st.session_state.history))
    st.button("Clear history", on_click=clear_history)