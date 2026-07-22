import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Load all saved artifacts ----------
@st.cache_resource
def load_artifacts():
    with open('models/catboost_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('models/tfidf_matrix.pkl', 'rb') as f:
        tfidf_matrix = pickle.load(f)
    actions_df = pd.read_csv('data/actions_catalog.csv')
    interaction_data = pd.read_csv('data/interaction_data.csv')
    return model, scaler, le, tfidf, tfidf_matrix, actions_df, interaction_data


model, scaler, le, tfidf, tfidf_matrix, actions_df, interaction_data = load_artifacts()

interaction_matrix = interaction_data.pivot_table(
    index='Machine_Type', columns='Failure Type', values='Usage_Count', fill_value=0
)


# ---------- Recommendation functions ----------
def content_based_recommend(query_failure_type, top_n=5):
    idx = actions_df[actions_df['Failure Type'] == query_failure_type].index[0]
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    temp = actions_df.copy()
    temp['Content_Score'] = sim_scores
    return temp.sort_values(by='Content_Score', ascending=False).head(top_n)


def collaborative_recommend(machine_type, top_n=5):
    if machine_type not in interaction_matrix.index:
        return pd.DataFrame(columns=['Failure Type', 'Collab_Score'])
    scores = interaction_matrix.loc[machine_type]
    top = scores.sort_values(ascending=False).head(top_n)
    recs = actions_df[actions_df['Failure Type'].isin(top.index)].copy()
    recs['Collab_Score'] = recs['Failure Type'].map(top)
    return recs


def hybrid_recommend(predicted_failure_type, machine_type, top_n=3, cw=0.5, kw=0.5):
    content_recs = content_based_recommend(predicted_failure_type)[['Failure Type', 'Content_Score']]
    collab_recs = collaborative_recommend(machine_type)
    if not collab_recs.empty:
        collab_recs = collab_recs[['Failure Type', 'Collab_Score']]
    else:
        collab_recs = pd.DataFrame(columns=['Failure Type', 'Collab_Score'])

    merged = pd.merge(content_recs, collab_recs, on='Failure Type', how='left')
    merged['Collab_Score'] = merged['Collab_Score'].fillna(0)

    if merged['Content_Score'].max() > 0:
        merged['Content_Score'] /= merged['Content_Score'].max()
    if merged['Collab_Score'].max() > 0:
        merged['Collab_Score'] /= merged['Collab_Score'].max()

    merged['Hybrid_Score'] = cw * merged['Content_Score'] + kw * merged['Collab_Score']

    final = pd.merge(merged, actions_df, on='Failure Type')
    return final.sort_values(by='Hybrid_Score', ascending=False).head(top_n)


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Predictive Maintenance Intelligence System", layout="centered")
st.title("Predictive Maintenance Intelligence System")
st.write("Enter machine sensor readings to predict failure risk and get maintenance recommendations.")

st.header("Machine Sensor Input")
machine_type = st.selectbox("Machine Quality Type", ['L', 'M', 'H'])
air_temp = st.number_input("Air Temperature [K]", value=300.0)
process_temp = st.number_input("Process Temperature [K]", value=310.0)
rpm = st.number_input("Rotational Speed [rpm]", value=1500)
torque = st.number_input("Torque [Nm]", value=40.0)
tool_wear = st.number_input("Tool Wear [min]", value=100)

if st.button("Predict & Recommend"):
    # Feature engineering (must match training exactly — see notebook 02)
    power = (torque * rpm * 2 * np.pi) / 60
    temp_diff = process_temp - air_temp
    wear_torque_ratio = tool_wear * torque
    type_encoded = le.transform([machine_type])[0]

    input_df = pd.DataFrame([{
        'Type': type_encoded,
        'Rotational speed [rpm]': rpm,
        'Torque [Nm]': torque,
        'Tool wear [min]': tool_wear,
        'Power': power,
        'Temp_diff': temp_diff,
        'Wear_Torque_ratio': wear_torque_ratio
    }])

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.header("Prediction Result")
    if prediction == 1:
        st.error(f"Failure Predicted — Confidence: {probability:.2%}")

        # Simple rule-based failure-type guess for demo purposes
        # (the trained classifier predicts binary failure only; see README Future Scope
        # for multi-class failure-type prediction as an extension)
        guess_map = {
            'Wear_Torque_ratio': 'TWF',
            'Temp_diff': 'HDF',
            'Power': 'PWF'
        }
        scores = {'Wear_Torque_ratio': wear_torque_ratio, 'Temp_diff': -temp_diff, 'Power': power}
        likely_failure_type = guess_map[max(scores, key=scores.get)]

        st.subheader("Recommended Maintenance Actions")
        recs = hybrid_recommend(likely_failure_type, machine_type)
        st.table(recs[['Action', 'Spare Part', 'Hybrid_Score']])
    else:
        st.success(f"No Failure Predicted — Confidence: {(1 - probability):.2%}")
        st.write("Routine monitoring recommended. No maintenance action required at this time.")
