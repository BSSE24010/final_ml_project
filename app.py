import pandas as pd
import streamlit as st
from src.predict_pipeline import load_bundle, predict_one

st.set_page_config(page_title='Loan Approval Predictor', page_icon='🏦')
st.title('🏦 Loan Approval Predictor')
st.write('Change the applicant details in the sidebar, then click **Predict**.')

_, meta = load_bundle()

# Readable names and choices for the 0/1 columns
LABELS = {
    'Gender': {0: 'Female', 1: 'Male'},
    'Married': {0: 'No', 1: 'Yes'},
    'Education': {0: 'Not Graduate', 1: 'Graduate'},
    'Self_Employed': {0: 'No', 1: 'Yes'},
    'Credit_History': {0: 'Bad (0)', 1: 'Good (1)'},
    'Property_Area_Semiurban': {0: 'No', 1: 'Yes'},
    'Property_Area_Urban': {0: 'No', 1: 'Yes'},
}

st.sidebar.header('Applicant details')
values = {}
for name in meta['feature_names']:
    low, high, middle = meta['feature_ranges'][name]
    if low == 0 and high == 1:
        options = [0, 1]
        labels = LABELS.get(name, {0: 'No', 1: 'Yes'})
        values[name] = st.sidebar.selectbox(
            name, options, index=int(middle), format_func=lambda v, l=labels: l[v]
        )
    elif name == 'Dependents':
        values[name] = st.sidebar.slider(name, int(low), int(high), int(middle))
    else:
        values[name] = st.sidebar.slider(name, low, high, middle)

if st.button('Predict', type='primary'):
    result = predict_one(values)
    if result['prediction'] == 'Approved':
        st.success(f"Prediction: **{result['prediction']}**")
    else:
        st.error(f"Prediction: **{result['prediction']}**")
    st.metric('Confidence', f"{result['confidence'] * 100:.1f}%")
    st.bar_chart(pd.Series(result['probabilities'], name='Probability'))

st.caption(f"Random Forest with scaling | Test accuracy: {meta['accuracy']:.1%}")
