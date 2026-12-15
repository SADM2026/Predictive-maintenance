# Railway Point Machine Predictive Maintenance

Streamlit app using the supplied Random Forest Regressor.

## Files
- app.py: Streamlit user interface and inspection-area screening
- random_forest_regressor.sav: trained preprocessing + regression pipeline
- requirements.txt: dependencies

## Component inspection suggestions
The source dataset has an overall Maintenance_Required label, but no component-level failure labels. Component/area suggestions in the app are therefore transparent rule-based screening indications based on input values, not trained component-failure predictions.

## Deployment
Upload all four files to the same GitHub repository folder and deploy app.py using Streamlit Community Cloud.
