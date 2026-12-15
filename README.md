# Railway Point Machine Predictive Maintenance

## Model
Random Forest Classifier trained on the supplied 3,000-record dataset.
- Target: `Maintenance_Required` (0 = no, 1 = yes)
- Identifier excluded: `Serial_Number`
- Train/test split: 80:20, stratified
- Trees: 400
- Accuracy: 1.000
- Precision: 1.000
- Recall: 1.000
- F1: 1.000
- ROC-AUC: 1.000

These metrics are from a random holdout split of the supplied dataset. Perfect scores can indicate a highly separable or synthetic dataset; validate on independent, real operational data before relying on the model.

## Maintenance index
The displayed index is the fraction of Random Forest trees voting for `Maintenance_Required=1`, expressed as a percentage. It is not a calibrated probability of failure.
- 0–30: Low
- >30–60: Moderate
- >60–100: High

The classifier's predicted class is displayed separately as the maintenance indication.

## Component inspection suggestions
The dataset contains only an overall maintenance label, not component-specific failure labels. Inspection areas are therefore suggested using transparent input-threshold screening rules, not a trained component failure model.

## Files
- `app.py`
- `requirements.txt`
- `random_forest_classifier.sav`

Upload these files to the same GitHub repository folder and deploy `app.py` with Streamlit Community Cloud.
