# Enumerator Response Pattern Checker

This is a dynamic Streamlit tool for survey data quality checks at enumerator level.

## Features
- Detects single-choice and multiple-choice questions automatically
- Works across different assessments
- Filters by date, province, district, and enumerator
- Flags repeated answer patterns for review
- Exports results to Excel

## Run locally
```bash
pip install -r requirements.txt
python -m streamlit run check_data.py