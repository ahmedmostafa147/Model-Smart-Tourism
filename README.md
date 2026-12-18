# 🗺️ Smart Tourism — Trip Planner Model

> Builds day-by-day trip plans that fit your budget, from a dataset of 28k places in 14 Arab countries.

## Features
- Input: country, cities, interests survey, number of days, budget
- TF-IDF matching between interests and places
- Returns several full plans that stay within budget

## Tech
Python · FastAPI · scikit-learn · pandas

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

---
Built by [Ahmed Mostafa](https://github.com/ahmedmostafa147)
