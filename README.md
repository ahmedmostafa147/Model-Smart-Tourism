# 🗺️ Smart Tourism: Trip Planner

> Builds day-by-day trip plans (up to 7 days) from a country, cities, interests and a budget.

## What it does
- Matches interests to places with TF-IDF
- Picks hotels and activities under the daily budget
- Can return several plans for one request
- If a plan costs more than the budget, it says how much is missing

## Built with
Python · FastAPI · scikit-learn · pandas

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## The full project
| Part | Repo |
|---|---|
| Mobile app | [smart_tourism](https://github.com/ahmedmostafa147/smart_tourism) |
| Backend API | [Backend_Smart_Tourism](https://github.com/ahmedmostafa147/Backend_Smart_Tourism) |
| Trip-plan model | [Model-Smart-Tourism](https://github.com/ahmedmostafa147/Model-Smart-Tourism) |
| "You may like" model | [model_my_like](https://github.com/ahmedmostafa147/model_my_like) |
| Dataset | [Arab tourism dataset](https://github.com/ahmedmostafa147/A_data_set_for_14_Arab_countries_that_includes_restaurants_hotels_places) |

---
Built by [Ahmed Mostafa](https://github.com/ahmedmostafa147)
