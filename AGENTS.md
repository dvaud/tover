# Notes for coding agents

A mixed research repo. Read `README.md` first.

| path | what | how to work on it |
|---|---|---|
| `datagen/` | **sdg**, the synthetic sensor-data generator (Python package + Streamlit GUI). The maintained part. | Has its own `datagen/AGENTS.md` with commands and rules: follow it. Run everything from inside `datagen/` (`uv run …`). |
| `datastic/` | Exploratory scripts (`iteration*.py`) loading Kaggle and easySHARE data | Root `requirements.txt` (pinned) in the root `.venv`: `uv venv && uv pip sync requirements.txt`, then `uv run python datastic/…`. `datastic/data/` is gitignored and holds licensed SHARE data: never commit or upload it. |
| `scraping/` | Early BeautifulSoup scraping notebook and script | Historic. Leave as is unless asked. |
| `data/`, `county_all_years.csv` | Small datasets used by the scripts | Don't rewrite them. |

- Kaggle downloads need the user's Kaggle credentials (`kagglehub`). Ask before running anything that downloads.
- `datagen/out/` is generated output: don't commit it.
