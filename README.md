# Question 2: Bayesian Belief Network & Undirected Graphical Model (Markov Network)

## Quick Start (Windows)
1. Double-click `run_project.bat`.
2. Dependencies (`flask`, `pandas`, `numpy`, `pgmpy`, `networkx`, `openpyxl`) install automatically.
3. Your browser opens `http://127.0.0.1:5000` with the interactive Nothing OS-inspired Light/Dark dashboard.

## Project Structure
- `run_project.bat` — Single-click Windows startup script
- `app.py` — Flask web application & REST API endpoints
- `pgm_engine.py` — Exact Bayesian Belief Network CPD estimator, inference engine, and Markov Network clique potential solver
- `templates/index.html` — Responsive UI with 5 tabs, SVG network diagrams, Chart.js visualizations, and live P(Q|E) inference
- `templates/report_export.html` — Downloadable HTML diagnostic report
- `data/heart_disease_uci.csv` — Default UCI Heart Disease dataset (you can also upload any Kaggle `.csv` directly in the UI)
