# FPL-Player-Analytics-Dashboard-2025-26
A one stop shop for FPL Player managers, enabling you to build the optimal squad for your Fantasy Premier League Team

# Features

- Player Explorer: Filter and compare players by position, club, points, and price
- Value Analysis: Find the best value players with OLS regression analysis
- Form & Trends: Track recent player performance and club form rankings
- Position Analysis: Compare performance metrics by player position
- Clustering: Identify player types using K-means clustering and PCA analysis

## Installation

1. Create a virtual environment:
bash
python -m venv venv
source venv/bin/activate

2. Install dependencies:
bash
pip install -r requirements.txt


## Running the App

bash
python -m shiny run app.py --port 8000


Then open your browser to `http://127.0.0.1:8000`

## Technologies

- Shiny for Python: Interactive web framework
- Plotly: Interactive visualizations
- Pandas & NumPy: Data manipulation
- Scikit-learn - PCA, K-means clustering, OLS regression

## Data

The dashboard uses cleaned FPL player data from the `data/fpl_cleaned.csv` file.
