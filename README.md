PERSONAL FINANCE TRACKER DASHBOARD

An interactive Streamlit dashboard that analyzes personal transaction data, detects anomalies, clusters spending behavior, and generates a downloadable PDF report.
This project transforms raw financial transaction CSV files into meaningful insights using data cleaning, visualization, machine learning, and reporting.

FEATURES:
1. CSV Upload
2. Upload any transaction CSV file
3. Dynamically select Date, Amount, and Category columns
4. Smart Data Cleaning
5. Automatic date & numeric parsing
6. Missing value handling
7. Dataset quality validation
8. Automatic category normalization (case inconsistencies + typo correction using RapidFuzz)

I) Monthly Spending Trends
Visualize spending per month
Interactive month selection

II) Category Analysis
Top N spending categories
Automatic normalization of messy category names
Clear and labeled bar charts

III) Anomaly Detection
Z-score based anomaly detection
Highlights unusually large transactions
Monthly anomaly count display

IV) Spending Behavior Clustering
K-Means clustering on monthly category spending
PCA-based 2D visualization
Interactive cluster selection

V) Downloadable PDF Report
Includes:
Summary statistics
Monthly spending chart
Top category chart
Anomaly detection chart

 Tech Stack
- Python
- Streamlit
- Pandas
- Matplotlib
- Scikit-learn
- RapidFuzz
- ReportLab

How to Run Locally
(1️) Clone the repository
git clone https://github.com/yourusername/personal-finance-tracker.git
cd personal-finance-tracker

(2️) Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

(3️) Install dependencies
pip install -r requirements.txt

(4️) Run the app
streamlit run app.py

Sample Dataset Format

Your CSV should contain at least:

Date	Amount	Category
2024-01-01	-1200	Rent
2024-01-03	-200	Food
2024-01-05	3000	Salary

Notes:
Negative amounts = Expenses
Positive amounts = Income
Category names can be messy (e.g., "RENT", "rent", "Rent") — the app auto-normalizes them.

MACHINE LEARNING OVERVIEW:
- Anomaly Detection
- Z-score based
- Flags transactions > 3 standard deviations from mean
- Spending Clusters
- StandardScaler normalization
- KMeans clustering
- PCA for 2D visualization

FUTURE IMPROVEMENTS:
- KPI summary cards (income, expenses, savings rate)
- Time range filtering
- Dark mode toggle
- Automated insights summary
- Cloud-based PDF generation (memory-based, no file saving)
- Predictive spending forecasting
- Interactive Plotly visualizations
- Deployment on Streamlit Cloud

Why This Project?

This project demonstrates:
1. Data cleaning and preprocessing
2. Feature engineering
3. Exploratory data analysis
4. Machine learning integration
5. UI/UX design in Streamlit
6. End-to-end product thinking (analysis → insights → report)

Author:

Krutika Vairal

GitHub: https://github.com/kxtikx

LinkedIn: www.linkedin.com/in/krutika-vairal-4386k
