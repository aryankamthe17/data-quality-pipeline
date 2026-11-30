
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sqlite3
import os
from datetime import datetime

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Data Quality Platform",
    page_icon="📊",
    layout="wide"
)

from pathlib import Path
import sqlite3

# Get the current application directory
PROJECT_DIR = Path(__file__).resolve().parent

# Create required folders
for folder in ["data", "data/raw", "data/processed",
               "data/rejected", "logs", "reports"]:
    (PROJECT_DIR / folder).mkdir(parents=True, exist_ok=True)

# SQLite database location
DB_FILE = str(PROJECT_DIR / "pipeline_metadata.db")

# -----------------------------
# VALIDATION RULES
# -----------------------------

validation_rules = {
    "required_columns": [
        "customerID", "gender", "SeniorCitizen", "Partner",
        "Dependents", "tenure", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
    ],

    "not_null_columns": [
        "customerID", "gender", "tenure", "MonthlyCharges", "Churn"
    ],

    "unique_columns": ["customerID"],

    "allowed_values": {
        "gender": ["Male", "Female"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["Yes", "No"],
        "PhoneService": ["Yes", "No"],
        "PaperlessBilling": ["Yes", "No"],
        "Churn": ["Yes", "No"],
        "Contract": ["Month-to-month", "One year", "Two year"]
    },

    "range_rules": {
        "tenure": {"min": 0, "max": 72},
        "MonthlyCharges": {"min": 0, "max": 200}
    },

    "expected_types": {
        "customerID": "string",
        "gender": "string",
        "SeniorCitizen": "integer",
        "tenure": "integer",
        "MonthlyCharges": "float"
    }
}

# -----------------------------
# VALIDATION ENGINE
# -----------------------------

def validate_data(data):

    issues = []

    # Required columns
    missing = [
        col for col in validation_rules["required_columns"]
        if col not in data.columns
    ]

    if missing:
        return pd.DataFrame([{
            "row_index": -1,
            "column": "Schema",
            "rule": "Missing Columns",
            "invalid_value": str(missing),
            "error_message": f"Missing required columns: {missing}"
        }])

    # Null checks
    for col in validation_rules["not_null_columns"]:
        invalid = data[col].isna() | data[col].astype(str).str.strip().eq("")

        for idx in data.index[invalid]:
            issues.append({
                "row_index": idx,
                "column": col,
                "rule": "Not Null",
                "invalid_value": str(data.loc[idx, col]),
                "error_message": f"{col} cannot be empty"
            })

    # Duplicate checks
    for col in validation_rules["unique_columns"]:
        duplicate_mask = data[col].duplicated(keep=False) & data[col].notna()

        for idx in data.index[duplicate_mask]:
            issues.append({
                "row_index": idx,
                "column": col,
                "rule": "Unique",
                "invalid_value": str(data.loc[idx, col]),
                "error_message": f"Duplicate value in {col}"
            })

    # Allowed values
    for col, allowed in validation_rules["allowed_values"].items():
        invalid = ~data[col].isin(allowed) & data[col].notna()

        for idx in data.index[invalid]:
            issues.append({
                "row_index": idx,
                "column": col,
                "rule": "Allowed Values",
                "invalid_value": str(data.loc[idx, col]),
                "error_message": f"Invalid value in {col}"
            })

    # Range checks
    for col, bounds in validation_rules["range_rules"].items():
        numeric = pd.to_numeric(data[col], errors="coerce")

        invalid = (
            numeric.notna()
            & (
                (numeric < bounds["min"])
                | (numeric > bounds["max"])
            )
        )

        for idx in data.index[invalid]:
            issues.append({
                "row_index": idx,
                "column": col,
                "rule": "Range",
                "invalid_value": str(data.loc[idx, col]),
                "error_message": f"{col} outside permitted range"
            })

    return pd.DataFrame(issues)

# -----------------------------
# DATABASE FUNCTION
# -----------------------------


def save_results(clean, rejected, issues, score):

    import sqlite3
    import uuid
    import pandas as pd
    from datetime import datetime

    with sqlite3.connect(DB_FILE) as conn:

        # 1. Save clean records
        clean.to_sql(
            "clean_customers",
            conn,
            if_exists="replace",
            index=False
        )

        # 2. Save rejected records
        rejected.to_sql(
            "rejected_customers",
            conn,
            if_exists="replace",
            index=False
        )

        # 3. Define validation error columns
        issue_columns = [
            "row_index",
            "column",
            "rule",
            "invalid_value",
            "error_message"
        ]

        # 4. Handle empty or missing issues safely
        if issues is None or issues.empty:

            conn.execute("""
                DROP TABLE IF EXISTS validation_errors
            """)

            conn.execute("""
                CREATE TABLE validation_errors (
                    row_index INTEGER,
                    column TEXT,
                    rule TEXT,
                    invalid_value TEXT,
                    error_message TEXT
                )
            """)

        else:

            issues = issues.copy()

            # Add any missing expected columns
            for col in issue_columns:
                if col not in issues.columns:
                    issues[col] = None

            issues = issues[issue_columns]

            issues.to_sql(
                "validation_errors",
                conn,
                if_exists="replace",
                index=False
            )

        # 5. Create pipeline execution history table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS streamlit_runs (
                run_id TEXT PRIMARY KEY,
                total_records INTEGER,
                clean_records INTEGER,
                rejected_records INTEGER,
                quality_score REAL,
                execution_time TEXT
            )
        """)

        # 6. Generate unique run ID
        run_id = str(uuid.uuid4())

        # 7. Save execution metrics
        conn.execute("""
            INSERT INTO streamlit_runs (
                run_id,
                total_records,
                clean_records,
                rejected_records,
                quality_score,
                execution_time
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            len(clean) + len(rejected),
            len(clean),
            len(rejected),
            float(score),
            datetime.now().isoformat()
        ))

        conn.commit()

    return run_id


# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.title("⚙️ Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Data Upload",
        "Data Validation",
        "Clean Records",
        "Rejected Records",
        "Pipeline History"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Automated Data Quality & Pipeline Observability Platform")

# -----------------------------
# DASHBOARD
# -----------------------------

if "results" not in st.session_state:
    st.session_state.results = None

st.title("📊 Data Quality Monitoring Platform")

if page == "Dashboard":

    st.subheader("Pipeline Overview")

    result = st.session_state.results

    if result is not None:

        total = len(result["data"])
        clean = len(result["clean"])
        rejected = len(result["rejected"])
        score = result["score"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", total)
        col2.metric("Clean Records", clean)
        col3.metric("Rejected Records", rejected)
        col4.metric("Quality Score", f"{score}%")

        chart_df = pd.DataFrame({
            "Status": ["Clean", "Rejected"],
            "Records": [clean, rejected]
        })

        fig = px.pie(
            chart_df,
            names="Status",
            values="Records",
            hole=0.5,
            title="Clean vs Rejected Records"
        )

        st.plotly_chart(fig, use_container_width=True)

        if not result["issues"].empty:
            rule_counts = (
                result["issues"]["rule"]
                .value_counts()
                .reset_index()
            )
            rule_counts.columns = ["Rule", "Errors"]

            fig2 = px.bar(
                rule_counts,
                x="Rule",
                y="Errors",
                title="Validation Errors by Rule"
            )

            st.plotly_chart(fig2, use_container_width=True)

    else:
        st.info("Upload a dataset and run validation to view dashboard metrics.")

# -----------------------------
# DATA UPLOAD
# -----------------------------

elif page == "Data Upload":

    st.subheader("Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.write("Dataset Shape:", data.shape)

            st.dataframe(data.head(20), use_container_width=True)

            st.session_state.uploaded_data = data

        except Exception as e:
            st.error(f"Could not read the CSV: {e}")

# -----------------------------
# DATA VALIDATION
# -----------------------------

elif page == "Data Validation":

    st.subheader("Run Data Quality Validation")

    if "uploaded_data" not in st.session_state:

        st.warning("Please upload a CSV dataset first.")

    else:

        if st.button("🚀 Run Validation", type="primary"):

            data = st.session_state.uploaded_data.copy()

            with st.spinner("Validating your dataset..."):

                issues = validate_data(data)

                if not issues.empty and (issues["row_index"] == -1).any():
                    st.error("Schema validation failed. Please check the required columns.")
                else:

                    rejected_indices = (
                        issues["row_index"].unique()
                        if not issues.empty else []
                    )

                    clean = data.loc[
                        ~data.index.isin(rejected_indices)
                    ].copy()

                    rejected = data.loc[
                        data.index.isin(rejected_indices)
                    ].copy()

                    if not issues.empty:
                        reasons = (
                            issues.groupby("row_index")["error_message"]
                            .apply(lambda x: " | ".join(x.astype(str).unique()))
                        )

                        rejected["validation_errors"] = (
                            rejected.index.map(reasons)
                        )

                    else:
                        rejected["validation_errors"] = ""

                    score = round(
                        len(clean) / len(data) * 100, 2
                    ) if len(data) else 0

                    run_id = save_results(
                        clean, rejected, issues, score
                    )

                    st.session_state.results = {
                        "data": data,
                        "clean": clean,
                        "rejected": rejected,
                        "issues": issues,
                        "score": score,
                        "run_id": run_id
                    }

                    st.success("Validation completed successfully!")

                    st.metric("Data Quality Score", f"{score}%")
                    st.write("Clean records:", len(clean))
                    st.write("Rejected records:", len(rejected))
                    st.write("Validation errors:", len(issues))

# -----------------------------
# CLEAN RECORDS
# -----------------------------

elif page == "Clean Records":

    st.subheader("✅ Clean Customer Records")

    result = st.session_state.results

    if result is None:
        st.info("Run validation first.")
    else:
        st.dataframe(result["clean"], use_container_width=True)

        st.download_button(
            "Download Clean CSV",
            result["clean"].to_csv(index=False).encode("utf-8"),
            "clean_customers.csv",
            "text/csv"
        )

# -----------------------------
# REJECTED RECORDS
# -----------------------------

elif page == "Rejected Records":

    st.subheader("❌ Rejected Customer Records")

    result = st.session_state.results

    if result is None:
        st.info("Run validation first.")
    else:
        st.dataframe(result["rejected"], use_container_width=True)

        st.download_button(
            "Download Rejected CSV",
            result["rejected"].to_csv(index=False).encode("utf-8"),
            "rejected_customers.csv",
            "text/csv"
        )

        st.subheader("Detailed Validation Errors")
        st.dataframe(result["issues"], use_container_width=True)

# -----------------------------
# PIPELINE HISTORY
# -----------------------------

elif page == "Pipeline History":

    st.subheader("Pipeline Execution History")

    if os.path.exists(DB_FILE):

        with sqlite3.connect(DB_FILE) as conn:

            tables = pd.read_sql_query("""
            SELECT name FROM sqlite_master
            WHERE type='table'
            """, conn)["name"].tolist()

            if "streamlit_runs" in tables:

                history = pd.read_sql_query("""
                SELECT * FROM streamlit_runs
                ORDER BY execution_time DESC
                """, conn)

                st.dataframe(history, use_container_width=True)

            else:
                st.info("No Streamlit execution history found.")

    else:
        st.warning("Database not found.")
