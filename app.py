
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
# =====================================
# DATAMIND AI - MAIN APPLICATION
# =====================================

st.set_page_config(
    page_title="DataMind AI",
    page_icon="🧠",
    layout="wide"
)

# =====================================
# CUSTOM DESIGN
# =====================================

st.markdown("""
<style>
.stApp {
    background: #F4F7FB;
}
h1, h2, h3 {
    color: #102B46;
}
[data-testid="stSidebar"] {
    background: #102B46;
}
[data-testid="stSidebar"] * {
    color: white;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# SESSION DATA
# =====================================

if "raw_data" not in st.session_state:
    st.session_state.raw_data = None

if "clean_data" not in st.session_state:
    st.session_state.clean_data = None

if "filename" not in st.session_state:
    st.session_state.filename = None

if "tasks" not in st.session_state:
    st.session_state.tasks = []

# =====================================
# SIDEBAR MENU
# =====================================

st.sidebar.title("🧠 DataMind AI")
st.sidebar.caption("Intelligent Data Analyst")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Client Packages",
        "Upload Data",
        "Data Cleaning",
        "Data Analysis",
        "Visualization",
        "AI Assistant",
        "Machine Learning",
        "Reports"
    ]
)

st.sidebar.divider()
st.sidebar.caption("DataMind AI | Version 1.0")

# =====================================
# DASHBOARD
# =====================================

if page == "Dashboard":

    st.title("🧠 Welcome to DataMind AI")

    st.write(
        "Your intelligent platform for data cleaning, "
        "visualization, analysis and machine learning."
    )

    df = st.session_state.clean_data

    if df is not None:
        rows, cols = df.shape
        missing = int(df.isna().sum().sum())
    else:
        rows, cols, missing = 0, 0, 0

    a, b, c = st.columns(3)

    a.metric("Total Rows", f"{rows:,}")
    b.metric("Total Columns", cols)
    c.metric("Missing Values", f"{missing:,}")

    st.subheader("Your Data Analysis Workspace")

    x, y = st.columns(2)

    with x:
        st.info("📂 Upload Client Data")
        st.info("🧹 Automatic Data Cleaning")
        st.info("📊 Statistical Analysis")
        st.info("📈 Data Visualization")

    with y:
        st.info("🤖 AI Assistant")
        st.info("🧠 Machine Learning")
        st.info("📄 Professional Reports")
        st.info("💼 Client Packages")

    if df is None:
        st.warning("Please upload your dataset to get started.")

# =====================================
# CLIENT PACKAGES
# =====================================

elif page == "Client Packages":

    st.title("💼 DataMind AI Packages")

    packages = {
        "Basic Data Analysis": {
            "price": 3,
            "features": [
                "Data Cleaning",
                "Missing Values Handling",
                "Duplicate Removal",
                "Data Visualization",
                "CSV and Excel Export"
            ]
        },
        "Professional Data Analysis": {
            "price": 6,
            "features": [
                "All Basic Features",
                "Exploratory Data Analysis",
                "Statistical Analysis",
                "Correlation Analysis",
                "Business Insights",
                "Excel and PDF Reports"
            ]
        },
        "Advanced AI & Machine Learning": {
            "price": 8,
            "features": [
                "All Professional Features",
                "Machine Learning",
                "Model Training",
                "Model Testing",
                "Model Evaluation",
                "Prediction Results",
                "Model Export"
            ]
        }
    }

    for name, package in packages.items():

        with st.container(border=True):

            st.subheader(name)
            st.title(f"${package['price']} USD")

            for feature in package["features"]:
                st.write("✅", feature)

    st.caption(
        "Prices are introductory rates for standard projects. "
        "Complex projects may require a separate quotation."
    )

# =====================================
# UPLOAD DATA
# =====================================

elif page == "Upload Data":

    st.title("📂 Upload Client Dataset")

    uploaded = st.file_uploader(
        "Select CSV or Excel file",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded is not None:

        try:

            if uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)

            elif uploaded.name.endswith(".xlsx"):
                excel = pd.ExcelFile(uploaded)

                sheet = st.selectbox(
                    "Select Excel Sheet",
                    excel.sheet_names
                )

                df = pd.read_excel(
                    excel,
                    sheet_name=sheet
                )

            else:
                df = pd.read_excel(uploaded)

            st.session_state.raw_data = df.copy()
            st.session_state.clean_data = df.copy()
            st.session_state.filename = uploaded.name

            st.success("Dataset uploaded successfully!")

        except Exception as error:
            st.error(f"Upload error: {error}")

    if st.session_state.raw_data is not None:

        df = st.session_state.raw_data

        st.subheader("Dataset Preview")
        st.dataframe(
            df.head(100),
            use_container_width=True
        )

        st.write("Dataset Shape:", df.shape)

        st.subheader("Column Information")

        info = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(info, use_container_width=True)

# =====================================
# DATA CLEANING
# =====================================

elif page == "Data Cleaning":

    st.title("🧹 Data Cleaning Center")

    if st.session_state.raw_data is None:

        st.warning("Upload a dataset first.")

    else:

        df = st.session_state.clean_data.copy()

        st.subheader("Data Quality Inspection")

        a, b, c = st.columns(3)

        a.metric("Rows", len(df))
        b.metric("Duplicates", int(df.duplicated().sum()))
        c.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        st.subheader("Missing Values by Column")

        st.dataframe(
            df.isna().sum().rename("Missing Count"),
            use_container_width=True
        )

        remove_duplicates = st.checkbox(
            "Remove duplicate rows"
        )

        missing_option = st.selectbox(
            "Choose Missing Value Treatment",
            [
                "Keep unchanged",
                "Remove rows with missing values",
                "Fill numeric with median and text with mode"
            ]
        )

        if st.button("Run Data Cleaning", type="primary"):

            if remove_duplicates:
                df = df.drop_duplicates()

            if missing_option == "Remove rows with missing values":
                df = df.dropna()

            elif missing_option.startswith("Fill numeric"):

                for col in df.columns:

                    if pd.api.types.is_numeric_dtype(df[col]):

                        median = df[col].median()

                        if pd.notna(median):
                            df[col] = df[col].fillna(median)

                    else:

                        mode = df[col].mode(dropna=True)

                        if not mode.empty:
                            df[col] = df[col].fillna(mode.iloc[0])

            st.session_state.clean_data = df

            st.success("Data cleaning completed!")

        st.subheader("Cleaned Dataset")

        st.dataframe(
            st.session_state.clean_data.head(100),
            use_container_width=True
        )

        csv = st.session_state.clean_data.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Cleaned CSV",
            csv,
            "cleaned_data.csv",
            "text/csv"
        )

        if st.button("Restore Original Dataset"):
            st.session_state.clean_data = (
                st.session_state.raw_data.copy()
            )
            st.success("Original data restored.")
            st.rerun()

# =====================================
# DATA ANALYSIS
# =====================================

elif page == "Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    df = st.session_state.clean_data

    if df is None:
        st.warning("Upload a dataset first.")

    else:

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        st.subheader("Data Types")

        st.dataframe(
            df.dtypes.astype(str).rename("Data Type")
        )

        st.subheader("Correlation Analysis")

        numeric = df.select_dtypes(include="number")

        if numeric.shape[1] >= 2:

            st.plotly_chart(
                px.imshow(
                    numeric.corr(),
                    text_auto=True,
                    title="Correlation Heatmap"
                ),
                use_container_width=True
            )

        else:
            st.info("At least two numeric columns are required.")

# =====================================
# DATA VISUALIZATION
# =====================================

elif page == "Visualization":

    st.title("📈 Data Visualization Center")

    df = st.session_state.clean_data

    if df is None:
        st.warning("Upload a dataset first.")

    elif df.empty:
        st.warning("Your dataset is empty.")

    else:

        chart = st.selectbox(
            "Choose Chart Type",
            [
                "Bar Chart",
                "Line Chart",
                "Histogram",
                "Scatter Plot",
                "Pie Chart"
            ]
        )

        columns = df.columns.tolist()

        numeric = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if chart == "Histogram" or chart == "Pie Chart":

            x = st.selectbox("Select Column", columns)

            if chart == "Histogram":
                fig = px.histogram(df, x=x)

            else:
                counts = df[x].value_counts().head(15)
                fig = px.pie(
                    names=counts.index.astype(str),
                    values=counts.values,
                    title=f"Distribution of {x}"
                )

        elif chart == "Scatter Plot":

            if len(numeric) < 2:
                st.warning("Two numeric columns are required.")
                st.stop()

            x = st.selectbox("X Axis", numeric)
            y = st.selectbox(
                "Y Axis",
                [col for col in numeric if col != x]
            )

            fig = px.scatter(df, x=x, y=y)

        else:

            if not numeric:
                st.warning("A numeric column is required.")
                st.stop()

            x = st.selectbox("X Axis", columns)
            y = st.selectbox("Y Axis", numeric)

            if chart == "Bar Chart":
                fig = px.bar(df, x=x, y=y)
            else:
                fig = px.line(df, x=x, y=y)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(
            "Download Chart as HTML",
            fig.to_html(),
            "datamind_chart.html",
            "text/html"
        )

# =====================================
# AI ASSISTANT
# =====================================

elif page == "AI Assistant":

    st.title("🤖 DataMind AI Assistant")

    st.write(
        "Describe your client's data analysis requirements."
    )

    if st.session_state.clean_data is None:

        st.warning("Upload a dataset first.")

    else:

        request = st.text_area(
            "Enter Client Instructions",
            placeholder=(
                "Example: Analyze sales data, "
                "find top 10 products and create charts."
            )
        )

        if st.button("Submit Analysis Request"):

            if request.strip():

                st.session_state.tasks.append(request)

                st.success(
                    "Your request has been saved in this session."
                )

                st.info(
                    "The AI execution engine will be integrated "
                    "in a future development phase."
                )

            else:
                st.warning("Enter your requirements first.")

        if st.session_state.tasks:

            st.subheader("Submitted Requests")

            for task in st.session_state.tasks:
                st.write("•", task)

# =====================================
# MACHINE LEARNING
# =====================================


# =====================================
# MACHINE LEARNING
# =====================================

elif page == "Machine Learning":

    st.title("🧠 DataMind AI - Machine Learning")

    df = st.session_state.clean_data

    if df is None:
        st.warning("Please upload a dataset first.")

    elif len(df) < 5:
        st.warning("At least 5 rows are required for model training.")

    else:

        st.subheader("Model Configuration")

        task = st.selectbox(
            "Select Machine Learning Task",
            ["Regression", "Classification"]
        )

        target = st.selectbox(
            "Select Target Column",
            df.columns.tolist()
        )

        st.info(
            "The target column is the value your model "
            "will learn to predict."
        )

        if st.button("Train Machine Learning Model", type="primary"):

            try:

                data = df.copy()
                data = data.replace([np.inf, -np.inf], np.nan)
                data = data.dropna(subset=[target])

                if len(data) < 5:
                    st.error("Not enough valid rows for training.")
                    st.stop()

                X = data.drop(columns=[target])
                y = data[target]

                if X.shape[1] == 0:
                    st.error("At least one feature column is required.")
                    st.stop()

                if task == "Regression":

                    y = pd.to_numeric(y, errors="coerce")
                    valid = y.notna()
                    X = X.loc[valid]
                    y = y.loc[valid]

                    if y.nunique() < 2:
                        st.error("Target must contain at least two different numeric values.")
                        st.stop()

                else:

                    if y.nunique() < 2:
                        st.error("Classification requires at least two different classes.")
                        st.stop()

                X = pd.get_dummies(X, dummy_na=True)
                X = X.loc[:, X.notna().any()]

                if X.shape[1] == 0:
                    st.error("No usable feature columns found.")
                    st.stop()

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.20,
                    random_state=42
                )

                imputer = SimpleImputer(strategy="median")

                X_train = imputer.fit_transform(X_train)
                X_test = imputer.transform(X_test)

                if task == "Regression":

                    model = RandomForestRegressor(
                        n_estimators=100,
                        random_state=42
                    )

                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                    st.success("Regression Model Trained Successfully!")

                    st.metric(
                        "Mean Absolute Error (MAE)",
                        round(mean_absolute_error(y_test, predictions), 3)
                    )

                    if len(y_test) >= 2:
                        st.metric(
                            "R2 Score",
                            round(r2_score(y_test, predictions), 3)
                        )

                    results = pd.DataFrame({
                        "Actual": y_test.values,
                        "Predicted": predictions
                    })

                    st.subheader("Prediction Results")
                    st.dataframe(results)

                else:

                    model = RandomForestClassifier(
                        n_estimators=100,
                        random_state=42
                    )

                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                    accuracy = accuracy_score(y_test, predictions)

                    st.success("Classification Model Trained Successfully!")

                    st.metric(
                        "Model Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                    st.subheader("Classification Report")

                    report = classification_report(
                        y_test,
                        predictions,
                        zero_division=0,
                        output_dict=False
                    )

                    st.text(report)

                    matrix = confusion_matrix(
                        y_test,
                        predictions,
                        labels=model.classes_
                    )

                    st.subheader("Confusion Matrix")

                    st.dataframe(
                        pd.DataFrame(
                            matrix,
                            index=model.classes_,
                            columns=model.classes_
                        )
                    )

                    results = pd.DataFrame({
                        "Actual": y_test.values,
                        "Predicted": predictions
                    })

                    st.subheader("Prediction Results")
                    st.dataframe(results)

                st.session_state.ml_model = model
                st.session_state.ml_imputer = imputer
                st.session_state.ml_features = X.columns.tolist()

                st.download_button(
                    "Download Prediction Results",
                    results.to_csv(index=False).encode("utf-8-sig"),
                    "ML_Predictions.csv",
                    "text/csv"
                )

            except Exception as error:

                st.error(f"Model Training Error: {error}")


# =====================================
# REPORTS
# =====================================

elif page == "Reports":

    st.title("📄 DataMind AI Reports")

    df = st.session_state.clean_data

    if df is None:

        st.warning("Upload a dataset first.")

    else:

        st.subheader("Project Summary")

        st.write("Original File:", st.session_state.filename)
        st.write("Rows:", len(df))
        st.write("Columns:", len(df.columns))
        st.write(
            "Missing Values:",
            int(df.isna().sum().sum())
        )

        buffer = BytesIO()

        with pd.ExcelWriter(
            buffer,
            engine="openpyxl"
        ) as writer:

            df.to_excel(
                writer,
                index=False,
                sheet_name="Cleaned Data"
            )

            df.describe(
                include="all"
            ).to_excel(
                writer,
                sheet_name="Statistics"
            )

        st.download_button(
            "Download Excel Report",
            buffer.getvalue(),
            "DataMind_Report.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )
        )

        csv = df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "Download Cleaned CSV",
            csv,
            "cleaned_data.csv",
            "text/csv"
        )

st.divider()

st.caption(
    "DataMind AI | Intelligent Data Analysis Platform"
)
