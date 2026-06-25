import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

st.set_page_config(page_title="F1 Podium Prediction", page_icon="🏎️", layout="wide")

model = joblib.load("f1_podium_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
importance = pd.DataFrame(
    {
        "Feature": [
            "Qualifying Position",
            "Laps",
            "Grid Position",
            "Constructor",
            "Age",
            "Year",
            "Nationality",
            "Round",
        ],
        "Importance": [
            0.679932,
            0.154294,
            0.105747,
            0.019129,
            0.012612,
            0.011411,
            0.008945,
            0.007931,
        ],
    }
)

st.markdown(
    """
<style>

.stApp{
    background-color:#0E1117;
}

section[data-testid="stSidebar"]{
    background-color:#141922;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

.card{
    background:#1A1D24;
    border:1px solid #2B313C;
    border-radius:18px;
    padding:22px;
}

.card-title{
    color:#AEB6C2;
    font-size:14px;
}

.card-value{
    color:white;
    font-size:24px;
    font-weight:700;
    margin-top:8px;
}

.stButton>button{

    width:100%;

    height:48px;

    border-radius:10px;

    border:none;

    background:#DC0000;

    color:white;

    font-weight:bold;

}

.stButton>button:hover{

    background:#B00000;

}

</style>
""",
    unsafe_allow_html=True,
)

st.sidebar.title("🏎️ F1 Dashboard")

page = st.sidebar.radio("Navigation", ["Dashboard", "Evaluation", "Prediction"])

st.sidebar.markdown("---")

st.sidebar.write("Dataset")

st.sidebar.caption("Formula 1 World Championship")

# DASHBOARD

if page == "Dashboard":

    st.markdown(
        """
    <h1 style='
        color:white;
        font-size:34px;
        margin-bottom:0px;
    '>
    🏎️ F1 Podium Prediction Dashboard
    </h1>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <p style='
        color:#AEB6C2;
        font-size:15px;
        margin-top:-8px;
        margin-bottom:30px;
    '>
    Comparative Analysis of Decision Tree, Random Forest, and Gradient Boosting
    </p>
    """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.markdown(
            """
        <div class="card">

        <div class="card-value">
        Gradient Boosting
        </div>

        <div class="card-title">
        Best Model
        </div>

        </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            """
        <div class="card">

        <div class="card-value">
        91.71%
        </div>

        <div class="card-title">
        Accuracy
        </div>

        </div>
        """,
            unsafe_allow_html=True,
        )

    with col3:

        st.markdown(
            """
        <div class="card">

        <div class="card-value">
        68.36%
        </div>

        <div class="card-title">
        F1 Score
        </div>

        </div>
        """,
            unsafe_allow_html=True,
        )

    with col4:

        st.markdown(
            """
        <div class="card">

        <div class="card-value">
        10,494
        </div>

        <div class="card-title">
        Dataset
        </div>

        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.8, 1])

    with left:

        st.subheader("Feature Importance")

        plt.style.use("dark_background")

        fig, ax = plt.subplots(figsize=(8, 5))

        fig.patch.set_facecolor("#0E1117")
        ax.set_facecolor("#1A1D24")

        ax.barh(importance["Feature"], importance["Importance"], color="#DC0000")

        ax.invert_yaxis()

        ax.set_xlabel("Importance Score", color="white")

        ax.tick_params(colors="white")

        for spine in ax.spines.values():

            spine.set_visible(False)

        st.pyplot(fig, use_container_width=True)

        with right:

            st.subheader("Project Overview")
            st.markdown(
                """
                        <div class="card">
                        <p style="color:#AEB6C2;font-size:14px;">
                        <b>Task</b><br>
                        Classification
                        </p>
                        <p style="color:#AEB6C2;font-size:14px;">
                        <b>Target</b><br>
                        Podium / Non Podium
                        </p>
                        <p style="color:#AEB6C2;font-size:14px;">
                        <b>Algorithms</b>
                        </p>
                        <ul style="color:white;">
                        <li>Decision Tree</li>
                        <li>Random Forest</li>
                        <li>Gradient Boosting</li>
                        </ul>
                        <p style="color:#AEB6C2;font-size:14px;">
                        <b>Evaluation Metrics</b>
                        </p>
                        <ul style="color:white;">
            <li>Accuracy</li>
            <li>Precision</li>
            <li>Recall</li>
            <li>F1 Score</li>
            <li>Confusion Matrix</li>
        </ul>

        </div>
        """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Model Comparison")

    comparison = pd.DataFrame(
        {
            "Model": [
                "Decision Tree",
                "Random Forest",
                "Random Forest (Tuned)",
                "Gradient Boosting",
            ],
            "Accuracy": [87.85, 91.04, 91.71, 91.71],
            "Precision": [57.00, 71.60, 74.6, 74.02],
            "Recall": [57.10, 60.47, 62.5, 63.51],
            "F1 Score": [57.00, 65.57, 68.01, 68.36],
        }
    )

    st.dataframe(comparison, use_container_width=True, hide_index=True)

elif page == "Evaluation":

    st.markdown(
        """
    <h1 style='color:white;font-size:34px;margin-bottom:0px;'>
    Model Evaluation
    </h1>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <p style='color:#AEB6C2;font-size:15px;margin-top:-8px;margin-bottom:25px;'>
    Performance Comparison of Classification Models
    </p>
    """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Decision Tree", "Random Forest", "Random Forest (Tuned)", "Gradient Boosting"]
    )

    with tab1:

        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(
            """
        <div class="card">
        <div class="card-value">87.85%</div>
        <div class="card-title">Accuracy</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c2.markdown(
            """
        <div class="card">
        <div class="card-value">57%</div>
        <div class="card-title">Precision</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c3.markdown(
            """
        <div class="card">
        <div class="card-value">57.10%</div>
        <div class="card-title">Recall</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c4.markdown(
            """
        <div class="card">
        <div class="card-value">57%</div>
        <div class="card-title">F1 Score</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Confusion Matrix")

            cm = np.array([[1675, 128], [127, 169]])

            plt.style.use("dark_background")

            fig, ax = plt.subplots(figsize=(5, 4))

            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#1A1D24")

            im = ax.imshow(cm, cmap="Reds")

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])

            ax.set_xticklabels(["Non Podium", "Podium"])
            ax.set_yticklabels(["Non Podium", "Podium"])

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        cm[i, j],
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > np.max(cm) / 2 else "black",
                        fontsize=12,
                    )

            st.pyplot(fig, use_container_width=True)

        with right:

            st.subheader("Classification Report")

            report = pd.DataFrame(
                {
                    "Precision": [0.93, 0.57],
                    "Recall": [0.93, 0.57],
                    "F1 Score": [0.93, 0.57],
                },
                index=["Non Podium", "Podium"],
            )

            st.dataframe(report, use_container_width=True)

    with tab2:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            """
                    <div class="card">
                    <div class="card-value">91.04%</div>
                    <div class="card-title">Accuracy</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            """
                    <div class="card">
                    <div class="card-value">71.60%</div>
                    <div class="card-title">Precision</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )
        c3.markdown(
            """
                    <div class="card">
                    <div class="card-value">60.47%</div>
                    <div class="card-title">Recall</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )
        c4.markdown(
            """
                    <div class="card">
                    <div class="card-value">65.57%</div>
                    <div class="card-title">F1 Score</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Confusion Matrix")

            cm = np.array([[1732, 71], [117, 179]])

            plt.style.use("dark_background")

            fig, ax = plt.subplots(figsize=(5, 4))

            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#1A1D24")

            ax.imshow(cm, cmap="Reds")

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])

            ax.set_xticklabels(["Non Podium", "Podium"])
            ax.set_yticklabels(["Non Podium", "Podium"])

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        cm[i, j],
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > np.max(cm) / 2 else "black",
                        fontsize=12,
                    )

            st.pyplot(fig, use_container_width=True)

        with right:

            st.subheader("Classification Report")

            report = pd.DataFrame(
                {
                    "Precision": [0.94, 0.72],
                    "Recall": [0.96, 0.60],
                    "F1 Score": [0.95, 0.66],
                },
                index=["Non Podium", "Podium"],
            )

            st.dataframe(report, use_container_width=True)

    with tab3:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            """
                    <div class="card">
                    <div class="card-value">91.71%</div>
                    <div class="card-title">Accuracy</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            """
                    <div class="card">
                    <div class="card-value">74.60%</div>
                    <div class="card-title">Precision</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )
        c3.markdown(
            """
            <div class="card">
            <div class="card-value">62.50%</div>
            <div class="card-title">Recall</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c4.markdown(
            """
            <div class="card">
            <div class="card-value">68.01%</div>
            <div class="card-title">F1 Score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Confusion Matrix")
            cm = np.array([[1740, 63], [111, 185]])
            plt.style.use("dark_background")
            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#1A1D24")
            ax.imshow(cm, cmap="Reds")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Non Podium", "Podium"])
            ax.set_yticklabels(["Non Podium", "Podium"])
            threshold = cm.max() / 2
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        cm[i, j],
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > threshold else "black",
                        fontsize=12,
                )
            st.pyplot(fig, use_container_width=True)
        with right:
            st.subheader("Classification Report")
            report = pd.DataFrame({
                "Precision": [0.94, 0.75],
                "Recall": [0.97, 0.62],
                "F1 Score": [0.95, 0.68],
            },
            index=["Non Podium", "Podium"],
        )
            st.dataframe(report, use_container_width=True)
    with tab4:

        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(
            """
        <div class="card">
        <div class="card-value">91.71%</div>
        <div class="card-title">Accuracy</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c2.markdown(
            """
        <div class="card">
        <div class="card-value">74.02%</div>
        <div class="card-title">Precision</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c3.markdown(
            """
        <div class="card">
        <div class="card-value">63.51%</div>
        <div class="card-title">Recall</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c4.markdown(
            """
        <div class="card">
        <div class="card-value">68.36%</div>
        <div class="card-title">F1 Score</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Confusion Matrix")

            cm = np.array([[1737, 66], [108, 188]])

            plt.style.use("dark_background")

            fig, ax = plt.subplots(figsize=(5, 4))

            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#1A1D24")

            ax.imshow(cm, cmap="Reds")

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])

            ax.set_xticklabels(["Non Podium", "Podium"])
            ax.set_yticklabels(["Non Podium", "Podium"])

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        cm[i, j],
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > threshold else "black",
                        fontsize=12,
                    )

            st.pyplot(fig, use_container_width=True)
        with right:
            st.subheader("Classification Report")

            report = pd.DataFrame(
                {
                    "Precision": [0.94, 0.74],
                    "Recall": [0.96, 0.64],
                    "F1 Score": [0.95, 0.68],
                },
                index=["Non Podium", "Podium"],
            )

            st.dataframe(report, use_container_width=True)

# PREDICTION
elif page == "Prediction":

    st.markdown("""
    <h1 style='color:white;font-size:34px;margin-bottom:0px;'>
    Podium Prediction
    </h1>
    """, unsafe_allow_html=True)

    st.markdown("""
    <p style='color:#AEB6C2;font-size:15px;margin-top:-8px;margin-bottom:25px;'>
    Predict whether a Formula 1 driver will finish on the podium using the trained Gradient Boosting model.
    </p>
    """, unsafe_allow_html=True)

    left, right = st.columns([1,1])

    with left:

        st.subheader("Driver Information")

        grid = st.slider(
            "Grid Position",
            1,20,5
        )

        qualifying_position = st.slider(
            "Qualifying Position",
            1,20,5
        )

        constructorId = st.number_input(
            "Constructor ID (Encoded)",
            min_value=1,
            value=1
        )

        country = st.selectbox(
            "Nationality",
            label_encoder.classes_
        )

        nationality = label_encoder.transform(
            [country]
        )[0]

        age = st.slider(
            "Driver Age",
            18,50,28
        )

        year = st.selectbox(
            "Season",
            list(range(2024,1949,-1))
        )

        round = st.slider(
            "Race Round",
            1,24,10
        )

        laps = st.slider(
            "Completed Laps",
            1,80,58
        )

        predict = st.button(
            "Predict Podium",
            use_container_width=True
        )

    with right:

        st.subheader("Prediction Result")

        if predict:

            sample = pd.DataFrame({

                "grid":[grid],
                "qualifying_position":[qualifying_position],
                "constructorId":[constructorId],
                "nationality":[nationality],
                "age":[age],
                "year":[year],
                "round":[round],
                "laps":[laps]

            })

            prediction = model.predict(sample)[0]

            probability = model.predict_proba(sample)[0][1]

            if prediction == 1:

                result = "PODIUM"
                color = "#16A34A"

            else:

                result = "NON PODIUM"
                color = "#DC2626"
            st.markdown(
                f"""
                <div style="
                background:#1A1D24;
                border:1px solid #2B313C;
                border-left:6px solid {color};
                border-radius:16px;
                padding:24px;
                ">
                <p style="
                margin:0;
                color:#AEB6C2;
                font-size:14px;
                ">
                Prediction Result
                </p>
                <h2 style="
margin-top:10px;
margin-bottom:8px;
color:{color};
">
{result}
</h2>

<p style="
margin-bottom:6px;
color:#AEB6C2;
font-size:14px;
">
Probability
</p>

<h3 style="
margin-top:0;
color:white;
">
{probability*100:.2f}%
</h3>

</div>
""",

                unsafe_allow_html=True,
            )

            st.markdown("")

            st.progress(float(probability))

            if probability >= 0.80:

                st.success("Model Confidence : High")

            elif probability >= 0.60:

                st.warning("Model Confidence : Medium")

            else:

                st.error("Model Confidence : Low")

            st.markdown("---")

            st.subheader("Input Summary")

            summary = pd.DataFrame({

                "Feature":[
                    "Grid Position",
                    "Qualifying Position",
                    "Constructor ID",
                    "Nationality",
                    "Driver Age",
                    "Season",
                    "Race Round",
                    "Completed Laps"
                ],

                "Value":[
                    grid,
                    qualifying_position,
                    constructorId,
                    country,
                    age,
                    year,
                    round,
                    laps
                ]

            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("---")
            st.subheader("Top Influential Features")

            top_feature = importance.head(3)

            plt.style.use("dark_background")

            fig, ax = plt.subplots(figsize=(6,3))

            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#1A1D24")

            ax.barh(
                top_feature["Feature"],
                top_feature["Importance"],
                color="#DC0000"
            )

            ax.invert_yaxis()

            ax.set_xlabel(
                "Importance Score",
                color="white"
            )

            ax.tick_params(
                colors="white"
            )

            for spine in ax.spines.values():
                spine.set_visible(False)

            st.pyplot(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                """
Fill in the driver information on the left and click **Predict Podium** to generate the prediction result.
                """
            )