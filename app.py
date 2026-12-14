
import streamlit as st
import csv
import io
from PIL import Image

from prediction import predict_disease
from disease_info import DISEASE_INFO
from history import save_prediction, load_history, clear_history


# Page configuration
st.set_page_config(
    page_title="Mango Disease Classifier",
    page_icon="🥭",
    layout="wide"
)


# Language selection
LANGUAGES = {
    "English": "english",
    "አማርኛ": "amharic",
    "Afaan Oromoo": "afaan_oromo"
}


# General application translations
UI_TEXT = {
    "english": {
        "title": "🥭 Mango Disease Classifier",
        "subtitle": "AI-powered Mango Leaf Disease Detection",
        "intro": "Upload a mango leaf image. The AI model will analyze its condition.",
        "upload": "📤 Upload Mango Leaf Image",
        "instructions": "Upload a clear photo of a mango leaf.",
        "uploaded": "Uploaded Mango Leaf",
        "examination": "🔍 Leaf Examination",
        "examination_info": "Click the button below to analyze the image.",
        "analyze": "🔍 Analyze Disease",
        "clear": "🗑️ Clear Image",
        "spinner": "AI model is analyzing the image...",
        "completed": "✅ Analysis completed successfully!",
        "result": "📊 Prediction Result",
        "confidence": "Model Confidence",
        "disease_info": "📖 Disease Information",
        "symptoms": "⚠️ Symptoms",
        "prevention": "🛡️ Prevention",
        "healthy": "The leaf is classified as Healthy. Continue good agricultural practices.",
        "warning": "This is an AI prediction, not a confirmed diagnosis. Consult an agricultural expert for verification.",
        "empty": "Upload a mango leaf image to get started.",
        "error": "An error occurred",
        "footer": "AI-Based Mango Leaf Disease Detection System",
        "language": "🌐 Select Language"
    },

    "amharic": {
        "title": "🥭 የማንጎ በሽታ መለያ",
        "subtitle": "በAI የማንጎ ቅጠል በሽታን መለየት",
        "intro": "የማንጎ ቅጠል ፎቶ ይጫኑ። AI Model የቅጠሉን ሁኔታ ይመረምራል።",
        "upload": "📤 የማንጎ ቅጠል ፎቶ ይጫኑ",
        "instructions": "ግልጽ የማንጎ ቅጠል ፎቶ ይጫኑ።",
        "uploaded": "የተጫነው የማንጎ ቅጠል",
        "examination": "🔍 የቅጠል ምርመራ",
        "examination_info": "ፎቶውን ለመመርመር ከታች ያለውን ቁልፍ ይጫኑ።",
        "analyze": "🔍 በሽታውን መርምር",
        "clear": "🗑️ ፎቶውን አጽዳ",
        "spinner": "AI Model እየመረመረ ነው...",
        "completed": "✅ ምርመራው በተሳካ ሁኔታ ተጠናቋል!",
        "result": "📊 የምርመራ ውጤት",
        "confidence": "የሞዴሉ የእምነት መጠን",
        "disease_info": "📖 ስለ በሽታው",
        "symptoms": "⚠️ ምልክቶች",
        "prevention": "🛡️ መከላከያ",
        "healthy": "ቅጠሉ ጤናማ (Healthy) ተብሎ ተመድቧል። ጥሩ የእርሻ እንክብካቤውን ይቀጥሉ።",
        "warning": "ይህ የAI ግምት ነው፤ የተረጋገጠ ምርመራ አይደለም። ለማረጋገጥ ከግብርና ባለሙያ ጋር ይማከሩ።",
        "empty": "ለመጀመር የማንጎ ቅጠል ፎቶ ይጫኑ።",
        "error": "ስህተት ተፈጥሯል",
        "footer": "በAI የሚሰራ የማንጎ ቅጠል በሽታ መለያ ስርዓት",
        "language": "🌐 ቋንቋ ይምረጡ"
    },

    "afaan_oromo": {
        "title": "🥭 Adda Baastuu Dhukkuba Mango",
        "subtitle": "AI fayyadamuun dhukkuba baala mango adda baasuu",
        "intro": "Suuraa baala mango olkaa'i. Moodeelli AI haala baalichaa ni qorata.",
        "upload": "📤 Suuraa baala mango olkaa'i",
        "instructions": "Suuraa baala mango ifa ta'e olkaa'i.",
        "uploaded": "Suuraa baala mango olkaa'ame",
        "examination": "🔍 Qorannoo Baala",
        "examination_info": "Suuraa qorachuuf button armaan gadii cuqaasi.",
        "analyze": "🔍 Dhukkuba qoradhu",
        "clear": "🗑️ Suuraa haqi",
        "spinner": "Moodeelli AI suuraa qorachaa jira...",
        "completed": "✅ Qorannoon milkaa'inaan xumurame!",
        "result": "📊 Bu'aa tilmaamaa",
        "confidence": "Sadarkaa amantaa moodeelichaa",
        "disease_info": "📖 Odeeffannoo dhukkubichaa",
        "symptoms": "⚠️ Mallattoolee",
        "prevention": "🛡️ Ittisa",
        "healthy": "Baalli kun fayyaalessa (Healthy) jedhamee ramadameera. Kununsa qonnaa gaarii itti fufi.",
        "warning": "Kun tilmaama AI ti; qorannoo mirkanaa'e miti. Mirkaneessuuf ogeessa qonnaa mariisifadhu.",
        "empty": "Jalqabuuf suuraa baala mango olkaa'i.",
        "error": "Dogoggorri uumame",
        "footer": "Sirna adda baasuu dhukkuba baala mango kan AI irratti hundaa'e",
        "language": "🌐 Afaan filadhu"
    }
}


# Get selected language
selected_language = st.selectbox(
    UI_TEXT["english"]["language"],
    options=list(LANGUAGES.keys())
)

lang = LANGUAGES[selected_language]
T = UI_TEXT[lang]


# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f5faf5;
}

.main-title {
    color: #166534;
    text-align: center;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    color: #4b5563;
    text-align: center;
    font-size: 18px;
}

.result-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    border-left: 6px solid #16a34a;
    box-shadow: 0 3px 12px rgba(0,0,0,0.08);
    margin-top: 15px;
}

.section-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #6b7280;
    padding: 20px;
}

.stButton button {
    background-color: #15803d;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    padding: 10px;
}

.stButton button:hover {
    background-color: #166534;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Clear uploaded image
def clear_upload():
    st.session_state["leaf_image"] = None


# Header
st.markdown(
    f'<div class="main-title">{T["title"]}</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="subtitle">{T["subtitle"]}</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(T["intro"])

st.divider()


# Upload section
st.subheader(T["upload"])

uploaded_file = st.file_uploader(
    T["upload"],
    type=["jpg", "jpeg", "png"],
    key="leaf_image"
)
camera_image = st.camera_input(
    "📷 Take a Mango Leaf Photo"
)
image_source = uploaded_file if uploaded_file is not None else camera_image

st.caption(T["instructions"])


if image_source is not None:

    image = Image.open(image_source).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption=T["uploaded"],
            use_container_width=True
        )

    with col2:
        st.markdown(f"### {T['examination']}")
        st.write(T["examination_info"])

        predict_button = st.button(
            T["analyze"],
            type="primary",
            use_container_width=True
        )

        st.button(
            T["clear"],
            on_click=clear_upload,
            use_container_width=True
        )


    if predict_button:

        try:
            with st.spinner(T["spinner"]):

                image_source.seek(0)

                disease, confidence = predict_disease(
    image_source
)
                save_prediction(
    disease,
    confidence,
    image_source.name
)

            # Get information in selected language
            info = DISEASE_INFO[disease][lang]

            st.success(T["completed"])

            st.divider()

            # Prediction result
            st.subheader(T["result"])

            st.markdown(
                f"""
                <div class="result-card">
                    <h2 style="color:#166534;">
                        {info["name"]}
                    </h2>
                    <p>{T["confidence"]}</p>
                    <h2 style="color:#15803d;">
                        {confidence:.2f}%
                    </h2>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                max(0.0, min(float(confidence) / 100, 1.0))
            )

            st.divider()

            # Disease information
            st.subheader(T["disease_info"])

            st.markdown(
                f"""
                <div class="section-card">
                    <h3 style="color:#166534;">
                        {info["name"]}
                    </h3>
                    <p>{info["description"]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Symptoms and prevention
            col3, col4 = st.columns(2)

            with col3:
                st.markdown(f"### {T['symptoms']}")

                for symptom in info["symptoms"]:
                    st.markdown(f"- {symptom}")

            with col4:
                st.markdown(f"### {T['prevention']}")

                for prevention in info["prevention"]:
                    st.markdown(f"- {prevention}")

            # Healthy or disease warning
            if disease == "Healthy":
                st.success(T["healthy"])
            else:
                st.warning(T["warning"])

        except Exception as error:
            st.error(f"{T['error']}: {error}")

else:
    st.info(T["empty"])


# Footer
st.divider()

st.markdown(
    f"""
    <div class="footer">
        🥭 {T["title"]}<br>
        {T["footer"]}<br>
        Developed using Python, TensorFlow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)

# Prediction History

history = load_history()

st.markdown("---")

HISTORY_TITLE = {
    "english": "📋 Prediction History",
    "amharic": "📋 የቀድሞ ምርመራዎች",
    "afaan_oromo": "📋 Seenaa Qorannoo"
}

HISTORY_LABELS = {
    "english": {
        "disease": "Disease",
        "confidence": "Confidence",
        "image": "Image",
        "date": "Date"
    },
    "amharic": {
        "disease": "የበሽታ ስም",
        "confidence": "የእምነት መጠን",
        "image": "የምስል ስም",
        "date": "ቀንና ሰዓት"
    },
    "afaan_oromo": {
        "disease": "Maqaa dhukkubaa",
        "confidence": "Sadarkaa amanamummaa",
        "image": "Maqaa suuraa",
        "date": "Guyyaa fi sa'aatii"
    }
}

st.subheader(HISTORY_TITLE[lang])
search_disease = st.text_input(
    "🔍 Search by Disease Name"
)
search_date = st.date_input(
    "📅 Search by Date",
    value=None,
    format="YYYY-MM-DD"
)
if history:
    labels = HISTORY_LABELS[lang]

    filtered_history = [
    record for record in history
    if search_disease.lower() in record["disease"].lower()
    and (
        search_date is None
        or record["date"].startswith(str(search_date))
    )
]

    for record in reversed(filtered_history):
        with st.container(border=True):
            st.write(f"**{labels['disease']}:** {record['disease']}")
            st.write(f"**{labels['confidence']}:** {record['confidence']}%")
            st.write(f"**{labels['image']}:** {record['image_name']}")
            st.write(f"**{labels['date']}:** {record['date']}")

    # Download Prediction History

    csv_buffer = io.StringIO()

    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=["disease", "confidence", "image_name", "date"]
    )

    writer.writeheader()
    writer.writerows(history)

    st.download_button(
        label="📥 Download Prediction History (CSV)",
        data=csv_buffer.getvalue(),
        file_name="mango_prediction_history.csv",
        mime="text/csv"
    )

else:
    st.info("No prediction history available yet.")
if history:
    if st.button("🗑️ Clear Prediction History"):
        clear_history()
        st.success("Prediction history cleared successfully!")
        st.rerun()

# Dashboard

st.markdown("---")

DASHBOARD_TEXT = {
    "english": {
        "title": "📊 Dashboard",
        "total": "Total Predictions",
        "healthy": "Healthy Leaves",
        "diseased": "Diseased Leaves",
        "most": "Most Detected Disease",
        "none": "No predictions available yet."
    },
    "amharic": {
        "title": "📊 ዳሽቦርድ",
        "total": "ጠቅላላ ምርመራዎች",
        "healthy": "ጤናማ ቅጠሎች",
        "diseased": "የታመሙ ቅጠሎች",
        "most": "በብዛት የተገኘ በሽታ",
        "none": "እስካሁን ምንም ምርመራ የለም።"
    },
    "afaan_oromo": {
        "title": "📊 Dashboard",
        "total": "Qorannoowwan waliigalaa",
        "healthy": "Baala fayyaa",
        "diseased": "Baala dhukkubsate",
        "most": "Dhukkuba irra caalaa argame",
        "none": "Hanga ammaatti qorannoon hin jiru."
    }
}


# Dashboard

st.markdown("---")

import pandas as pd

D = DASHBOARD_TEXT[lang]

st.subheader(D["title"])

dashboard_history = load_history()

if dashboard_history:
    total = len(dashboard_history)

    healthy_count = sum(
        1 for item in dashboard_history
        if item["disease"] == "Healthy"
    )

    diseased_count = total - healthy_count

    disease_counts = {}

    for item in dashboard_history:
        disease = item["disease"]
        disease_counts[disease] = disease_counts.get(disease, 0) + 1

    most_detected = max(disease_counts, key=disease_counts.get)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(D["total"], total)

    with col2:
        st.metric(D["healthy"], healthy_count)

    with col3:
        st.metric(D["diseased"], diseased_count)

    st.write(f"**{D['most']}:** {most_detected}")

    # Disease Statistics Chart
    chart_data = pd.DataFrame(
        list(disease_counts.items()),
        columns=["Disease", "Number of Predictions"]
    )

    st.bar_chart(
        chart_data,
        x="Disease",
        y="Number of Predictions"
    )

else:
    st.info(D["none"])
