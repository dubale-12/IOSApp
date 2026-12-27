
import streamlit as st
import csv
import io
import requests
import json
from datetime import datetime
from PIL import Image

from api_client import predict_with_api
from disease_info import DISEASE_INFO
from history import save_prediction, load_history, clear_history
from pdf_report import create_prediction_pdf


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
        "warning": "This is an  prediction, not a confirmed diagnosis. Consult an agricultural expert for verification.",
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
        "warning": "ይህ  ግምት ነው፤ የተረጋገጠ ምርመራ አይደለም። ለማረጋገጥ ከግብርና ባለሙያ ጋር ይማከሩ።",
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
        "warning": "Kun tilmaama dha; qorannoo mirkanaa'e miti. Mirkaneessuuf ogeessa qonnaa mariisifadhu.",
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
# Theme Selection
theme = st.sidebar.radio(
    "🎨 Choose Theme",
    ["Light Mode", "Dark Mode"],
    key="app_theme"
)
# Light and Dark Mode Styling
if theme == "Dark Mode":
    st.markdown("""
        <style>
        .stApp {
            background-color: #111827;
            color: #f9fafb;
        }

        [data-testid="stSidebar"] {
            background-color: #1f2937;
        }

        .stMarkdown, p, label, h1, h2, h3 {
            color: #f9fafb;
        }

        .stTextInput input,
        .stSelectbox div,
        .stDateInput input {
            background-color: #374151;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
        <style>
        .stApp {
            background-color: #ffffff;
            color: #111827;
        }

        [data-testid="stSidebar"] {
            background-color: #f3f4f6;
        }
        </style>
    """, unsafe_allow_html=True)
    # API Monitoring Function
def check_api_status():

    API_HEALTH_URL = "http://127.0.0.1:8000/health"

    try:
        response = requests.get(API_HEALTH_URL, timeout=5)

        if response.status_code == 200:
            return response.json()

        return None

    except requests.exceptions.RequestException:
        return None
# Sidebar Navigation
st.sidebar.title("🥭 Mango Disease Classifier")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Classification",
        "Disease Library",
        "History",
        "Dashboard",
        "About",
        "API Monitoring",
        "Admin Dashboard",
        "Contact & Feedback",
        "Image Comparison"
    ]
)
# Save Feedback Function
def save_feedback(name, email, category, message):

    feedback_file = "feedback.json"

    try:
        with open(feedback_file, "r", encoding="utf-8") as file:
            feedback_data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        feedback_data = []

    feedback_data.append({
        "name": name,
        "email": email,
        "category": category,
        "message": message,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    with open(feedback_file, "w", encoding="utf-8") as file:
        json.dump(feedback_data, file, indent=4, ensure_ascii=False)
        # Load Feedback Function
def load_feedback():

    feedback_file = "feedback.json"

    try:
        with open(feedback_file, "r", encoding="utf-8") as file:
            feedback_data = json.load(file)

        return feedback_data

    except (FileNotFoundError, json.JSONDecodeError):
        return []
    # Save Admin Response
def save_admin_response(feedback_index, response):

    feedback_file = "feedback.json"

    try:
        with open(feedback_file, "r", encoding="utf-8") as file:
            feedback_data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        feedback_data = []

    if 0 <= feedback_index < len(feedback_data):

        feedback_data[feedback_index]["admin_response"] = response
        feedback_data[feedback_index]["response_date"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        with open(feedback_file, "w", encoding="utf-8") as file:
            json.dump(
                feedback_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        return True

    return False
        # Image Comparison Page
if page == "Image Comparison":

    st.title("🖼️ Mango Leaf Image Comparison")

    st.write(
        "Upload two mango leaf images to compare their AI predictions."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("First Image")
        image1 = st.file_uploader(
            "Upload First Mango Leaf",
            type=["jpg", "jpeg", "png"],
            key="comparison_image1"
        )

        if image1:
            st.image(image1, caption="First Mango Leaf", use_container_width=True)

    with col2:
        st.subheader("Second Image")
        image2 = st.file_uploader(
            "Upload Second Mango Leaf",
            type=["jpg", "jpeg", "png"],
            key="comparison_image2"
        )

        if image2:
            st.image(image2, caption="Second Mango Leaf", use_container_width=True)
    if image1 and image2 and st.button("?? Compare Images", type="primary"):
        with st.spinner("Analyzing both mango leaf images..."):
            try:
                disease1, confidence1, top1 = predict_with_api(image1)
                disease2, confidence2, top2 = predict_with_api(image2)

                st.subheader("?? Comparison Results")
                col1, col2 = st.columns(2)

                with col1:
                    st.success("First Image Result")
                    st.write(f"**Disease:** {disease1}")
                    st.write(f"**Confidence:** {confidence1:.2f}%")

                with col2:
                    st.success("Second Image Result")
                    st.write(f"**Disease:** {disease2}")
                    st.write(f"**Confidence:** {confidence2:.2f}%")

                if disease1 == disease2:
                    st.info("Both images have the same predicted disease.")
                else:
                    st.warning("The images have different predicted diseases.")

            except Exception as error:
                st.error(f"Comparison failed: {error}")
    st.stop()

# Contact & Feedback Page
if page == "Contact & Feedback":

    st.title("📩 Contact & Feedback")

    st.write(
        "Share your feedback, questions, or report a problem."
    )

    with st.form("feedback_form"):

        name = st.text_input("Your Name")
        email = st.text_input("Email Address")

        category = st.selectbox(
            "Feedback Category",
            [
                "General Feedback",
                "Question",
                "Report a Problem",
                "Suggestion"
            ]
        )

        message = st.text_area("Your Message")

        submitted = st.form_submit_button("Submit Feedback")

    if submitted:

        if not name.strip() or not message.strip():

            st.warning("Please enter your name and message.")

        else:

            save_feedback(
                name,
                email,
                category,
                message
            )

            st.success(
                "Thank you! Your feedback has been saved successfully."
            )

    # View Admin Responses
    st.divider()
    st.subheader("📬 Admin Responses")

    feedback_records = load_feedback()

    user_email = st.text_input(
        "Enter your email to check responses",
        key="check_response_email"
    )

    if st.button("Check My Responses"):

        if not user_email.strip():

            st.warning("Please enter your email address.")

        else:

            matched_feedback = [
                item for item in feedback_records
                if item.get("email", "").strip().lower()
                == user_email.strip().lower()
                and item.get("admin_response", "").strip()
            ]

            if matched_feedback:

                for index, item in enumerate(matched_feedback, 1):

                    st.success(f"Response {index}")

                    st.write("**Your Message:**")
                    st.write(item.get("message", ""))

                    st.write("**Admin Response:**")
                    st.info(item.get("admin_response", ""))

                    st.caption(
                        "Response Date: "
                        + item.get("response_date", "N/A")
                    )

            else:

                st.info(
                    "No admin responses found for this email yet."
                )

    st.stop()

# Admin Dashboard Page
if page == "Admin Dashboard":

    st.title("🔐 Admin Dashboard")

    st.write("Administrator access only.")

    if "admin_logged_in" not in st.session_state:
        st.session_state.admin_logged_in = False

    if not st.session_state.admin_logged_in:

        password = st.text_input(
            "Enter Admin Password",
            type="password"
        )

        if st.button("Login", type="primary"):

            if password == st.secrets["ADMIN_PASSWORD"]:
                st.session_state.admin_logged_in = True
                st.success("Login successful!")
                st.rerun()

            else:
                st.error("Incorrect password!")

        st.stop()

    # User Feedback Management
    # Admin Dashboard Content
    st.success("Welcome, Administrator!")

    admin_history = load_history()

    total = len(admin_history)

    healthy = sum(
        1 for item in admin_history
        if item.get("disease") == "Healthy"
    )

    diseased = total - healthy

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total)
    col2.metric("Healthy Leaves", healthy)
    col3.metric("Diseased Leaves", diseased)

    st.subheader("📊 Disease Statistics")

    disease_counts = {}

    for item in admin_history:
        disease = item.get("disease", "Unknown")
        disease_counts[disease] = disease_counts.get(disease, 0) + 1

    if disease_counts:
        st.bar_chart(disease_counts)
    else:
        st.info("No prediction records available.")

    # User Feedback Management
    st.divider()
    st.subheader("📩 User Feedback")

    feedback_data = load_feedback()
    st.metric("Total Feedback", len(feedback_data))

    if feedback_data:
        for index in range(len(feedback_data) - 1, -1, -1):
            feedback = feedback_data[index]

            with st.expander(
                f"Feedback {len(feedback_data) - index} - "
                f"{feedback.get('category', 'General')}"
            ):
                st.write("**Name:**", feedback.get("name", "N/A"))
                st.write("**Email:**", feedback.get("email", "N/A"))
                st.write("**Category:**", feedback.get("category", "N/A"))
                st.write("**Message:**", feedback.get("message", "N/A"))
                st.write("**Date:**", feedback.get("date", "N/A"))

                st.divider()
                st.write("### Admin Response")

                old_response = feedback.get("admin_response", "")

                response = st.text_area(
                    "Write your response",
                    value=old_response,
                    key=f"admin_response_{index}"
                )

                if st.button(
                    "Send Response",
                    key=f"send_response_{index}",
                    type="primary"
                ):
                    if response.strip():
                        if save_admin_response(index, response.strip()):
                            st.success("Response saved successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to save response.")
                    else:
                        st.warning("Please write a response first.")

                if old_response:
                    st.info(f"Previous Response: {old_response}")
                    st.caption(
                        "Response Date: "
                        + feedback.get("response_date", "N/A")
                    )
    else:
        st.info("No feedback submitted yet.")

    st.subheader("📡 API Status")

    api_data = check_api_status()

    if api_data:
        st.success("API ONLINE")
    else:
        st.error("API OFFLINE")

    if st.button("Logout"):
        st.session_state.admin_logged_in = False
        st.rerun()

    st.stop()
# API Monitoring Page
if page == "API Monitoring":

    st.title("📡 API Monitoring")

    st.write("Monitor the Mango Disease Classifier API.")

    api_data = check_api_status()

    if api_data:

        st.success("API Status: ONLINE")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("API Status", api_data["status"])

        with col2:
            st.metric("API Version", api_data["version"])

        if api_data["model_loaded"]:
            st.success("AI Model: Loaded")
        else:
            st.error("AI Model: Not Loaded")

        st.info(api_data["api_name"])

    else:
        st.error("API Status: OFFLINE")
        st.warning(
            "Please start the FastAPI server to connect."
        )

    if st.button("🔄 Refresh API Status"):
        st.rerun()

    st.stop()
# About Page
if page == "About":

    st.title("ℹ️ About Mango Disease Classifier")

    st.write("""
    **Mango Disease Classifier** is an AI-powered
    application designed to identify mango leaf diseases
    from uploaded or captured images.

    ### Main Technologies
    - Python
    - TensorFlow / Keras
    - MobileNetV2
    - FastAPI
    - Streamlit

    ### Supported Languages
    - English
    - Amharic
    - Afaan Oromoo

    ### Supported Classes
    - Anthracnose
    - Bacterial Canker
    - Cutting Weevil
    - Die Back
    - Gall Midge
    - Healthy
    - Powdery Mildew
    - Sooty Mould

    ### Important Notice
    AI predictions are estimates, not confirmed diagnoses.
    Consult an agricultural expert for verification.
    """)

    st.stop()
    # API Monitoring Page
if page == "API Monitoring":

    st.title("📡 API Monitoring")

    st.write("Monitor the Mango Disease Classifier API.")

    api_data = check_api_status()

    if api_data:

        st.success("API Status: ONLINE")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("API Status", api_data["status"])

        with col2:
            st.metric("API Version", api_data["version"])

        if api_data["model_loaded"]:
            st.success("AI Model: Loaded")
        else:
            st.error("AI Model: Not Loaded")

        st.info(api_data["api_name"])

    else:
        st.error("API Status: OFFLINE")
        st.warning(
            "Please start the FastAPI server to connect."
        )

    if st.button("🔄 Refresh API Status"):
        st.rerun()

    st.stop()
# Disease Library Page
if page == "Disease Library":

    st.title("📚 Mango Disease Library")

    st.info(
        "Learn about the 8 mango leaf disease classes "
        "supported by this AI classifier."
    )

    
if page == "Disease Library":

    st.title("📚 Mango Disease Library")

    st.info(
        "Learn about the 8 mango leaf disease classes "
        "supported by this AI classifier."
    )

    for disease_name, translations in DISEASE_INFO.items():
        # Ignore malformed top-level metadata entries (for example, a stray
        # "treatment" list) so only disease records are rendered here.
        if not isinstance(translations, dict) or lang not in translations:
            continue

        info = translations[lang]

        with st.expander(info["name"]):

            st.markdown("### Description")
            st.write(info["description"])

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### ⚠️ Symptoms")

                for symptom in info["symptoms"]:
                    st.markdown(f"- {symptom}")

            with col2:
                st.markdown("### 🛡️ Prevention")

                for prevention in info["prevention"]:
                    st.markdown(f"- {prevention}")

            st.divider()

            st.markdown("### 💊 Treatment")

            for treatment in info.get("treatment", []):
                st.markdown(f"- {treatment}")

    st.stop()

# Clear uploaded image
def clear_upload():
    pass

# Home Page
if page == "Home":

    st.title("🏠 Welcome to Mango Disease Classifier")

    st.write(
        "An AI-powered system for detecting mango leaf diseases."
    )

    st.info(
        "Use the sidebar to classify mango leaves "
        "or explore the Disease Library."
    )

    st.subheader("🌿 Supported Disease Classes")

    st.write("This system recognizes 8 classes of mango leaves:")

    for disease_name, translations in DISEASE_INFO.items():
        if isinstance(translations, dict) and lang in translations:
            st.write(f"- {translations[lang]['name']}")

    st.stop()


# Classification Page
if page == "Classification":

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

                    disease, confidence, top_predictions = predict_with_api(image_source)

                    save_prediction(
                        disease,
                        confidence,
                        image_source.name
                    )

                # Get information in selected language
                info = DISEASE_INFO[disease][lang]

                st.success(T["completed"])
                st.divider()
                st.subheader(T["result"])

                st.markdown(
                    f"""
                    <div class="result-card">
                        <h2 style="color:#166534;">{info["name"]}</h2>
                        <p>{T["confidence"]}</p>
                        <h2 style="color:#15803d;">{confidence:.2f}%</h2>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(
                    max(0.0, min(float(confidence) / 100, 1.0))
                )

                # Top 3 Predictions
                st.subheader("🏆 Top 3 Predictions")

                for index, prediction in enumerate(top_predictions, start=1):
                    st.write(
                        f"{index}. {prediction['disease']} "
                        f"- {prediction['confidence']:.2f}%"
                    )

                    st.progress(
                        max(
                            0.0,
                            min(float(prediction["confidence"]) / 100, 1.0)
                        )
                    )
                # Prediction Sharing
                st.subheader("📤 Share Prediction")

                share_text = "🥭 Mango Disease Classification Result\n\n"

                for index, prediction in enumerate(top_predictions, start=1):
                    share_text += (
                        f"{index}. {prediction['disease']} "
                        f"- {prediction['confidence']:.2f}%\n"
                    )

                st.text_area(
                    "Prediction Result",
                    value=share_text,
                    height=150
                )

                st.download_button(
                    label="📥 Download Prediction Result",
                    data=share_text,
                    file_name="mango_prediction_result.txt",
                    mime="text/plain"
                )

                # Generate PDF Report
                pdf_file = create_prediction_pdf(
                    disease,
                    confidence,
                    image_source.name,
                    info
                )

                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_file,
                    file_name="mango_disease_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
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
                # Treatment Recommendation
                st.divider()

                st.markdown("### 💊 Treatment Recommendation")

                for treatment in info.get("treatment", []):
                    st.markdown(f"- {treatment}")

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

#if page != "History":
#st.stop()
# Show History and Dashboard Pages
if page == "Classification":
    st.stop()

if page not in ["History", "Dashboard"]:
    st.stop()


# Prediction History
if page == "History":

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

        if st.button("🗑️ Clear Prediction History"):
            clear_history()
            st.success("Prediction history cleared successfully!")
            st.rerun()

    else:
        st.info("No prediction history available yet.")

    st.stop()

# Dashboard text and metrics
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



import pandas as pd

D = DASHBOARD_TEXT[lang]

if page == "Dashboard":
    st.subheader(D["title"])
    dashboard_history = load_history()

    if dashboard_history:
        total = len(dashboard_history)
        healthy_count = sum(
            1 for item in dashboard_history if item["disease"] == "Healthy"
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
        chart_data = pd.DataFrame(
            list(disease_counts.items()),
            columns=["Disease", "Number of Predictions"]
        )
        st.bar_chart(chart_data, x="Disease", y="Number of Predictions")
    else:
        st.info(D["none"])
