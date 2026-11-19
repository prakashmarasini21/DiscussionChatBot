
import streamlit as st
import os
from google import genai

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Academic Discussion Assistant",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------
# GEMINI API CONFIGURATION
# --------------------------------

API_KEY = os.getenv("GEMINI_API_KEY")

st.title("🎓 AI Academic Discussion Assistant")

st.caption(
    "Artificial Intelligence & Machine Learning"
)

st.write(
    "Generate, review, edit, and prepare academic discussion "
    "responses for your Canvas practice discussion forum."
)

if not API_KEY:
    st.error("Gemini API key not found. Please configure your API key.")
    st.stop()

client = genai.Client(api_key=API_KEY)

# Model selection
MODEL = "gemini-3.5-flash"

# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "draft" not in st.session_state:
    st.session_state.draft = ""

if "question" not in st.session_state:
    st.session_state.question = ""

if "approved" not in st.session_state:
    st.session_state.approved = False

# --------------------------------
# SIDEBAR SETTINGS
# --------------------------------

with st.sidebar:

    st.header("⚙️ Response Settings")

    response_length = st.selectbox(
        "Select Response Length",
        [
            "75–100 words",
            "100–150 words",
            "150–250 words"
        ],
        index=2
    )

    response_style = st.selectbox(
        "Select Response Style",
        [
            "Academic",
            "Professional",
            "Normal"
        ]
    )

    st.divider()

    st.subheader("About This Chatbot")

    st.write(
        "This AI chatbot uses a pretrained neural-network-based "
        "language model to understand discussion questions and "
        "generate meaningful academic responses."
    )

    st.caption("Powered by Google Gemini AI")

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.draft = ""
        st.session_state.question = ""
        st.session_state.approved = False

        st.rerun()

# --------------------------------
# STEP 1: DISCUSSION QUESTION
# --------------------------------

st.subheader("📝 Step 1: Enter Discussion Question")

question = st.text_area(
    "Canvas Discussion Prompt",
    value=st.session_state.question,
    placeholder=(
        "Example: How is artificial intelligence "
        "helping students in research papers?"
    ),
    height=120
)

# --------------------------------
# STEP 2: GENERATE RESPONSE
# --------------------------------

if st.button(
    "✨ Generate Discussion Response",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning("Please enter a discussion question.")

    else:

        st.session_state.question = question
        st.session_state.approved = False

        prompt = f"""
        You are an AI Academic Discussion Assistant.

        Your task is to analyze and answer a college-level
        discussion question.

        DISCUSSION QUESTION:
        {question}

        RESPONSE LENGTH:
        Write between {response_length}.

        RESPONSE STYLE:
        Use a {response_style} writing style.

        INSTRUCTIONS:

        1. Identify the main topic of the question.
        2. Answer the question directly.
        3. Provide a clear and logical explanation.
        4. Include supporting arguments.
        5. Provide a relevant example when appropriate.
        6. Maintain accuracy and relevance.
        7. Use understandable language.
        8. Avoid unnecessary repetition.
        9. Do not invent sources or references.
        10. Follow the selected word limit.
        11. Make the response appropriate for a college
            discussion forum.

        Generate only the discussion response.
        """

        with st.spinner(
            "Analyzing your question and generating a response..."
        ):

            try:

                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt
                )

                answer = response.text or ""

                if not answer.strip():
                    st.error("The AI returned an empty response.")

                else:

                    st.session_state.draft = answer
                    st.session_state.approved = False

                    st.session_state.messages.append({
                        "question": question,
                        "response": answer
                    })

                    st.success(
                        "Discussion response generated successfully!"
                    )

            except Exception as e:

                st.error(f"Error generating response: {e}")

# --------------------------------
# DISPLAY GENERATED RESPONSE
# --------------------------------

if st.session_state.draft:

    st.divider()

    st.subheader("🤖 Step 2: AI-Generated Response")

    st.markdown(st.session_state.draft)

    word_count = len(st.session_state.draft.split())

    st.caption(
        f"Approximate Word Count: {word_count}"
    )

    # --------------------------------
    # STEP 3: EDIT RESPONSE
    # --------------------------------

    st.divider()

    st.subheader("✏️ Step 3: Review and Edit Response")

    edited_response = st.text_area(
        "Edit your response below:",
        value=st.session_state.draft,
        height=250,
        key="edited_response"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "💾 Save Edited Response",
            use_container_width=True
        ):

            st.session_state.draft = edited_response
            st.session_state.approved = False

            st.success("Your edited response has been saved.")

            st.rerun()

    with col2:

        if st.button(
            "🔄 Regenerate Response",
            use_container_width=True
        ):

            st.session_state.draft = ""
            st.session_state.approved = False

            st.rerun()

    # --------------------------------
    # STEP 4: APPROVE RESPONSE
    # --------------------------------

    st.divider()

    st.subheader("✅ Step 4: Approve Response")

    st.warning(
        "Review your response for accuracy, relevance, "
        "and academic integrity before approving it."
    )

    if st.button(
        "Approve Response",
        type="primary",
        use_container_width=True
    ):

        st.session_state.draft = edited_response
        st.session_state.approved = True

        st.success(
            "Your response has been approved for Canvas transfer."
        )

    # --------------------------------
    # STEP 5: CANVAS TRANSFER
    # --------------------------------

    if st.session_state.approved:

        st.divider()

        st.subheader("📋 Step 5: Prepare for Canvas")

        st.success(
            "Your approved response is ready to copy."
        )

        st.text_area(
            "Approved Canvas Response",
            value=st.session_state.draft,
            height=200
        )

        st.caption(
            "Copy the response below and paste it into your "
            "instructor-designated Canvas practice discussion."
        )

        st.code(
            st.session_state.draft,
            language=None
        )

        st.info(
            "This prototype uses manual copy-and-paste. "
            "Review and submit your response in Canvas yourself."
        )

# --------------------------------
# PREVIOUS DISCUSSION HISTORY
# --------------------------------

st.divider()

st.subheader("📚 Previous Discussion Questions")

if st.session_state.messages:

    for index, item in enumerate(
        reversed(st.session_state.messages),
        start=1
    ):

        with st.expander(f"Discussion Question {index}"):

            st.markdown("**Question:**")
            st.write(item["question"])

            st.markdown("**Generated Response:**")
            st.write(item["response"])

else:

    st.caption(
        "Your previous discussion questions will appear here."
    )

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "AI Academic Discussion Assistant | "
    "Human Review and Approval Required"
)
