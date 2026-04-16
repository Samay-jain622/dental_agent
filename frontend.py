import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from workflow import dental_graph
import uuid

st.set_page_config(page_title="Dental Chatbot", layout="centered")

st.title("🦷 Dental Appointment Assistant")

# -------------------------------
# Session State Initialization
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# -------------------------------
# Display Chat History
# -------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# -------------------------------
# Helper: Extract Final AI Message
# -------------------------------
def get_final_response(messages):
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            content = msg.content.strip()

            # 🚨 Remove JSON if accidentally present
            if content.startswith("{") and "}" in content:
                try:
                    content = content.split("}", 1)[1].strip()
                except:
                    continue

            # Skip pure JSON
            if content.startswith("{") and "intent" in content:
                continue

            return content
    return "No response generated."

# -------------------------------
# User Input
# -------------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    # Save + display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }

    # -------------------------------
    # Invoke Graph (NO STREAMING)
    # -------------------------------
    response = dental_graph.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=CONFIG
    )

    final_output = get_final_response(response["messages"])

    # Display assistant response
    with st.chat_message("assistant"):
        st.write(final_output)

    # Save response
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_output
    })

# -------------------------------
# Clear Chat Button
# -------------------------------
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())