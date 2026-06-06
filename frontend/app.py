# frontend/app.py
import streamlit as st
import requests

st.set_page_config(page_title="Domain Knowledge Co-Pilot", page_icon="🤖", layout="centered")

st.title("📚 Domain Knowledge Co-Pilot")
st.subheader("RAG Engine over Private Documents")
st.write("---")

# Initialize chat history session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input Box
if user_query := st.chat_input("Ask something about your uploaded dataset..."):
    # Display user query instantly
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Call Backend API
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        response_placeholder.markdown("🔍 *Scanning Knowledge Graph...*")
        
        try:
            backend_url = "http://localhost:8000/ask" # Change to cloud URL when deployed
            api_response = requests.post(backend_url, json={"question": user_query})
            
            if api_response.status_code == 200:
                answer = api_response.json().get("answer", "No answer found.")
                response_placeholder.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                response_placeholder.error(f"Error from server: {api_response.text}")
        except Exception as e:
            response_placeholder.error(f"Could not connect to backend server: {str(e)}")