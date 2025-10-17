"""
Hugging Face Inference Chat Interface
A Streamlit application for interacting with Hugging Face models using InferenceClient
"""

import streamlit as st
import json
import os
from datetime import datetime
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Hugging Face Chat Interface",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("HF_TOKEN", "")

# Hugging Face API configuration
DEFAULT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# Default parameter values
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 512
DEFAULT_TOP_P = 0.9
DEFAULT_STREAMING = True

def get_inference_client(api_key: str) -> InferenceClient:
    """
    Create Hugging Face InferenceClient with auto provider selection

    Args:
        api_key: Hugging Face API token

    Returns:
        InferenceClient instance configured with auto provider
    """
    return InferenceClient(
        provider="auto",
        api_key=api_key,
    )

def send_chat_request(messages: list, api_key: str, **kwargs):
    """
    Send chat completion request to Hugging Face

    Args:
        messages: List of chat messages
        api_key: Hugging Face API token
        **kwargs: Additional parameters (model, temperature, max_tokens, top_p)

    Returns:
        Chat completion response or error dict
    """
    try:
        client = get_inference_client(api_key)

        completion = client.chat.completions.create(
            model=kwargs.get("model", DEFAULT_MODEL),
            messages=messages,
            temperature=kwargs.get("temperature", DEFAULT_TEMPERATURE),
            max_tokens=kwargs.get("max_tokens", DEFAULT_MAX_TOKENS),
            top_p=kwargs.get("top_p", DEFAULT_TOP_P),
            stream=False,
        )

        return completion

    except Exception as e:
        return {"error": str(e)}

def stream_chat_request(messages: list, api_key: str, **kwargs):
    """
    Send streaming chat completion request to Hugging Face

    Args:
        messages: List of chat messages
        api_key: Hugging Face API token
        **kwargs: Additional parameters (model, temperature, max_tokens, top_p)

    Returns:
        Streaming response or error dict
    """
    try:
        client = get_inference_client(api_key)

        stream = client.chat.completions.create(
            model=kwargs.get("model", DEFAULT_MODEL),
            messages=messages,
            temperature=kwargs.get("temperature", DEFAULT_TEMPERATURE),
            max_tokens=kwargs.get("max_tokens", DEFAULT_MAX_TOKENS),
            top_p=kwargs.get("top_p", DEFAULT_TOP_P),
            stream=True,
        )

        return stream

    except Exception as e:
        return {"error": str(e)}

def stream_response(stream, placeholder):
    """
    Display streaming response in real-time

    Args:
        stream: Streaming response from API
        placeholder: Streamlit placeholder for displaying content

    Returns:
        Complete response text
    """
    full_response = ""

    try:
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                full_response += content
                placeholder.markdown(full_response + "▌")

        placeholder.markdown(full_response)
        return full_response

    except Exception as e:
        error_msg = f"Streaming error: {str(e)}"
        placeholder.error(error_msg)
        return error_msg

# Sidebar configuration
with st.sidebar:
    st.title("Settings")

    # API Key input
    st.subheader("API Authentication")
    api_key_input = st.text_input(
        "Hugging Face Token",
        value=st.session_state.api_key,
        type="password",
        help="Enter your Hugging Face API token (HF_TOKEN)"
    )

    if api_key_input:
        st.session_state.api_key = api_key_input
        st.success("API Token configured")
    else:
        st.warning("Please enter your Hugging Face Token")

    st.divider()

    # Model selection
    st.subheader("Model Configuration")

    model_name = st.text_input(
        "Model Name",
        value=DEFAULT_MODEL,
        help="Copy and paste model identifier from Hugging Face (e.g., meta-llama/Meta-Llama-3.1-8B-Instruct)",
        placeholder="organization/model-name"
    )

    if model_name:
        st.caption(f"[View on Hugging Face](https://huggingface.co/{model_name})")
        st.info("Provider will be automatically selected for optimal performance")

    st.divider()

    # Model parameters
    st.subheader("Model Parameters")

    # Add preset parameter configurations
    param_preset = st.selectbox(
        "Parameter Preset",
        options=["Balanced (Default)", "Creative", "Precise", "Custom"],
        index=0,
        help="Quick parameter configurations for different use cases"
    )

    # Set parameter values based on preset
    if param_preset == "Balanced (Default)":
        default_temp = DEFAULT_TEMPERATURE
        default_tokens = DEFAULT_MAX_TOKENS
        default_top_p = DEFAULT_TOP_P
    elif param_preset == "Creative":
        default_temp = 0.9
        default_tokens = 1024
        default_top_p = 0.95
    elif param_preset == "Precise":
        default_temp = 0.3
        default_tokens = 512
        default_top_p = 0.85
    else:  # Custom
        default_temp = DEFAULT_TEMPERATURE
        default_tokens = DEFAULT_MAX_TOKENS
        default_top_p = DEFAULT_TOP_P

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=default_temp,
        step=0.1,
        help="Controls randomness. Lower values make output more deterministic.",
        disabled=(param_preset != "Custom")
    )

    max_tokens = st.slider(
        "Max Tokens",
        min_value=64,
        max_value=2048,
        value=default_tokens,
        step=64,
        help="Maximum number of tokens to generate",
        disabled=(param_preset != "Custom")
    )

    top_p = st.slider(
        "Top P",
        min_value=0.0,
        max_value=1.0,
        value=default_top_p,
        step=0.05,
        help="Nucleus sampling parameter for output diversity",
        disabled=(param_preset != "Custom")
    )

    enable_streaming = st.checkbox(
        "Enable Streaming",
        value=DEFAULT_STREAMING,
        help="Display response in real-time (recommended)"
    )

    st.divider()

    # Conversation management
    st.subheader("Conversation Management")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col2:
        if st.button("Export", use_container_width=True):
            if st.session_state.messages:
                conversation_data = {
                    "timestamp": datetime.now().isoformat(),
                    "model": model_name,
                    "messages": st.session_state.messages
                }
                st.download_button(
                    label="Download JSON",
                    data=json.dumps(conversation_data, ensure_ascii=False, indent=2),
                    file_name=f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )

    # Display conversation statistics
    if st.session_state.messages:
        st.divider()
        st.subheader("Statistics")
        user_msgs = len([m for m in st.session_state.messages if m["role"] == "user"])
        assistant_msgs = len([m for m in st.session_state.messages if m["role"] == "assistant"])
        st.metric("User Messages", user_msgs)
        st.metric("Assistant Responses", assistant_msgs)

# Main content area
st.title("Hugging Face Chat Interface")
st.caption(f"Using model: {model_name}")

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "timestamp" in message:
            st.caption(f"{message['timestamp']}")

# Chat input
if prompt := st.chat_input("Type your message here..."):
    # Check API Key
    if not st.session_state.api_key:
        st.error("Please enter your Hugging Face Token in the sidebar")
        st.stop()

    # Add user message
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    user_message = {
        "role": "user",
        "content": prompt,
        "timestamp": timestamp
    }
    st.session_state.messages.append(user_message)

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
        st.caption(f"{timestamp}")

    # Display assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()

        # Prepare message history (without timestamps)
        messages_for_api = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
            if m["role"] in ["user", "assistant"]
        ]

        response_text = ""

        if enable_streaming:
            # Streaming mode
            with st.spinner("Generating response..."):
                stream = stream_chat_request(
                    messages=messages_for_api,
                    api_key=st.session_state.api_key,
                    model=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )

            if isinstance(stream, dict) and "error" in stream:
                error_msg = f"Error: {stream['error']}"
                message_placeholder.error(error_msg)
                response_text = error_msg
            else:
                response_text = stream_response(stream, message_placeholder)
        else:
            # Non-streaming mode
            with st.spinner("Processing request..."):
                completion = send_chat_request(
                    messages=messages_for_api,
                    api_key=st.session_state.api_key,
                    model=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )

            if isinstance(completion, dict) and "error" in completion:
                error_msg = f"Error: {completion['error']}"
                message_placeholder.error(error_msg)
                response_text = error_msg
            else:
                response_text = completion.choices[0].message.content
                message_placeholder.markdown(response_text)

        # Add timestamp
        response_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.caption(f"{response_timestamp}")

        # Save assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "timestamp": response_timestamp
        })

# Footer
st.divider()
st.caption(f"Powered by Hugging Face Inference API | Model: {model_name}")
