# Hugging Face Chat Interface

A clean, user-friendly Streamlit application for interacting with Hugging Face models using `huggingface_hub` InferenceClient. Perfect for quick prototyping, testing models, and building conversational AI applications.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.31.0-red.svg)

## Features

- **Simple & Intuitive**: ChatGPT-like interface for seamless interaction
- **Real-time Streaming**: Watch responses generate token by token
- **Customizable Parameters**: Adjust temperature, max tokens, and top-p
- **Conversation History**: Full context support with message history
- **Statistics Dashboard**: Track your conversation metrics
- **Export Functionality**: Download conversations as JSON
- **Secure Token Management**: Environment variable or UI-based configuration
- **Model Flexibility**: Easy switching between different Hugging Face models
- **Auto Provider Selection**: Automatic optimal provider selection for any model

## Quick Start

### Prerequisites

- Python 3.8 or higher
- A Hugging Face account and API token

### Installation

1. **Clone the repository**

```bash
git clone git@github.com:Jsnnmsc/hf-chat-interface.git
cd hf-chat-interface
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Configure your API token**

**Option A: Environment Variable (Recommended)**

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your token:

```
HF_TOKEN=your_huggingface_token_here
```

**Option B: Direct Input**

Enter your token directly in the app's sidebar after launching.

4. **Launch the application**

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`.

## Getting Your Hugging Face Token

1. Visit [Hugging Face Settings - Tokens](https://huggingface.co/settings/tokens)
2. Log in to your account
3. Click "New token" or use an existing one
4. Copy the token and paste it into your `.env` file or the app's sidebar

## Usage Guide

### Basic Chat

1. Enter your Hugging Face token in the sidebar
2. (Optional) Enter a different model name if you don't want to use the default
3. Type your message in the chat input
4. Press Enter and watch the AI respond

### Adjusting Parameters

- **Temperature** (0.0 - 2.0): Controls response randomness
  - Lower values (0.0-0.7): More focused and deterministic
  - Higher values (0.8-2.0): More creative and diverse

- **Max Tokens** (64 - 2048): Maximum response length

- **Top P** (0.0 - 1.0): Nucleus sampling for output diversity

- **Enable Streaming**: Toggle real-time response display

### Managing Conversations

- **Clear Chat**: Remove all messages and start fresh
- **Export**: Download conversation history as JSON with timestamps and metadata

## Architecture

### API Integration

The application uses the `huggingface_hub` InferenceClient for seamless integration with Hugging Face models:

```python
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
)
```

### Supported Models

Works with any Hugging Face model that supports the chat completion format. The default model is:

- `meta-llama/Llama-3.3-70B-Instruct` - Meta's Llama 3.3 70B Instruct model

**Note**: The provider is automatically selected for optimal performance. You don't need to specify it manually.

To use a different model, simply enter its identifier in the sidebar.

### Project Structure

```
hf-chat-interface/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example       # Environment variable template
├── .gitignore         # Git ignore rules
├── LICENSE            # MIT License
└── README.md          # This file
```

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HF_TOKEN` | Your Hugging Face API token | Yes |

### Configuration Options

Edit these constants in `app.py` to change defaults:

```python
DEFAULT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"  # Model name
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 512
DEFAULT_TOP_P = 0.9
DEFAULT_STREAMING = True
```

## Example Code

### Basic API Usage

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
)

completion = client.chat.completions.create(
    model="meta-llama/Llama-3.3-70B-Instruct",
    messages=[
        {"role": "user", "content": "What is the capital of France?"}
    ],
)

print(completion.choices[0].message.content)
```

### Streaming Example

```python
stream = client.chat.completions.create(
    model="meta-llama/Llama-3.3-70B-Instruct",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="")
```

## Troubleshooting

### Common Issues

**Issue**: Import errors or missing modules

**Solution**: Update the huggingface_hub package:
```bash
pip install --upgrade huggingface_hub
```

**Issue**: "401 Unauthorized"

**Solution**: Verify your Hugging Face token is correct and has not expired.

**Issue**: "404 Not Found"

**Solution**: Check that the model name is correct and available on Hugging Face.

**Issue**: Rate limiting errors

**Solution**: Wait a few moments before retrying, or upgrade your Hugging Face plan.

### Debug Mode

Run Streamlit in debug mode for detailed error messages:

```bash
streamlit run app.py --logger.level=debug
```

## Dependencies

- `streamlit>=1.31.0` - Web UI framework
- `huggingface_hub>=0.20.0` - Hugging Face Inference Client
- `python-dotenv>=1.0.0` - Environment variable management
- `requests>=2.31.0` - HTTP library

### Development Setup

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for providing the inference API and `huggingface_hub` library
- [Streamlit](https://streamlit.io/) for the amazing web framework

## Links

- [Hugging Face Documentation](https://huggingface.co/docs)
- [Hugging Face Hub Documentation](https://huggingface.co/docs/huggingface_hub)
- [Streamlit Documentation](https://docs.streamlit.io/)

## Contact

For questions, issues, or suggestions, please open an issue on GitHub.
