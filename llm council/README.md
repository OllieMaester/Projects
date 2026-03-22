\# 🏛️ LLM Council



A multi-model AI deliberation system inspired by Andrej Karpathy's llm-council. Features conversation history, voice input, and support for 15+ local and cloud-based LLMs.



\## ✨ Features



\- 🤖 \*\*Multi-Model Council\*\* - Get perspectives from multiple AI models

\- 📊 \*\*3-Stage Deliberation\*\* - Individual responses → Peer review → Chairman synthesis

\- 💬 \*\*Conversation History\*\* - ChatGPT-style multi-turn conversations

\- 🎤 \*\*Voice Input\*\* - Ask questions by speaking

\- 🔄 \*\*Context Awareness\*\* - Remembers previous discussion

\- 💾 \*\*SQLite Database\*\* - Persistent conversation storage

\- 🎯 \*\*Multiple Presets\*\* - local\_only, high\_quality, coding, research, etc.

\- 🌐 \*\*Mix of Local \& API Models\*\* - Use free APIs or run locally on GPU

\- ⚡ \*\*GPU Optimized\*\* - Configured for NVIDIA GPUs (tested on RTX 3070 Ti)



\## 🎬 Quick Demo

```bash

\# Interactive mode with voice

python council\_voice.py



\# Ask a question

💬 You: Should I learn Rust or Go?

\[Council deliberates with 4+ models...]



\# Voice input

💬 You: /voice

🎤 Recording...

\[Speak your question]

```



\## 📋 Supported Models



\### Local Models (via Ollama)

\- Qwen 2.5 7B/8B (math, reasoning)

\- DeepSeek R1 8B (advanced reasoning)

\- Mistral 7B (balanced)

\- Mixtral 8x7B (high quality)

\- Llama 3.1/3.3 8B (general)

\- CodeLlama/Qwen Coder (programming)

\- Gemma 2 9B (Google)



\### API Models (Free Tiers Available)

\- \*\*Groq\*\* - Llama 3.3 70B (300+ tokens/sec!)

\- \*\*Google AI Studio\*\* - Gemini 2.0 Flash, Gemini Pro

\- \*\*Together AI\*\* - Llama, Mixtral, DeepSeek

\- \*\*OpenRouter\*\* - Claude, GPT-4, and more

\- \*\*HuggingFace\*\* - 300+ models



\## 🚀 Installation



\### Prerequisites

\- Python 3.10+

\- NVIDIA GPU (optional, for local models)

\- Microphone (optional, for voice input)



\### Step 1: Clone Repository

```bash

git clone https://github.com/YOUR\_USERNAME/llm\_council.git

cd llm\_council

```



\### Step 2: Install Dependencies

```bash

pip install -r requirements.txt

```



\### Step 3: Install Ollama (for local models)

```bash

\# Windows

winget install Ollama.Ollama



\# Linux

curl -fsSL https://ollama.com/install.sh | sh



\# Mac

brew install ollama

```



\### Step 4: Download Models

```bash

\# Download recommended models

ollama pull qwen2.5:7b

ollama pull deepseek-r1:8b

ollama pull mistral:7b

ollama pull mixtral:8x7b

ollama pull llama3.1:8b

```



\### Step 5: Configure API Keys

```bash

\# Create .env file

cp .env.example .env



\# Edit .env and add your API keys

notepad .env  # Windows

nano .env     # Linux/Mac

```

```env

\# Get free API keys from:

GOOGLE\_API\_KEY=your\_key\_here          # https://aistudio.google.com/

GROQ\_API\_KEY=your\_key\_here            # https://console.groq.com/

TOGETHER\_API\_KEY=your\_key\_here        # https://api.together.xyz/

OPENROUTER\_API\_KEY=your\_key\_here      # https://openrouter.ai/

HF\_TOKEN=your\_token\_here              # https://huggingface.co/settings/tokens

OPENAI\_API\_KEY=your\_key\_here          # https://platform.openai.com/ (optional, for Whisper API)

```



\### Step 6: Test Installation

```bash

\# Test configuration

python test\_config.py



\# Test all models

python test\_all\_models.py



\# Test voice input

python voice\_input.py

```



\## 📖 Usage



\### Interactive Chat Mode

```bash

python council\_chat.py --interactive

```



Commands:

\- `/new <title>` - Start new conversation

\- `/load <id>` - Load existing conversation

\- `/list` - List all conversations

\- `/history` - Show current conversation

\- `/exit` - Exit



\### Voice-Enabled Mode

```bash

python council\_voice.py

```



Additional commands:

\- `/voice` - Record until Enter pressed

\- `/voice 10` - Record for 10 seconds



\### Single Question Mode

```bash

python council\_chat.py "Your question here"

```



\### Switch Presets

```bash

\# Use different council configurations

python switch\_preset.py local\_only    # 100% free, private

python switch\_preset.py high\_quality  # Best models

python switch\_preset.py coding        # Programming focus

python switch\_preset.py research      # Deep analysis

python switch\_preset.py diverse       # 7+ models

```



\## ⚙️ Configuration



Edit `config.yaml` to customize:

```yaml

\# Enable/disable models

council:

&nbsp; members:

&nbsp;   - name: "Qwen Analyst"

&nbsp;     provider: "ollama"

&nbsp;     model: "qwen2.5:7b"

&nbsp;     enabled: true  # Set to false to disable



\# Active preset

active\_preset: "high\_quality"  # Change to any preset



\# Behavior

behavior:

&nbsp; parallel\_execution: true

&nbsp; max\_parallel\_workers: 2

```



\## 🎯 Presets



| Preset | Models | Use Case |

|--------|--------|----------|

| `local\_only` | Local models only | 100% free, private |

| `high\_quality` | Mix of best models | Important decisions |

| `premium` | Top-tier models | Critical analysis |

| `fast` | Quick models | Rapid responses |

| `diverse` | 7+ models | Maximum perspectives |

| `coding` | Programming specialists | Code review, debugging |

| `research` | Deep reasoning models | Research, analysis |



\## 🏗️ Architecture

```

User Question

&nbsp;   ↓

┌─────────────────────────────────┐

│  STAGE 1: Individual Responses  │

│  • Each model responds           │

│  • Uses conversation context     │

└─────────────────────────────────┘

&nbsp;   ↓

┌─────────────────────────────────┐

│  STAGE 2: Peer Review           │

│  • Responses anonymized          │

│  • Models rank each other        │

│  • Aggregate rankings calculated │

└─────────────────────────────────┘

&nbsp;   ↓

┌─────────────────────────────────┐

│  STAGE 3: Chairman Synthesis    │

│  • Weighs all perspectives       │

│  • Creates final answer          │

│  • Saves to database             │

└─────────────────────────────────┘

&nbsp;   ↓

Final Answer + History

```



\## 📊 Database Schema



Conversations and council sessions are stored in SQLite:

```sql

conversations

&nbsp; ├── id, title, created\_at, updated\_at

&nbsp; └── preset, total\_messages



messages

&nbsp; ├── id, conversation\_id, role

&nbsp; └── content, timestamp



council\_sessions

&nbsp; ├── id, conversation\_id, message\_id

&nbsp; ├── question, responses, rankings

&nbsp; └── final\_answer, elapsed\_time

```



\## 🎤 Voice Input



Two methods available:



1\. \*\*OpenAI Whisper API\*\* (Fast, requires API key)

2\. \*\*Local Whisper\*\* (Free, runs on your machine)



System automatically tries API first, falls back to local.



\## 🔧 Troubleshooting



\### GPU Not Detected

```bash

\# Check CUDA

nvidia-smi



\# Set environment variables

export OLLAMA\_NUM\_GPU=1

export OLLAMA\_GPU\_LAYERS=35

```



\### API Rate Limits

```bash

\# Switch to local-only preset

python switch\_preset.py local\_only

```



\### Voice Not Working

```bash

\# Check microphone

python -c "import sounddevice as sd; print(sd.query\_devices())"



\# Install audio dependencies

pip install openai-whisper sounddevice soundfile

```



\### Models Running Slow

```bash

\# Check if using GPU

ollama ps



\# Reduce parallel workers in config.yaml

max\_parallel\_workers: 1

```



\## 🤝 Contributing



Contributions welcome! Please:



1\. Fork the repository

2\. Create a feature branch

3\. Make your changes

4\. Submit a pull request



\## 📄 License



MIT License - see LICENSE file for details



\## 🙏 Acknowledgments



\- Inspired by \[Andrej Karpathy's llm-council](https://github.com/karpathy/llm-council)

\- Built on \[Ollama](https://ollama.ai/) for local models

\- Uses \[Whisper](https://github.com/openai/whisper) for voice input



\## 🔮 Future Features



\- \[ ] Image understanding (vision models)

\- \[ ] Document upload (PDF, Word, code files)

\- \[ ] Web interface

\- \[ ] Mobile app

\- \[ ] Export to PDF/Markdown

\- \[ ] Conversation search

\- \[ ] Team collaboration

\- \[ ] Custom model fine-tuning



\## 📞 Support



\- Issues: \[GitHub Issues](https://github.com/YOUR\_USERNAME/llm\_council/issues)

\- Discussions: \[GitHub Discussions](https://github.com/YOUR\_USERNAME/llm\_council/discussions)



\## ⭐ Star History



If you find this useful, please star the repo!



---



\*\*Built with ❤️ for better AI decision-making\*\*

