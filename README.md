<div align="center">

<img src="https://img.shields.io/badge/Python-3.8+-blue?logo=python" />
<img src="https://img.shields.io/badge/LangChain-0.3+-green?logo=langchain" />
<img src="https://img.shields.io/badge/React-19-blue?logo=react" />
<img src="https://img.shields.io/badge/TypeScript-5-blue?logo=typescript" />
<img src="https://img.shields.io/badge/license-MIT-green" />

</div>

# 🌾 Rice Doctor

> AI-Powered Rice Disease Intelligence Platform

**Rice Doctor** is an LLM-driven multi-model orchestration agent for intelligent rice disease monitoring. Upload UAV aerial images and describe your needs in natural language — the agent autonomously orchestrates multiple CV models to perform disease classification, semantic segmentation, super-resolution enhancement, GAN feature amplification, disease area calculation, and professional visual report generation.

---

## ✨ Features

- **🧠 LLM Agent Orchestration** — LangChain AgentExecutor intelligently decides which CV tool to invoke and in what order, based on your natural language instructions
- **🔬 9 Disease Analysis Tools** — Classification × 1, Segmentation × 4, Super-Resolution × 1, GAN Enhancement × 1, Area Calculation × 1, Visualization × 1
- **💬 Natural Language Interaction** — Chat with the agent about your images or anything else; the agent remembers conversation context
- **🖼️ Drag & Drop Upload** — Full-screen drag overlay with instant image preview
- **📊 Visual Reports** — Automatic montage generation: original + segmentation mask + super-res + GAN enhanced side by side
- **📝 Multi-Conversation Management** — Create, rename, delete conversations; all persisted to localStorage
- **🎨 Premium UI** — Apple × OpenAI × DeepSeek design language, 8px grid system, rgba translucent borders, breathing animations
- **🔄 mock/real Dual Mode** — Start testing with mock models immediately; switch to real ONNX/PyTorch models by changing one config line

---

## 🏗 Architecture

```
User Input (Image + Text)
       │
       ▼
┌──────────────────────────────────────────┐
│        LangChain Agent (LLM Brain)       │
│     DeepSeek API — autonomous tool routing│
└──────────────────────────────────────────┘
       │
       ├─→ classify_disease()            Disease Classification
       ├─→ segment_bacterial_blight()     Blight Segmentation
       ├─→ segment_black_dwarf()          Dwarf Segmentation
       ├─→ segment_stem_borer()           Borer Segmentation
       ├─→ detect_lodging()              Lodging Detection
       ├─→ super_resolve()               4× Super-Resolution
       ├─→ gan_enhance_features()        GAN Feature Enhancement
       ├─→ calculate_disease_area()      Area Quantification
       └─→ create_visual_report()        Visual Report Generation
              │
              ▼
┌──────────────────────────────────────────┐
│   React Frontend ←→ FastAPI Backend      │
│   localhost:5173      localhost:8765     │
└──────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Node.js 16+
- Ollama (for embeddings, optional for chat)
- DeepSeek API Key ([get one here](https://platform.deepseek.com/api_keys))

### 1. Clone & Install

```bash
git clone https://github.com/your-username/rice-doctor.git
cd rice-doctor/L-agent

# Python dependencies
pip install -r requirements.txt

# Frontend dependencies
cd rice-doctor-desktop
npm install
cd ..
```

### 2. Configure

```bash
# Set your DeepSeek API key
cp .env.example .env
# Edit .env → DEEPSEEK_API_KEY=sk-your-key-here
```

Edit `backend/config.yaml`:

```yaml
models:
  mode: "mock"    # Start with mock mode, change to "real" when you have model weights
```

### 3. Place Your Model Weights (optional)

Put `.pt` or `.onnx` files in `models/` directory:

```
models/
├── classifier.onnx
├── seg_bacterial_blight.pt
├── seg_black_dwarf.pt
├── seg_stem_borer.pt
├── super_res_4x.pt
└── gan_enhance.pt
```

### 4. Start

**Terminal 1 — Backend:**
```bash
python run.py --serve
```

**Terminal 2 — Frontend:**
```bash
cd rice-doctor-desktop
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## 📁 Project Structure

```
L-agent/
├── run.py                     # CLI entry (--serve, --image, --query)
├── backend/
│   ├── main.py                # FastAPI server (port 8765)
│   ├── config.yaml            # All configuration in one place
│   ├── agent/
│   │   ├── rice_agent.py      # LangChain Agent brain
│   │   └── tools.py           # 9 @tool definitions
│   ├── models/                # CV model wrappers
│   │   ├── classifier.py      # Disease classifier (ONNX/PyTorch)
│   │   ├── segmentation.py    # Semantic segmentation
│   │   ├── super_resolution.py # ESRGAN super-resolution
│   │   └── gan_enhance.py     # GAN feature enhancement
│   └── processing/            # Image pre/post-processing
│       ├── preprocess.py      # Resize, normalize
│       ├── postprocess.py     # Area calculation, severity
│       └── visualize.py       # Montage & comparison charts
├── rice-doctor-desktop/       # React frontend
│   ├── src/
│   │   ├── App.tsx            # Main UI component
│   │   └── index.css          # Design system tokens
│   └── package.json
├── models/                    # Place model weights here
├── uploads/                   # User uploaded images
├── outputs/                   # Generated visualizations
└── requirements.txt
```

---

## ⚙️ Configuration

All parameters in `backend/config.yaml`:

| Section | Key | Description |
|---------|-----|-------------|
| `llm` | `provider` | `deepseek` or `ollama` |
| `llm` | `model` | Model ID (deepseek-chat, qwen2.5:3b, etc.) |
| `models` | `mode` | `mock` (simulated) or `real` (ONNX/PyTorch) |
| `chunking` | `chunk_size` | Document chunk size for RAG knowledge base |
| `retrieval` | `top_k_final` | Number of context chunks fed to LLM |
| `memory` | `max_session_history` | Conversation turns to retain |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **LLM Orchestration** | LangChain AgentExecutor + DeepSeek API |
| **CV Model Inference** | ONNX Runtime / PyTorch |
| **Backend** | Python FastAPI + WebSocket |
| **Frontend** | React 19 + TypeScript + TailwindCSS v4 + Vite |
| **Vector Store** | ChromaDB + Ollama Embeddings |
| **Image Processing** | OpenCV + Pillow + Matplotlib |
| **Design Philosophy** | Apple minimalism × OpenAI calm × DeepSeek precision |

---

## 📝 Acknowledgements

- Frontend design reviewed and refined by ChatGPT
- Agent framework built with Claude Code (DeepSeek-v4-pro)
- UI design language inspired by Claude Code, Cursor, and DeepSeek

## 📄 License

MIT License — feel free to use, modify, and distribute.
