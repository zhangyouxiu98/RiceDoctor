"""Rice Doctor — FastAPI Web 服务。"""

import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from loguru import logger

from backend.agent.rice_agent import RiceDoctorAgent

_CONFIG_PATH = str(Path(__file__).parent / "config.yaml")

app = FastAPI(title="Rice Doctor Agent", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# 全局 Agent 实例（延迟初始化）
_agent: RiceDoctorAgent = None


async def get_agent() -> RiceDoctorAgent:
    global _agent
    if _agent is None:
        _agent = RiceDoctorAgent(config_path=_CONFIG_PATH)
        await _agent.initialize()
    return _agent


@app.on_event("startup")
async def startup():
    await get_agent()
    Path("uploads").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)


@app.get("/", response_class=HTMLResponse)
async def index():
    """简单的 Web 上传页面。"""
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Rice Doctor</title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, sans-serif;
               background: #0B0F19; color: #E4E7EB; display:flex; justify-content:center;
               align-items:center; min-height:100vh; }
        .container { max-width: 600px; width:100%; padding: 2rem; }
        h1 { font-size: 1.8rem; margin-bottom: 0.5rem; }
        h1 span { color: #10B981; }
        .subtitle { color: #8892A6; margin-bottom: 2rem; }
        .drop-zone { border: 2px dashed #2A3040; border-radius: 12px; padding: 3rem 2rem;
                     text-align: center; cursor: pointer; transition: border-color 0.2s; }
        .drop-zone:hover, .drop-zone.active { border-color: #10B981; }
        .drop-zone input { display: none; }
        .drop-zone .icon { font-size: 3rem; margin-bottom: 1rem; }
        textarea { width: 100%; margin-top: 1rem; padding: 0.8rem; border-radius: 8px;
                   border: 1px solid #2A3040; background: #1A1F2E; color: #E4E7EB;
                   font-size: 14px; resize: vertical; min-height: 80px; }
        button { width: 100%; margin-top: 1rem; padding: 0.8rem; border: none; border-radius: 8px;
                 background: #10B981; color: #fff; font-size: 16px; cursor: pointer;
                 font-weight: 600; transition: background 0.2s; }
        button:hover { background: #059669; }
        button:disabled { background: #374151; cursor: not-allowed; }
        #preview { margin-top: 1rem; max-width: 100%; border-radius: 8px; display:none; }
        #result { margin-top: 2rem; }
        #result img { max-width: 100%; border-radius: 8px; margin-top: 0.5rem; }
        #result pre { background: #1A1F2E; padding: 1rem; border-radius: 8px; white-space: pre-wrap;
                     font-size: 14px; line-height: 1.6; margin-top: 0.5rem; }
        .spinner { display: inline-block; width: 20px; height: 20px; border: 2px solid #2A3040;
                   border-top-color: #10B981; border-radius: 50%; animation: spin 0.6s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌾 <span>Rice Doctor</span> Agent</h1>
        <p class="subtitle">水稻病害智能监测 · 上传无人机图像开始分析</p>

        <div class="drop-zone" id="dropZone">
            <div class="icon">📷</div>
            <p>拖拽图像到此处 或 点击选择</p>
            <p style="color:#8892A6;font-size:12px;margin-top:0.5rem">支持 JPG/PNG/TIFF</p>
            <input type="file" id="fileInput" accept="image/*">
        </div>
        <img id="preview">
        <textarea id="message" placeholder="分析指令（可选，留空则全面分析）&#10;例如: 帮我检查有没有白叶枯"></textarea>
        <button id="analyzeBtn" disabled>🚀 开始分析</button>

        <div id="result"></div>
    </div>

    <script>
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        const preview = document.getElementById('preview');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const resultDiv = document.getElementById('result');
        let selectedFile = null;

        dropZone.addEventListener('click', () => fileInput.click());
        dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('active'); });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('active'));
        dropZone.addEventListener('drop', e => {
            e.preventDefault(); dropZone.classList.remove('active');
            handleFile(e.dataTransfer.files[0]);
        });
        fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

        function handleFile(file) {
            if (!file || !file.type.startsWith('image/')) return;
            selectedFile = file;
            const reader = new FileReader();
            reader.onload = e => { preview.src = e.target.result; preview.style.display = 'block'; };
            reader.readAsDataURL(file);
            analyzeBtn.disabled = false;
            dropZone.querySelector('.icon').textContent = '✅';
            dropZone.querySelector('p').textContent = file.name;
        }

        analyzeBtn.addEventListener('click', async () => {
            if (!selectedFile) return;
            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML = '<span class="spinner"></span> 分析中...';
            resultDiv.innerHTML = '';

            const formData = new FormData();
            formData.append('image', selectedFile);
            formData.append('message', document.getElementById('message').value);

            try {
                const resp = await fetch('/api/analyze', { method: 'POST', body: formData });
                const data = await resp.json();
                resultDiv.innerHTML = `<pre>${data.report}</pre>`;
                if (data.visualization) {
                    resultDiv.innerHTML += `<img src="${data.visualization}" alt="结果图">`;
                    resultDiv.innerHTML += `<p style="color:#8892A6;font-size:12px;margin-top:0.5rem">📸 结果图: ${data.visualization}</p>`;
                }
            } catch (e) {
                resultDiv.innerHTML = `<pre style="color:#EF4444">分析失败: ${e.message}</pre>`;
            }
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = '🚀 开始分析';
        });
    </script>
</body>
</html>"""


@app.post("/api/analyze")
async def analyze(image: UploadFile = File(None), message: str = Form(""), session_id: str = Form("default")):
    """分析上传的水稻田图像（图像可选）。"""
    image_path = None

    if image and image.filename:
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)
        image_path = str(upload_dir / image.filename)
        with open(image_path, "wb") as f:
            shutil.copyfileobj(image.file, f)
        logger.info(f"Uploaded: {image_path}")

    # 运行 Agent（传入 session_id 实现记忆）
    agent = await get_agent()
    if image_path:
        result = await agent.analyze(image_path, message)
    else:
        result = await agent.chat(message, session_id=session_id)

    # 检查是否生成了可视化图
    viz_path = None
    stem = Path(image_path).stem if image_path else None
    if stem:
        outputs = sorted(Path("outputs").glob(f"{stem}*montage*"), key=lambda x: x.stat().st_mtime, reverse=True)
        if outputs:
            viz_path = str(outputs[0])

    return {
        "report": result["output"] if isinstance(result, dict) else str(result),
        "visualization": f"/outputs/{Path(viz_path).name}" if viz_path else None,
    }


@app.get("/outputs/{filename}")
async def get_output(filename: str):
    """获取生成的结果图像。"""
    path = Path("outputs") / filename
    if path.exists():
        return FileResponse(str(path))
    return {"error": "File not found"}
