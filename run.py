#!/usr/bin/env python3
"""
Rice Doctor Agent — 水稻病害智能监测 CLI

Usage:
    python run.py -i images/rice_field.jpg                    # 分析图像
    python run.py -i images/rice_field.jpg -m "帮我检查白叶枯"  # 带指令分析
    python run.py -i images/rice_field.jpg --sr --gan         # 超分 + GAN 增强
    python run.py --serve                                     # 启动 Web 服务
"""

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

# Fix Unicode output on Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.agent.rice_agent import RiceDoctorAgent


def find_image(query_path: str) -> str:
    """查找图像: 支持绝对路径、相对路径、或 uploads 目录下的文件名。"""
    # 1. 直接路径
    p = Path(query_path)
    if p.exists():
        return str(p.absolute())

    # 2. 从 uploads/ 目录查
    uploads = Path("uploads")
    if uploads.exists():
        for f in uploads.iterdir():
            if f.is_file() and (query_path in str(f) or p.name == f.name):
                return str(f.absolute())

    # 3. 模糊匹配 uploads 目录
    candidate = uploads / p.name
    if candidate.exists():
        return str(candidate.absolute())

    return None


async def analyze_image(agent: RiceDoctorAgent, image_path: str, message: str):
    """分析单张图像。"""
    image_path = find_image(image_path)
    if not image_path:
        print(f"[Error] 图像不存在: {image_path}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  🌾 Rice Doctor Agent — 水稻病害智能监测")
    print(f"{'='*60}")
    print(f"  图像: {Path(image_path).name}")
    if message:
        print(f"  指令: {message}")
    print(f"{'='*60}\n")

    print("🔬 正在分析...\n")
    result = await agent.analyze(image_path, message)

    print(f"{'─'*60}")
    print("📋 分析报告")
    print(f"{'─'*60}")
    print(result["output"])
    print(f"{'─'*60}\n")

    # 检查 outputs/ 下是否有生成的可视化图
    outputs = sorted(Path("outputs").glob(f"{Path(image_path).stem}*"), key=lambda x: x.stat().st_mtime, reverse=True)
    if outputs:
        print("📸 生成的结果图像:")
        for f in outputs[:5]:
            print(f"  → {f}")


async def serve_mode():
    """启动 FastAPI Web 服务并自动打开前端页面。"""
    import uvicorn, webbrowser, threading
    from backend.main import app

    # 延迟打开浏览器（等服务器启动后）
    def open_browser():
        import time
        time.sleep(1.5)
        webbrowser.open("http://localhost:5173")

    print("🌐 启动 Rice Doctor Web 服务...")
    print("📱 前端界面: http://localhost:5173")
    print("🔧 后端 API:  http://localhost:8765")
    print()

    threading.Thread(target=open_browser, daemon=True).start()

    config = uvicorn.Config(app, host="0.0.0.0", port=8765, log_level="warning")
    server = uvicorn.Server(config)
    await server.serve()


async def main():
    parser = argparse.ArgumentParser(description="Rice Doctor Agent — 水稻病害智能监测")
    parser.add_argument("--image", "-i", help="图像文件路径或 uploads 目录下的文件名")
    parser.add_argument("--message", "-m", help="分析指令（可选，默认全面分析）")
    parser.add_argument("--sr", action="store_true", help="要求超分辨率增强")
    parser.add_argument("--gan", action="store_true", help="要求 GAN 特征增强")
    parser.add_argument("--serve", action="store_true", help="启动 Web 服务 (http://localhost:8080)")
    parser.add_argument("--config", "-c", default=str(Path(__file__).parent / "backend/config.yaml"), help="配置文件路径")
    args = parser.parse_args()

    # 初始化 Agent
    agent = RiceDoctorAgent(config_path=args.config)
    await agent.initialize()

    if args.serve:
        await serve_mode()
        return

    if args.image:
        message = args.message or ""
        if args.sr:
            message = "请先对图像进行超分辨率增强，然后再分类和分割。 " + message
        if args.gan:
            message = "请先用 GAN 增强病害特征，然后再分类和分割。 " + message
        await analyze_image(agent, args.image, message)
    else:
        # 交互模式
        print("🌾 Rice Doctor Agent — 交互模式")
        print("   输入 quit/exit 退出")
        print("   拖拽图像到 uploads/ 目录，输入文件名即可分析\n")

        while True:
            try:
                inp = input("📷 图像文件名（或路径）> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见!")
                break

            if inp.lower() in ("quit", "exit", ""):
                break

            msg = input("💬 分析指令（回车=默认）> ").strip()
            await analyze_image(agent, inp, msg)


if __name__ == "__main__":
    asyncio.run(main())
