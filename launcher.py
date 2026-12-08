"""
【Windows 绿色包统一启动器 launcher.py】
由 start_web.bat / start_cli.bat（纯 ASCII 批处理包装）调用，负责：
1. 自动定位绿色包根目录并注入 ENV_FILE / WORKSPACE_CONFIG / MODEL_CACHE_DIR
2. 首次启动若缺少 .env 则从 .env.example 自动复制
3. 调用 core.preflight 预检；失败时自动用记事本打开 .env 方便填写
4. web 模式下后台轮询 /_stcore/health 就绪后再自动弹出浏览器
"""

import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path


def _resolve_pkg_root(app_dir: Path) -> Path:
    parent = app_dir.parent
    if app_dir.name.lower() == "app" and ((parent / "workspace.yaml").exists() or (parent / ".env.example").exists()):
        return parent
    return app_dir


def _open_browser_when_ready(port: str) -> None:
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/_stcore/health"
    for _ in range(60):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(health_url, timeout=1) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            pass


def main() -> int:
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "web"
    extra_args = sys.argv[2:]

    app_dir = Path(__file__).resolve().parent
    pkg_root = _resolve_pkg_root(app_dir)

    os.environ.setdefault("ENV_FILE", str(pkg_root / ".env"))
    workspace_yaml = pkg_root / "workspace.yaml"
    if workspace_yaml.exists():
        os.environ.setdefault("WORKSPACE_CONFIG", str(workspace_yaml))
    os.environ.setdefault("MODEL_CACHE_DIR", str(pkg_root / "models"))
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    env_path = Path(os.environ["ENV_FILE"])
    env_example = pkg_root / ".env.example"
    if not env_path.exists() and env_example.exists():
        shutil.copy2(env_example, env_path)

    print("[TestAgent] 正在执行启动预检...", flush=True)
    from core import preflight

    if preflight.main() != 0:
        print("\n[提示] 请在弹出的记事本中填写 .env 里的真实 API Key 并保存，随后重新双击启动脚本。", flush=True)
        if os.name == "nt":
            try:
                subprocess.Popen(["notepad.exe", str(env_path)])
            except Exception:
                pass
        return 1

    if mode == "cli":
        cmd = [sys.executable, str(app_dir / "main.py")]
        ws_cfg = os.environ.get("WORKSPACE_CONFIG", "").strip()
        if ws_cfg:
            cmd.extend(["--config", ws_cfg])
        cmd.extend(extra_args)
        return subprocess.call(cmd)

    if mode == "web":
        port = os.environ.get("WEB_PORT", "").strip() or "8501"
        print("[TestAgent] 预检通过，正在拉起服务并在就绪后自动打开浏览器...", flush=True)
        print(f"[TestAgent] 访问地址：http://127.0.0.1:{port}", flush=True)
        print("[TestAgent] 关闭此黑框窗口即可停止服务。\n", flush=True)

        threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_dir / "web_ui.py"),
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
            *extra_args,
        ]
        return subprocess.call(cmd)

    print(f"[错误] 不支持的启动模式：{mode}（可选：web / cli）", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
