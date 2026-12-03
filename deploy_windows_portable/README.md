# Windows 免安装绿色包打包说明（TestAgent）

本目录通过 `build_portable.ps1` 将 **Python 3.12 官方嵌入式运行时（Embeddable Package）**、项目依赖与启动脚本整合成开箱即用的免安装文件夹与 `.zip` 压缩包，避免 PyInstaller 打包 Streamlit + Chroma + DuckDB 带来的临时目录解压慢与杀毒误报问题。

## 一、构建绿色包

最简单的方式是**直接双击运行** `deploy_windows_portable/build_portable.bat`：
- 无参双击会弹出三选一菜单（轻量 API 版打包 zip / 跳过压缩自测 / 纯离线完整版，自动绕过 PowerShell 执行策略并在完成后打开 `dist/` 目录）；
- 也支持传参透传给底层脚本，例如 `build_portable.bat -SkipZip`。

如果你习惯直接在 PowerShell 中运行，也可以在 `deploy_windows_portable/` 目录下执行：

```powershell
# 1. 构建轻量 API 版绿色包（推荐，体积约 250~350MB）
.\build_portable.ps1

# 2. 构建纯离线本地模型版绿色包（含 PyTorch + sentence-transformers，可顺带打包本机模型权重）
.\build_portable.ps1 -IncludeLocalModels -LocalModelCacheDir "D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa\models"

# 3. 仅生成解压目录，跳过 zip 压缩（方便本地直接双击测试）
.\build_portable.ps1 -SkipZip
```

构建产物位于 `deploy_windows_portable/dist/TestAgent-Portable/`（以及 `TestAgent-Portable-win64.zip`），该目录已加入 `.gitignore`，不会污染 Git 仓库。

## 二、目录结构与关键工程细节

生成的 `TestAgent-Portable/` 结构如下：

```text
TestAgent-Portable/
├── start_web.bat        # 预检 -> 健康检查就绪后自动弹出浏览器
├── start_cli.bat        # 预检 -> 启动命令行交互模式
├── 使用说明.txt
├── .env / .env.example
├── workspace.yaml
├── runtime/             # 官方嵌入式 Python + 改造后的 python312._pth + site-packages
├── app/                 # agent.py / config.py / web_ui.py / main.py / core / tools / prompts
├── docs/                # 用户文档与台账目录
├── data/                # 运行时向量库、DuckDB 与对话存档
└── models/              # 本地模型权重目录（离线版使用）
```

关键隔离机制：
1. **改造 `python312._pth`**：写入 `Lib\site-packages`、`..\app` 与 `import site`，让嵌入式 Python 既能加载 `pip` 安装的三方库，也能直接导入 `app/` 下的业务模块。
2. **屏蔽宿主机环境污染**：启动批处理显式注入 `PYTHONNOUSERSITE=1`、`PYTHONUTF8=1`、`ENV_FILE=%~dp0.env`、`WORKSPACE_CONFIG=%~dp0workspace.yaml`，确保即使目标电脑装过其他 Python 版本或开启了系统 SOCKS 代理，也不会互相冲突。
3. **启动预检与健康探活**：启动前先跑 `python -m core.preflight`，未填密钥时直接弹出 `.env` 供用户填写；服务真正监听 `/_stcore/health` 后才拉起浏览器，避免打开空白页。
