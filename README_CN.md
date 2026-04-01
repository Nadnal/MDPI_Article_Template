# 视障辅助抓取系统（中文 README）

本项目是一个“语音/文本输入 + 实时视觉定位 + 语音引导抓取”的演示系统，适用于课程项目展示与功能验证。

## 1. 项目能做什么

- 识别用户想要的物体（如矿泉水、手机、充电宝等）
- 使用摄像头进行目标检测与手部跟踪
- 通过语音播报方向与距离（如“在你 2 点钟方向，约 35 厘米”）
- 支持多轮任务：完成一次抓取后继续下一次
- 支持云端备用识别（GitHub Models）增强小目标识别鲁棒性

## 2. 目录说明（核心文件）

- `api_demo.py`：推荐主入口（多轮交互）
- `main_pipeline.py`：主流程编排
- `object_detector.py`：目标检测（YOLO）
- `hand_tracker.py`：手部关键点跟踪（MediaPipe）
- `spatial_analyzer.py`：方向/距离/触碰判定
- `audio_guide.py`：语音播报
- `speech_input.py`：语音输入（本地ASR/讯飞/OpenAI）
- `intent_api.py`：意图解析（“我想要矿泉水” -> `bottle`）
- `github_vision_fallback.py`：GitHub 模型备用视觉识别
- `start.ps1`：Windows 启动脚本
- `.env.example`：环境变量模板

## 3. 环境要求

- Windows 10/11
- Python 3.10（已验证可用）
- 摄像头、麦克风可用
- 建议在项目目录内使用虚拟环境 `.venv`

> 说明：根据当前项目依赖与已知安装日志，Python 3.10 兼容性最佳。

## 4. 快速开始（Windows PowerShell）

在 `MDPI_Article_Template` 目录执行：

```powershell
cd D:\course2\5523CV\Project\MDPI_Article_Template
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

然后配置 `.env`（见下一节），再启动：

```powershell
cd D:\course2\5523CV\Project\MDPI_Article_Template
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

如果你只想直接运行主程序：

```powershell
cd D:\course2\5523CV\Project\MDPI_Article_Template
.\.venv\Scripts\python.exe .\api_demo.py
```

## 5. 配置 `.env`

1) 复制模板：

```powershell
cd D:\course2\5523CV\Project\MDPI_Article_Template
Copy-Item .\.env.example .\.env
```

2) 编辑 `.env`，按需填写：

- `GITHUB_TOKEN`：用于 GitHub Models（意图解析/备用视觉）
- `XF_APP_ID` / `XF_API_KEY` / `XF_API_SECRET`：讯飞语音识别
- `OPENAI_API_KEY`：OpenAI Whisper（可选）
- `LOCAL_WHISPER_MODEL`：本地 ASR 模型目录（可选）

示例（仅示意，不要提交真实密钥）：

```env
GITHUB_TOKEN=ghp_xxx
XF_APP_ID=xxx
XF_API_KEY=xxx
XF_API_SECRET=xxx
OPENAI_API_KEY=
LOCAL_WHISPER_MODEL=D:\course2\5523CV\Project\MDPI_Article_Template\models\faster-whisper-tiny
```

## 6. 运行流程（推荐）

1. 启动程序后，先输入你要找的目标（例如“我想要矿泉水”）
2. 系统识别目标类别后打开摄像头
3. 跟随语音提示移动手部接近目标
4. 当触碰/抓取条件满足时，当前轮结束并返回下一轮输入
5. 输入 `q` 退出

## 7. API 的作用（简述）

- GitHub Models：
  - 文本意图解析（把自然语言需求映射到标准类别）
  - 视觉备用识别（本地漏检时作为 fallback）
- 讯飞 / OpenAI / 本地ASR：
  - 把语音转成文本，用于“我要什么”输入

> 重点：实时定位主要由本地视觉模块完成（YOLO + MediaPipe + 空间分析），不是由大模型逐帧识别。

## 8. 常见问题

### Q1：语音输入失败，提示连接超时/closed
- 原因：语音服务网络不稳定或服务端连接中断
- 建议：
  - 先用文字输入保证流程可跑通
  - 检查 `XF_*` 配置是否正确
  - 若使用本地ASR，确认 `LOCAL_WHISPER_MODEL` 路径存在且可访问

### Q2：只识别矿泉水，不稳定识别手机/充电宝
- 可能原因：目标较小、遮挡、光照差、距离远
- 建议：
  - 提升光照并让目标完整露出
  - 先靠近目标再引导抓取
  - 使用 GitHub 备用视觉识别并行增强召回

### Q3：报 `run loop already started`
- 这是语音播报引擎重复初始化/调用冲突现象
- 建议先停止当前轮次再开始下一轮；必要时重启程序

## 9. 推荐测试清单

- 目标：`矿泉水`、`手机`、`充电宝`、`蓝牙耳机`
- 场景：明亮环境 / 桌面无遮挡 / 手部可见
- 指标：
  - 是否能识别目标
  - 是否能持续播报方向与距离
  - 触碰后是否及时结束当前轮

## 10. 安全与隐私

- 不要把 `.env`、Token、API Key 提交到仓库
- 仅在可信环境中运行与调试

## 11. 相关文档

- `./README.md`（英文版）
- `./docs/ARCHITECTURE.md`
- `./docs/API_REFERENCE.md`
- `../03_演示和运行指南.md`
- `../06_项目运行与API调用指南.md`

---

如需，我可以继续为你生成一版“最简演示版 README（只保留 3 步启动 + 1 页故障排查）”，方便你给同学或老师直接照着跑。
