# CrackSight

基于 **YOLO26s-seg** 与 **Qwen3-VL-2B** 的本地裂隙检测系统，面向岩石、混凝土及基础设施巡检图像，提供实例分割、交叉裂隙分离、几何量测、严重度分级和智能分析报告。

系统支持图片、视频抽帧和摄像头三种检测模式。检测与量测可在 CPU 上运行；配备 CUDA GPU 时可启用本地多模态模型，完成场景识别和语义分析。

## 运行界面

### 系统首页

![CrackSight 系统首页](assets/screenshots/home.png)

### 图片检测与几何量测

![图片检测与几何量测](assets/screenshots/image-detection.png)

## 主要功能

- **裂隙检测与分割**：定位裂隙区域并生成像素级掩膜。
- **交叉裂隙分离**：基于骨架迹线与追踪算法分离交叉裂隙。
- **几何量测**：计算裂隙长度、宽度和倾角，支持像素与标定后的毫米单位。
- **智能分析**：可选使用本地 Qwen3-VL-2B 生成缺陷描述、风险评价和处置建议。
- **自动分级与报告**：输出检测等级、量测表格和 Markdown 分析报告。
- **多种输入方式**：支持单张图片、视频抽帧和摄像头实时监控。
- **病害台账**：按点位归集检测批次，查看等级演变趋势与历史画面。
- **历史记录**：保存检测结论并按等级汇总统计。
- **本地运行**：核心检测和本地模型推理不依赖外网 API。

## 环境要求

- Python 3.10 或更高版本
- 支持 OpenCV、PyTorch 和 Ultralytics 的运行环境
- 可选：支持 CUDA 的 GPU，用于 YOLO 加速和 Qwen3-VL-2B 本地推理

## 安装

```bash
git clone https://github.com/zhaoyingying2025/CrackSight.git
cd CrackSight
python -m venv .venv
```

Windows：

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS：

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

如需 CUDA 加速，请先按照 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 安装与本机 CUDA 环境匹配的 PyTorch，再安装其余依赖。

## 启动

### 快速体验（CPU 模式）

```bash
python run_server.py --cpu
```

CPU 模式会跳过 Qwen3-VL-2B，仍可执行裂隙检测、分离、几何量测和分级。

### 完整模式（CUDA GPU）

```bash
python run_server.py
```

服务默认监听 `127.0.0.1:5001`，浏览器访问：

```text
http://127.0.0.1:5001/
```

也可指定监听地址和端口：

```bash
python run_server.py --host 0.0.0.0 --port 5002
```

## 模型配置

### YOLO 裂隙分割模型

仓库包含默认运行权重：

```text
runs/segment/runs/segment/crack_det_optimized-2/weights/best.pt
```

可通过环境变量替换为其他权重：

```bash
CRACKSIGHT_MODEL_PATH=/path/to/best.pt python run_server.py
```

### Qwen3-VL-2B（可选）

GPU 模式下，系统会尝试加载本地多模态模型。推荐使用环境变量指定已有模型目录：

```powershell
# Windows PowerShell
$env:CRACKSIGHT_QWEN_PATH="D:\models\Qwen3-VL-2B-Instruct"
python run_server.py
```

也可指定 ModelScope / Hugging Face 模型标识；本地目录不存在时，程序会尝试下载模型：

```bash
CRACKSIGHT_QWEN_PATH=Qwen/Qwen3-VL-2B-Instruct python run_server.py
```

模型加载失败不会中断基础检测功能，但语义分析和场景识别将不可用。

## 常用配置

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `CRACKSIGHT_MODEL_PATH` | 覆盖 YOLO 权重路径 | 仓库内置的 optimized 权重 |
| `CRACKSIGHT_QWEN_PATH` | Qwen 本地目录或模型标识 | `D:\models\Qwen3-VL-2B-Instruct` |
| `CRACKSIGHT_SCALE_MM_PER_PX` | 像素到毫米的标定系数 | `0.1` |
| `CRACKSIGHT_VLM_DETAIL` | VLM 描述详细程度：`short` / `full` | `short` |
| `CRACKSIGHT_CORS_ORIGINS` | 允许访问 API 的来源，逗号分隔 | 本地 5001 端口 |
| `CRACKSIGHT_SEVERITY_PROFILE` | 分级阈值 profile 名称 | 配置文件中的默认 profile |
| `CRACKSIGHT_SEVERITY_CONFIG` | 覆盖分级阈值配置文件路径 | `configs/severity_standards.yaml` |

> 几何量测的毫米结果依赖比例尺标定。未针对相机、拍摄距离或图像进行标定时，应优先使用像素量测结果。

## 使用流程

1. 打开系统首页，选择图片、视频或摄像头模式。
2. 上传图片或视频，点击“开始检测”。
3. 查看分割结果、裂隙分级和各裂隙段的量测数据。
4. 在右侧面板查看智能分析报告，或下载报告。
5. 在“病害台账”中创建点位，选定点位后执行检测，即可按点位汇总批次与等级趋势。

## 主要 API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务与模型状态 |
| POST | `/api/detect` | 图片检测 |
| POST | `/api/redetect` | 重新检测已上传图片 |
| GET | `/api/history` | 检测历史 |
| GET | `/api/stats` | 分级统计 |
| POST | `/api/video/upload` | 上传视频 |
| GET | `/api/video/stream` | 视频抽帧检测流 |
| GET | `/api/camera/stream` | 摄像头检测流 |
| GET | `/app/ledger` | 病害台账页面 |
| GET/POST | `/api/ledger/sites` | 查询或创建巡检点位 |
| GET/DELETE | `/api/ledger/sites/<site_id>` | 查看或删除点位 |
| GET | `/view_report/<filename>` | 查看检测报告 |
| GET | `/download_report/<filename>` | 下载检测报告 |

## 项目结构

```text
CrackSight/
├── run_server.py                 # 启动入口
├── requirements.txt              # 运行依赖
├── web/app.py                    # Flask 服务与 API
├── src/
│   ├── pipeline/                 # 统一检测管线
│   ├── measurement/              # 裂隙分离与几何量测
│   ├── audit/                    # 语义分析与报告生成
│   ├── scene/                    # 场景识别
│   ├── ledger/                   # 病害台账与点位数据
│   └── trust/                    # 可信性评估与证据记录
├── configs/
│   ├── audit_prompts.yaml        # VLM 提示词
│   ├── severity_standards.yaml   # 分级阈值口径
│   └── scene_taxonomy.yaml       # 场景分类配置
├── templates/                      # 首页与检测页面
├── static/                       # 页面样式与图片资源
├── assets/screenshots/           # README 运行截图
└── runs/segment/runs/segment/
    └── crack_det_optimized-2/weights/best.pt
```

首次运行时会自动创建 `uploads/`、`results/`、`reports/` 和 `logs/`，这些运行产物不会纳入版本控制。

## 使用说明

本项目仅供学习与研究使用。生产部署时建议使用单 worker 的 WSGI 服务和请求队列，避免多进程重复加载模型。
