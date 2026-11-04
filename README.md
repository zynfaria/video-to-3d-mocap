# 🕺 Video-to-3D-Mocap Studio (多人视频转 3D 动作捕捉与人体白模开源工具)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Blender 3.6-5.x](https://img.shields.io/badge/Blender-3.6--5.x-orange.svg)](https://www.blender.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Video-to-3D-Mocap Studio** 是一个开箱即用的本地 AI 视频转 3D 动作捕捉工具。
支持输入 **1人、2人、3人、4人甚至多人** 的普通视频（包含**全身、半身截断镜头、甚至非标卡通/毛绒角色**），自动完成跨帧人物追踪、3D 骨骼旋转求解、**画面外遮挡下肢自动脑补**、时序去抖与地面防穿模校正，并一键导出可在 **Blender / Maya / Unreal Engine / Unity** 中直接使用的 **带蒙皮 3D 人体白模 (`.fbx` / `.blend`)** 与通用动作文件 (`.bvh` / `.npz`)。

> 🤝 **欢迎社区共建！** 本项目完全免费开源（MIT 协议），诚邀各位对 **3D 动捕、计算机视觉、Blender 插件、游戏动画** 感兴趣的小伙伴提交 Issue 与 PR 一起完善！详见 [贡献指南 (CONTRIBUTING.md)](CONTRIBUTING.md)。

---

## ✨ 核心特性

- 👥 **支持 1~N 人同屏追踪与独立解算**：基于 `YOLOv11-pose` + `BoT-SORT` 跨帧轨迹拼接与 IoU 去重，多人走动、转身、交错均保持独立 ID，并在同一 3D 世界地面坐标系（`y = 0`）中还原相对站位。
- 🦵 **半身/截断视频自动脑补全身动作**：当视频仅拍到人物上半身或腿部出画时，自动根据人体解剖学比例补全骨盆与双腿，并保持自然站姿支撑，不会出现半身视频下肢飞天或拧麻花。
- 🐵 **支持非标/卡通/毛绒角色回退**：当画面为毛绒玩偶、卡通形象等非标准人类外观时，自动启用多类别检测回退与躯干解剖锚定、出拳包络驱动。
- 🧘 **防乱跳时序滤波管线**：内置自适应边界框深度稳定器、MAD 异常尖峰剔除、四元数角速度限幅（Velocity Gate）与高斯平滑，彻底告别单帧骨骼瞬移与手肘 180° 翻转。
- 🧍 **自带 3D 人体白模生成与一键导出**：
  - `person_01.fbx`, `person_02.fbx`, ...（每人独立 **3D 人体白模网格 + 59 关节 Mixamo 兼容骨骼动画** FBX）
  - `scene_all_persons.fbx`（所有角色合在同一 3D 空间的 FBX）
  - `scene_all_persons.blend`（直接用 Blender 打开即可播放/渲染的多人白模工程）
  - `person_01.bvh`（通用骨骼动捕格式）
  - `blender_scripts/retarget_in_blender.py`（一键将动作迁移到你自己的 Mixamo / Rigify / UE5 角色绑定）
- 🖥️ **内置本地 Web 可视化工作台**：双栏同步对比 **2D 骨骼重投影验证视频** 与 **Three.js 3D 人体白模交互式预览**。
- 💻 **全平台兼容**：支持 **Apple Silicon Mac (M1/M2/M3/M4/M5 MPS)**、**NVIDIA GPU (CUDA)** 及 CPU。

---

## 🚀 快速安装与启动

### 1. 克隆仓库并安装依赖

```bash
git clone https://github.com/cg960/video-to-3d-mocap.git
cd video-to-3d-mocap

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 一键下载模型权重与前端资源

```bash
python scripts/download_models.py
```
> 默认自动下载 `yolo11m.pt`、`yolo11m-pose.pt`、`pose_landmarker_heavy.task` 及 Three.js 本地预览组件，无需申请任何特殊权限即可运行。

*(可选)* 如需生成带蒙皮白模的 `.fbx` 与 `.blend` 工程，请确保系统已安装 [Blender](https://www.blender.org/download/)（macOS 默认自动识别 `/Applications/Blender.app`，也可通过环境变量 `BLENDER_BIN` 指定路径）。

### 3. 启动本地 Web 工作台

```bash
python app.py
```

浏览器会自动打开 **`http://127.0.0.1:7860`**：
1. 上传单人或多人视频（MP4 / MOV / AVI）；
2. 选择人数上限（默认 `0 = 自动识别全部角色`）与时序平滑强度；
3. 点击 **开始提取 3D 动作捕捉**；
4. 在网页端实时预览 2D 骨骼重投影与 3D 人体白模动画，并一键下载 `.fbx` / `.blend` / `.bvh` 资产包。

---

## ⌨️ 命令行批量处理 (CLI)

```bash
# 自动识别全部人物并生成 FBX / BVH / .blend / 预览视频
python cli.py your_video.mp4 -o outputs/my_shot

# 限定最多追踪 4 人，调高时序平滑强度
python cli.py your_video.mp4 -o outputs/my_shot --max-persons 4 --smooth 1.3
```

---

## 🎨 在 Blender 中使用白模与动作重定向 (Retargeting)

### 方式 A：直接使用生成的 3D 人体白模
直接双击打开输出目录中的 `scene_all_persons.blend`（或在 Blender 中 `File -> Import -> FBX` 导入 `person_01.fbx`），按空格键即可播放带白模蒙皮的 3D 角色动作。

### 方式 B：将动作迁移到你自己的三维角色（Mixamo / Rigify / UE5 / 自定义绑定）
1. 在 Blender 中打开你的角色工程，并导入 `person_01.fbx`（骨架名为 `Person_01_Rig`）；
2. 切换到 Blender 顶部的 **Scripting（脚本）** 工作区，打开本项目下的 `blender_scripts/retarget_in_blender.py`；
3. 在 3D 视图中先选中 `Person_01_Rig`，再按住 `Shift` 选中你的目标角色骨架（作为激活对象），点击 **Run Script**，即可将全身旋转与根骨骼位移自动约束并烘焙到你的角色上。

---

## 🧠 双 3D 姿态引擎架构（Lite 与 Pro）

| 模式 | 引擎 | 特点 |
| :--- | :--- | :--- |
| `lite`（默认开箱即用） | **YOLOv11-pose + BoT-SORT + MediaPipe Heavy 3D** | 无需申请权限，Mac M 系列与 CUDA/CPU 均可快速运行，支持多人防串位与半身下肢脑补 |
| `pro`（高精度手部+人体参数） | **Meta SAM 3D Body (DINOv3 + MHR 70 关键点)** | 完整 3D 手指关节与 MHR 参数化人体模型，内置 `scripts/sam3d_apple_silicon.patch` 兼容 Apple Silicon MPS 与 CUDA |

如需启用 `pro` 引擎（Meta SAM 3D Body）：
1. 访问 HuggingFace [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) 申请访问权限；
2. 登录 HuggingFace Token 并运行：
   ```bash
   hf auth login
   python scripts/download_models.py --sam3d
   ```

---

## 📂 项目目录结构

```text
video-to-3d-mocap/
├── app.py                        # 启动本地 Web 工作台 (http://127.0.0.1:7860)
├── cli.py                        # 命令行批处理工具
├── mocap/
│   ├── config.py                 # 路径、硬件设备与 Blender 自动探测
│   ├── tracking.py               # 多人检测、跨帧轨迹拼接、幽灵轨迹抑制与非标角色回退
│   ├── skeleton.py               # 59 关节 Mixamo 兼容骨架、旋转矩阵求解与半身下肢脑补
│   ├── temporal.py               # 异常尖峰剔除、骨盆相对插值、四元数平滑与地面防穿模对齐
│   ├── pipeline.py               # 端到端多人视频动捕流水线
│   ├── exporters.py              # BVH / NPZ / Three.js JSON / Blender FBX 导出器
│   ├── visualize.py              # 2D 全身骨骼重投影验证视频渲染
│   └── backends/
│       ├── mediapipe_backend.py  # YOLOv11-pose + MediaPipe 3D 融合后端
│       └── sam3d_backend.py      # Meta SAM 3D Body 后端封装
├── blender_scripts/
│   ├── build_mannequin_fbx.py    # Blender 无头模式自动生成 3D 人体白模与蒙皮 FBX/.blend
│   └── retarget_in_blender.py    # Blender 内一键动作迁移脚本 (Mixamo/Rigify/UE5)
├── webapp/
│   ├── server.py                 # FastAPI 异步任务服务
│   └── static/                   # Web 前端与 Three.js 3D 白模预览器
└── scripts/
    ├── download_models.py        # 模型权重与依赖一键下载脚本
    └── sam3d_apple_silicon.patch # SAM 3D Body 的 Apple Silicon MPS 兼容补丁
```

---

## 🤝 参与贡献 (Call for Contributors)

本项目还有非常多值得深挖的方向（例如接入 **GVHMR / WHAM** 相机运动解耦、**HaMeR** 精细手部捕捉、物理防滑步 IK、Blender 插件化等）。
欢迎查看 [CONTRIBUTING.md](CONTRIBUTING.md) 或直接在 Issues 中交流想法！

## 📄 开源协议

本项目采用 [MIT License](LICENSE) 免费开源。
