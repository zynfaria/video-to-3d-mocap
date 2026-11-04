# 贡献指南 (Contributing Guide)

非常欢迎任何对 **3D 动作捕捉、计算机视觉、Blender 动画绑定、游戏/影视管线** 感兴趣的小伙伴加入共建！

---

## 🎯 当前最需要社区一起完善的方向 (Roadmap & Help Wanted)

1. **高精度 3D 全身与手部姿态引擎扩展 (`mocap/backends/`)**
   - 接入 **GVHMR / WHAM / HaMeR / WiLoR** 等支持相机运动解耦（Moving Camera）与精细五指手势捕捉的后端；
   - 优化多人紧密互动（如格斗、拥抱、双人舞）下的遮挡抗串位与深度排序。
2. **物理动力学与防滑步优化 (`mocap/temporal.py` & `mocap/skeleton.py`)**
   - 引入更精准的足底接触检测（Foot Contact Detection）与全周期 IK 锁脚解算，彻底消除复杂步伐下的地面滑步；
   - 增强半身/特写视频的下半身步态脑补（基于上肢重心摆动预测自然迈步）。
3. **三维软件生态与一键重定向 (`blender_scripts/`)**
   - 完善 **Blender Rigify / Auto-Rig Pro / Mixamo / Unreal Engine 5 Mannequin / Unity Humanoid / MMD / VRM** 的骨骼映射预设；
   - 开发独立的 **Blender Add-on 插件面板**，支持在 Blender 内直接拖入视频生成白模与骨骼动画。
4. **非标/卡通/动物/毛绒角色泛化 (`mocap/tracking.py`)**
   - 接入 Open-Vocabulary 检测（如 YOLO-World / GroundingDINO）与 RTMPose-WholeBody，提升对二次元、毛绒玩偶、四足/异形角色的开箱即用追踪能力。
5. **前端交互与时间轴编辑器 (`webapp/static/`)**
   - 在 Three.js 预览器中增加帧级关键帧微调、轨迹曲线平滑调节、多人角色重命名与单独开关导出。

---

## 🛠️ 本地开发环境搭建

```bash
# 1. 克隆仓库
git clone https://github.com/cg960/video-to-3d-mocap.git
cd video-to-3d-mocap

# 2. 创建虚拟环境并安装依赖 (Python 3.10 - 3.12)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. 下载基础模型权重与前端依赖 (YOLOv11 + MediaPipe Heavy + Three.js)
python scripts/download_models.py

# 4. 启动本地 Web 工作台
python app.py
```

---

## 📬 提交 Pull Request 流程

1. Fork 本仓库并新建分支：`git checkout -b feat/your-feature-name`
2. 保持代码结构清晰（后端算法放在 `mocap/`，Blender 脚本放在 `blender_scripts/`，前端放在 `webapp/`）
3. 使用测试视频验证 `python cli.py test.mp4 -o outputs/test` 能正常生成 `.fbx`、`.bvh`、`.blend` 与 `overlay.mp4`
4. 提交 Pull Request，并在描述中附上改动说明或效果对比截图/动图！
