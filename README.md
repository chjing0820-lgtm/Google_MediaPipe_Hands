# Gemini 2 + MediaPipe 灵巧手遥操作映射模块

**位置**：`D:\WorkFiles\Orbbec_Gemini2\Google_MediaPipe_Hands`
**数据源**：Orbbec Gemini 2（硬件 D2C 对齐深度）+ MediaPipe HandLandmarker（21 点）
**输出**：逐帧 JSON（手腕 6D 位姿 + 五指三维关节角 + 状态），可直接喂给灵巧手/机械臂控制器

---

## 1. 数据流与约束

```
Gemini2 彩色流 ──┐
                 ├─(硬件 D2C，逐像素对齐)─ 深度图(640×480, m)
Gemini2 深度流 ──┘                              │
                                                ▼
MediaPipe HandLandmarker ── 21 点像素 (u,v) ── 5×5 邻域中值深度
                                                │  0.2–1.5 m 内有效
                                                ▼
                            反投影 (fx,fy,cx,cy 每帧从 color_profile 读取)
                                                │
                         ┌──────────────────────┴──────────────────────┐
                         ▼                                             ▼
             五指关节角 mcp/pip/dip                     腕部 6D 位姿（0-5/0-17 掌面 + 0-9 朝向）
                         └──────────────────────┬──────────────────────┘
                                                ▼
                                   手势门控 → 规范 JSON
```

四条硬约束在代码里是写死的，不是"建议"：

1. **禁止软件对齐**：只启用 `get_d2c_depth_profile_list(...)+OBAlignMode.HW_MODE`；某帧深度与彩色尺寸不一致直接报错丢弃，绝不调用 `AlignFilter`。
2. **深度单位米**，只信 `[0.2, 1.5] m`；邻域有效像素 < 8 → 该点 invalid。
3. **不使用 MediaPipe 的 `landmark.z`**（相对腕部归一化深度），Z 只来自深度图。
4. **内参每帧回读**彩色流 profile，变化时打印提示。

---

## 2. 目录结构

```
Google_MediaPipe_Hands/
├─ config.json                  # 运行参数（深度范围/邻域、相机档位、手势、平滑）
├─ requirements.txt
├─ main.py                      # 命令行实时遥操作（JSON 打印 / JSONL 落盘 / 预览窗口）
├─ gui_app.py                   # Tkinter 上位机
├─ run_gui.bat / run_cli.bat / run_demo.bat / run_tests.bat
├─ models/hand_landmarker.task  # MediaPipe 手部模型（7.4 MB，已随项目提供）
├─ models/gesture_recognizer.task # 官方手势分类模型（8.0 MB）
├─ hand_teleop/
│  ├─ config.py                 # 默认参数 + 硬约束校验
│  ├─ types.py                  # Intrinsics / CameraFrame / LandmarkResult / TeleopResult
│  ├─ camera.py                 # Gemini2 采集（硬件 D2C、mm→m、逐帧内参）
│  ├─ detector.py               # MediaPipe GestureRecognizer（默认）/ HandLandmarker
│  ├─ handpose.py               # 语义手势识别（19 类，3D 几何 + 官方 canned 融合）
│  ├─ jitter.py                 # 21 点一欧元滤波（压 2D 抖动）
│  ├─ gesture.py                # 手势分类（ONNX 插件 + 几何回退）
│  ├─ depth_sampler.py          # 步骤1：5×5 中值深度
│  ├─ kinematics.py             # 步骤2/3/5：反投影、关节角、腕部旋转矩阵
│  ├─ solver.py                 # 步骤4 + 组装 JSON + 可选 EMA 平滑
│  ├─ schema.py                 # JSON 规范校验（结构 + 角度范围 + 旋转正交性）
│  ├─ overlay.py                # 叠加显示（有效点绿 / invalid 红 / 角度 / 状态）
│  ├─ synthetic.py              # 合成手数据源（无相机也能跑通全链路）
│  └─ pipeline.py               # 采集→检测→分类→解算→可视化 的统一入口
├─ tools/
│  ├─ offline_demo.py           # 离线演示（打印 JSON + 存图到 Log/）
│  ├─ capture_dataset.py        # 采集手势数据集（训练分类网络用）
│  ├─ compare_gesture_2d_3d.py  # 2D 旧判据 vs 3D 新判据对比图（真实手照片）
│  ├─ check_handpose.py         # 离线语义手势验证（照片 → 类别，出对照图）
│  ├─ depth_quality.py          # 深度质量诊断（激光开/关 A/B）
│  ├─ stability_test.py         # 手势稳定性实测（真机 + 手）
│  └─ window_shot.py            # 窗口截图（开发自检）
├─ tests/test_core.py           # 105 项算法自检（无相机、无 GUI 依赖）
├─ snapshots/                   # GUI 快照输出
└─ Log/                         # 离线演示与自检图片
```

---

## 3. 环境

本机已配置好独立虚拟环境 `.venv`（Python 3.12.10），实测版本：

| 包 | 版本 | 说明 |
|---|---|---|
| pyorbbecsdk2 | 2.1.3 | 要求 py3.12 下 `numpy>=2.1` |
| numpy | 2.5.5 | |
| opencv-python | 5.1.0 | |
| mediapipe | 0.10.35 | 用 **Tasks API**（旧版 `mp.solutions` 在 0.10.3x/1.x 已移除） |
| pillow | 13.0 | GUI 显示 |

重建环境（若换机器）：

```bat
cd /d D:\WorkFiles\Orbbec_Gemini2\Google_MediaPipe_Hands
"C:\Users\<user>\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> MediaPipe 的 `hand_landmarker.task` 已放在 `models\`，离线可用；若缺失，从
> `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` 下载。

---

## 4. 分步验证（建议按顺序，全部可离线完成）

**第 1 步：算法自检（不需要相机）**

```bat
run_tests.bat
```

期望输出以 `全部通过` 结尾（当前 105 项），覆盖：深度 5×5 中值/8 像素下限/0.2–1.5 m 范围、反投影、关节角定义、手势门控、单指（任意一指）、语义手势（手掌/握拳/剪刀手/竖拇指/中指/OK/ILY/摇滚/沙卡/手枪/三指/四指）、旋转矩阵正交性与 det=+1、JSON 规范、合成手端到端精度（3D < 3 mm、角度 < 1.5°）、unknown / insufficient_depth 分支。

**第 2 步：合成数据端到端（不需要相机）**

```bat
run_demo.bat
```

会打印三种手势的完整 JSON，并把叠加图写到 `Log\offline_*.jpg`。合成深度在关键点 5×5 邻域写入真值 Z，因此可以和真值逐项对照。

**第 3 步：接相机跑真实链路**

```bat
run_cli.bat                      :: 相机 + 预览窗口
.venv\Scripts\python.exe main.py --source camera --frames 60 --quiet   :: 只测帧率
```

本机实测（SN `AY6G964009A`，USB2.0，固件 1.4.92）：

- 彩色 `640×480@30`（MJPG），硬件 D2C 输出深度 `640×480`（原生 640×400），逐帧同尺寸
- 内参 `fx=517.90  fy=517.76  cx=322.31  cy=241.84`
- 稳定 30 fps（MediaPipe + 解算 + 叠加全流程），单帧解算耗时 < 1 ms

**第 4 步：GUI**

```bat
run_gui.bat
```

**第 5 步：语义手势离线验证（不需要相机）**

```bat
.venv\Scripts\python.exe tools\check_handpose.py
```

用项目 `Log\` 下的手型照片跑"检测 → 平面深度 → 手势判定"，打印类别并拼出 `Log\handpose_samples.jpg`。注意它用 0.60 m 平面深度替代真实深度，只验证"关键点 → 手势"这一段；食指正对镜头这类透视缩短的情况在真机上会更准。

---

## 5. 真实手操作要点

- 手掌距离相机 **0.35–1.0 m**（模块只在 0.2–1.5 m 内工作，过近过远都会 invalid）。
- **手掌正对相机、手指张开朝上或斜前方**。手指正对镜头（透视缩短）时，2D 关键点会挤在一起，PIP/DIP 可能落到背景深度上，出现 160°+ 的异常角——这是"2D 关键点 + 深度图"方案的固有边界，不是解算错误。
- 避免强逆光、深色桌面、与手掌同深度的物体遮挡。
- 检测到的手只跟第一只（`max_hands=1`）。
- 手势判定用的是 3D 直线度 + 距腕比（不是 2D 夹角），所以手掌前倾/后仰不影响伸指数；判定口径与阈值见 §12.1。

---

## 6. 上位机（gui_app.py）说明

顶部：数据源（`camera`/`synthetic`）、手势模式（`auto`=分类网络 / `manual`=手动指定）、开始/停止、保存快照、深度预览开关。

左侧：实时画面。绿点=深度有效，红圈=invalid；右上角显示 `gesture/status/valid/fps/wrist xyz/内参`；右下角是每指三关节角。

右侧：设备与内参、五指角度表、完整 JSON（可直接复制给下位机）。

快照（`snapshots\snapshot_时间戳\`）包含：`color.jpg`、`depth_raw16.png`（mm）、`depth_color.jpg`、`overlay.jpg`、`teleop.json`、`landmarks.json`。

命令行启动参数：`--source camera|synthetic`、`--autostart`、`--gesture 3_finger`、`--config`。

---

## 7. 输出 JSON 语义

```json
{
  "gesture": "5_finger",
  "hand_pose": {
    "class": "open_palm", "label": "手掌", "confidence": 1.0,
    "fingers": ["thumb", "index", "middle", "ring", "pinky"],
    "source": "fused"
  },
  "wrist_pose": {
    "position": {"x": 0.01, "y": -0.03, "z": 0.5997},
    "rotation_4x4": [[-0.998, -0.054, 0.001, 0.01],
                     [-0.054, 0.996, 0.071, -0.03],
                     [-0.005, 0.070, -0.998, 0.5997],
                     [0, 0, 0, 1]]
  },
  "finger_angles": {
    "thumb":  {"mcp": 10.62, "pip": 30.72, "dip": 24.43},
    "index":  {"mcp": 37.91, "pip": 46.97, "dip": 30.97},
    "middle": {"mcp": 41.52, "pip": 50.19, "dip": 32.61},
    "ring":   {"mcp": 38.73, "pip": 46.81, "dip": 31.31},
    "pinky":  {"mcp": 32.79, "pip": 41.3,  "dip": 26.11}
  },
  "valid_landmark_count": 21,
  "status": "ok"
}
```

| 字段 | 语义 |
|---|---|
| `gesture` | 规范手势类别，保持 `{n}_finger` 口径不变；握拳/捏合/OK 这类规范里没有的手型才输出语义名 |
| `hand_pose.class` | 语义手势类别（19 类，见第 13 节），`unknown` 时 `fingers=[]` |
| `hand_pose.label` | 该类别的中文名（GUI 大字面板用的就是它） |
| `hand_pose.confidence` | 0–1，几何与官方 canned 一致时会 +0.1（上限 0.99） |
| `hand_pose.fingers` | 这类手势允许参与指令的手指；三/四/二指类给的是实际伸出的指 |
| `hand_pose.source` | `geometry` / `canned` / `fused` / `none`，便于排查是哪一路判出来的 |
| `wrist_pose.position` | 关键点 0 的相机坐标 XYZ，单位 m，精度 0.1 mm |
| `wrist_pose.rotation_4x4` | 列向量 `[x y z]`：`y`=腕→中指MCP，`z`=掌面法向 `(0-5)×(0-17)`，`x=y×z`；右手系、det=+1，可直接做手眼外参 `T_base_hand = T_base_cam @ R` |
| `finger_angles.*` | 三关节弯曲角，度，`θ = 180° − angle(BA,BC)`，伸直=0；`null` = 该指未被手势要求输出或关键点 invalid |
| `mcp/pip/dip` 的取点 | 统一用"腕 + 四指节"五点链在中间三关节测量：食指~小指 mcp=(0,MCP,PIP)@MCP、pip=(MCP,PIP,DIP)@PIP、dip=(PIP,DIP,TIP)@DIP；拇指 mcp=(0,CMC,MCP)@CMC、pip=(CMC,MCP,IP)@MCP、dip=(MCP,IP,TIP)@IP |
| `valid_landmark_count` | 深度有效的关键点数 0–21 |
| `status` | `ok`：腕部位姿可用且至少一路手指指令可用；`gesture_unknown`：手势为 unknown，全部角度 null；`insufficient_depth`：无有效点、或腕部链路（0/5/17/9）不可用、或手势要求的手指全无角度 |

手势门控：`1_finger`→只输出**实际伸出的那一根**（`diag.single_finger` 会写明是哪根；手动指定 `1_finger` 时无几何信息，输出五指全部角度），`2_finger`→拇指+食指，`3_finger`→+中指，`4_finger`→+无名指，`5_finger`→五指，`unknown`→全部 null。

> 规范里只有 2–5 指；`1_finger` 是本模块的**扩展类别**，由 `gesture.allow_single_finger`（默认开）控制：**任意一根**伸直 + 其余四指中至少 3 根判为蜷曲。所以食指指人、拇指点赞、单独翘中指/无名指/小指都能判出来，具体是哪根看 `finger_angles` 里唯一非 null 的那一项。若上位机严格只接受规范五类，把该开关置 `false` 即可回退。

每帧还带一份 `diag`（不进 JSON）：逐点 `u,v,z,有效邻域像素数,xyz`、原始五指角（未门控）、`hand_pose` / `hand_pose_conf` / `hand_pose_reason` / `hand_pose_source` / `extended` / `folded` / `pinch_ratio` / `canned` / `canned_score`、内参与解算耗时——上位机与日志用。

---

## 8. 与机械臂 / 灵巧手对接

```python
from hand_teleop import TeleopPipeline, load_config

pipe = TeleopPipeline(load_config("config.json"), source="camera")
pipe.start()
try:
    while True:
        step = pipe.step()
        if step is None:
            continue
        p = step.result.payload
        if p["status"] != "ok":
            continue                      # 保持上一帧指令 / 进入保护位
        pos = p["wrist_pose"]["position"] # m, 相机坐标系
        R   = p["wrist_pose"]["rotation_4x4"]
        ang = p["finger_angles"]          # deg，未要求的手指为 null
        # 1) 相机系 → 基座系：T_base = T_base_cam @ T_cam_hand（手眼标定结果）
        # 2) 位置做 20–30 Hz 低通（或 config 开 smoothing），角度按型号标定表换算编码器量程
        # 3) 灵巧手常见映射：angle_deg → 0..1000 的行程比例
finally:
    pipe.close()
```

角度/位姿的时序平滑可在 `config.json` 打开：`"smoothing": {"enabled": true, "alpha": 0.5}`（默认关闭，保证逐帧输出与规范完全一致）。

---

## 9. 手势分类网络替换

仓库内的几何回退（按手指伸展数分类）只用于打通链路，**精度不足以替代训练网络**。替换流程：

1. 采数据：`python tools\capture_dataset.py`，按 `1/2/3/4/5` 打标签，`s` 保存 → `dataset\samples.npz`（`features` 63 维：21 点以腕为原点、最大半径归一化后的 `(x,y,0)`；`labels` 字符串）。
2. 训练任意小网络（MLP/1D-CNN 均可），5 类输出顺序必须为 `2_finger, 3_finger, 4_finger, 5_finger, unknown`。
3. 导 ONNX，在 `config.json` 填 `"gesture": {"onnx_model": "models/gesture.onnx", "mode": "auto"}`，并 `pip install onnxruntime`。
4. 输入维度 63 或 42（仅 x,y）都支持；输出 logits 或 softmax 均可，最大概率 < 0.5 判 `unknown`。

**但常见手型不必自己训**：项目默认后端已换成 MediaPipe 官方 `GestureRecognizer`，它自带 18 类 canned 手势，与 3D 几何规则融合后覆盖 19 类（第 13 节）。只有在需要识别自定义手型（比如给机械手定义的专用夹具手势）时，才值得走上面的训练流程。

---

## 10. 已知边界与故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动报"不支持硬件 D2C" | 该分辨率/格式无配对深度档位 | 用默认 `640×480 MJPG@30`；不要在 `config` 里乱改彩色档位 |
| `valid_landmark_count` 很低 | 手超出 0.2–1.5 m、反光/深色衣物、逆光 | 调整距离与光照；看 GUI 的"深度预览"确认手部是否有深度 |
| 某根手指稳定 null | 该指任一关键点邻域有效像素 < 8（边缘/遮挡） | 手指分开一点，避免指尖压在其他物体上 |
| 角度出现 160°+ | 手指正对镜头，2D 关键点透视缩短，深度落到背景 | 手掌转向相机、手指不要指向镜头 |
| 退出时卡几十秒（旧版） | MediaPipe 退出时联网上报统计 | 本版 `main.py`/`gui_app.py` 已用 `os._exit` 规避 |
| MediaPipe 初始化报 solutions 不存在 | 装成 1.x 或 0.10.3x 后又调用旧 API | 本模块用 Tasks API，`requirements.txt` 已锁 0.10.35；不要改回 `mp.solutions` |
| 只有 30 fps 上不去 | USB2.0 带宽 + `FULL_FRAME_REQUIRE` 聚合 | 正常；要更高帧率可降到 640×400 或改用 USB3 口 |
| fps 卡在 14–16 且长时间不变 | ① GUI 主线程抢 GIL（最常见）② 彩色流停帧（`Timestamp anomaly`） | 确认 `gui_app.py` 的 `sys.setswitchinterval(0.0005)` 在；看 `camera.restarts` 是否在涨；必要时拔插 USB |
| 手张开却判成 3_finger/4_finger | 旧版 2D 判据被透视缩短误导 | 本版已改 3D 判据（见 12.1）；确认 `gesture.engine="geometry3d"` |
| `wrist=null`、`status=insufficient_depth`，但 valid≥19 | 腕点落在手轮廓/袖子边缘，5×5 有效像素 < 8 | 本版自动边缘修复（见 12.2）；也可把 `depth.edge_repair_tol_m` 放到 0.15 |
| 只伸一根食指却判 unknown | 规范只定义 2–5 指，`min_extended=2` 把单指挡在门外 | 确认 `gesture.allow_single_finger=true`（默认开）；单指需要"其余四指 3 根判蜷曲"，握不紧就加大 `gesture3d.fold_curl_deg`（75→85）或把 `fold_straightness` 放宽到 0.76 |
| 手势在张开/半握之间反复跳变 | 单帧 3D 噪声 | 加大 `gesture.temporal_window`（5→9），或把 `extend_reach_ratio` 降到 1.35 |

---

## 11. 本次交付的实测记录

- `tests\test_core.py`：67 项全部通过（含 invalid / 边缘修复 / 3D 手势 / 五根单指 / 投票 分支）
- `tools\offline_demo.py`：三种手势 JSON 均通过 `validate_payload`，合成手 3D 最大误差 < 3 mm，五指角度误差 < 1.5°（受 1 mm 深度噪声限制）
- 真机：`AY6G964009A` 硬件 D2C 640×480，`fx=517.90 fy=517.76 cx=322.31 cy=241.84`，连续 90 帧 29.9 fps（异步检测），手在 0.55 m 处 21/21 点有效；GUI/CLI 均正常出 JSON

---

## 12. v1.1：手势判不准与"有时很卡"的处理

上一版真机使用时暴露两个问题：手明明张开却判 `3_finger`、`valid=19/21` 时 `wrist=null` 且 `status=insufficient_depth`；帧率偶发掉到 15 fps。定位与改法如下。

### 12.1 手势判不准 → 改用 3D 几何判定（`gesture.engine="geometry3d"`）

旧实现的判据是 **2D 投影关节角**：手掌前倾时手指被透视缩短，2D 夹角提前变"伸直"或变"弯"，于是伸指数算错。现在改为两路互相校验的 3D 判据（`hand_teleop/gesture.py::_finger_state_3d`）：

- **直线度** `straightness = |TIP − 指根| / (三节长度之和)`：伸直 ≈ 0.95–1.0，蜷曲 ≈ 0.5–0.7
- **距腕比** `reach = |TIP − 腕| / |指根 − 腕|`：伸直 ≈ 1.8–2.0，蜷曲 ≈ 1.0（尺度无关，拇指不参与）
- 判伸直：`straightness ≥ 0.90 且 平均弯曲 ≤ 60°`，**或** `reach ≥ 1.45 且 straightness ≥ 0.80`
- 判蜷曲：`straightness ≤ 0.72 或 平均弯曲 ≥ 75°`
- 连续 5 帧多数投票（`gesture.temporal_window`，需 ≥3 帧一致才切换）抑制单帧抖动

实测对比（真实手照片 + 0.60 m 平面深度，同一套关键点）：

| 手型 | 旧 2D 判定 | 新 3D 判定 |
|---|---|---|
| 五指张开 | `unknown` | `5_finger`（status ok，21/21） |
| 握拳 | `unknown` | `unknown`（status gesture_unknown） |
| 剪刀手（食指+中指） | `unknown` | `2_finger`（status ok，21/21） |
| 只伸食指 | `unknown` | `1_finger`（status ok，21/21，只输出食指角） |
| 只伸拇指（点赞） | `unknown` | `1_finger`（status ok，21/21，只输出拇指角） |

`1_finger` 判据：恰好一根指 `extended=True`，且其余四指中至少 3 根 `folded=True`（`decided≥4`，即五指几何都要能算）。不限定是哪一根——食指/中指/无名指/小指/拇指单独伸出都判 `1_finger`，具体哪根看 `finger_angles` 里唯一非 null 项或 `diag.single_finger`。

对比图由 `python tools\compare_gesture_2d_3d.py` 生成，见 `Log\gesture_2d_vs_3d.jpg`（每个样本用独立 detector，避免 VIDEO 模式跨帧跟踪串味）。

真机对照：`Log\gui_v11.png` 为改用 3D 判据后的实测画面——手张开判 `5_finger`、`status=ok`、`valid=21/21`、腕部有 `xyz`、`fps=30.3`；同一场景在改前是 `3_finger` + `wrist=null` + 15 fps（`Log\gui_camera.png` 与用户反馈截图）。

判定口径说明：**半握（curl≈0.5）按 5 指输出**，只有明显蜷曲才降级。这是遥操作场景的取舍——宁可少识别一指，也不要在手张开时丢掉整只手。若要更严格，把 `gesture3d.extend_curl_deg` 调小、`fold_straightness` 调大即可。

### 12.2 腕点落在手轮廓边缘 → 深度边缘修复（`depth.edge_repair`）

`wrist=null` 的真正原因：腕点 0 的下缘贴着衣袖/背景，5×5 邻域内有效像素 < 8 个，按规范直接 invalid，连带 `0-5`、`0-17`、`0-9` 三条链路和全部 `mcp` 作废 → `status=insufficient_depth`。

修复策略（默认开启，规范路径仍可用 `edge_repair=false` 复现）：

1. 首轮仍取 5×5 中值；
2. 对"完全无效"或"与整手中值相差 > 0.12 m"的点，沿"指向有效点像素质心"的方向平移 2/4/6/8 px 重采；
3. 仍失败则退到 7×7（radius=3）；
4. 要求修复值与整手参考深度之差 ≤ `edge_repair_tol_m`，否则保留原值并标 `suspect`。

反投影使用实际采样像素 `(u_sample, v_sample)`（不是原关键点像素），所以修复后 3D 位置依然正确。诊断里多了 `src`（`5x5/shift4/r7`）、`u_sample/v_sample`、`relaxed_points`。

### 12.3 偶发"很卡" → 三个独立原因，逐一压掉

**① Tk 主线程抢 GIL（GUI 里最致命，几乎必然复现）**

`gui_app.py` 的后台线程负责取流+解算，Tk 主线程每帧把图转成 `PhotoImage` 重绘。Python 默认 5 ms 才切换一次 GIL，主线程单次刷图就能占住 GIL 数毫秒，后台线程被压到 **16.3 fps**（实测；GUI 状态栏恰好显示 13–16）。在 `gui_app.py` 开头加 `sys.setswitchinterval(0.0005)` 后，同一场景后台回到 **29.9 fps**，画面照样 30 Hz。这一条比降分辨率管用得多。

**② MediaPipe 同步推理阻塞整条链路**

手靠近/背景复杂时单帧 60 ms+，同步调用会把相机取帧和界面刷新一起拖慢。
→ 新增 `AsyncHandDetector`：推理跑独立线程，主循环只"提交最新帧 + 取最新结果"，旧帧直接丢弃；结果年龄超过 `mediapipe.max_landmark_age_ms`（默认 150 ms）按"无手"处理。主循环稳定 30 fps，控制延迟 ≈ 一帧推理（30–60 ms）。
→ 检测输入分辨率实测对比：320×240 10.9 ms、480×360 9.6 ms、640×480 9.9 ms、原图 8.7 ms——缩小没有收益（GestureRecognizer 自带 letterbox），所以 `mediapipe.input_width/height` 保持 `0`（原分辨率，精度最高），非 4:3 的图片在 `detector._prepare()` 里补黑边后坐标再反算回原图。

**③ 彩色流停帧（USB2.0 固件侧）**

`pyorbbecsdk` 会报 `Timestamp anomaly detected, sensor: Color`，彩色流跌到 0.3–15 fps（深度流仍 30 fps）。反复 start/stop 会诱发。
→ 看门狗：连续 `camera.restart_after_miss`（默认 20）次取不到帧、或 2 s 滑动窗口实测帧率低于 `camera.min_fps_restart`（默认 18）时，自动 `stop + start`；最多重试 `max_restarts`（默认 5）次，两次重启间隔 ≥ 6 s，计数见 `camera.restarts`。

三个开关汇总：

| 配置 | 默认 | 作用 |
|---|---|---|
| `depth.edge_repair` | `true` | 边缘深度修复；`false` = 严格规范路径 |
| `mediapipe.async` | `true` | 异步推理；`false` = 同步（调试用，帧率会掉） |
| `camera.auto_restart` | `true` | 停帧/低帧率自动重启取流 |

**相机彻底停住（0.3 fps 以下、重启也无效）时，最快的办法是拔插一次 USB**——这是 USB2.0 + Gemini 2 的固件侧问题，SDK 里没有可靠的软复位（`device.timestamp_reset()` 会报 `Property not writable`，`device.reboot()` 会让设备重新枚举、程序必须重连）。

---

## 13. 常用手势识别（包版本 1.3.0）

关键点链路已经很准，所以手势识别**不重训网络**，而是在"21 点 3D 坐标"上做几何判定，再与 MediaPipe 官方 canned 分类器融合。这是工业界最常用的两条路子（rule-based on landmarks + pretrained classifier），代价小、可解释、可调参。

### 13.1 识别类别（19 类）

| class | 中文 | 判据要点 | 参与指令的手指 |
|---|---|---|---|
| `open_palm` | 手掌 | 五指都伸直 | 五指 |
| `fist` | 握拳 | 四指中位弯曲 ≥ 100°，且无明确伸直指 | 五指（输出蜷曲角） |
| `ok` | OK | 拇指尖-食指尖距离/掌宽 ≤ 0.55，食指不伸直，中指/无名指/小指至少 2 根伸直 | thumb + index |
| `pinch` | 捏合 | 同上，但其余三指基本蜷曲（compact ≥ 0.72） | thumb + index |
| `victory` | 剪刀手 / Yeah | 食指+中指伸直，无名指+小指蜷曲 | index + middle |
| `pointing_up` | 食指指上 | 仅食指伸直，指尖高于 PIP | index |
| `pointing_down` | 食指指下 | 仅食指伸直，指尖低于 PIP | index |
| `thumbs_up` | 竖大拇指（点赞） | 仅拇指伸直且指尖向上 | thumb |
| `thumbs_down` | 倒竖大拇指 | 仅拇指伸直且指尖向下 | thumb |
| `middle_finger` | 竖中指 | 仅中指伸直 | middle |
| `ring_finger` | 单伸无名指 | 仅无名指伸直 | ring |
| `pinky_finger` | 单伸小指 | 仅小指伸直 | pinky |
| `iloveyou` | 我爱你（ILY） | 拇指+食指+小指伸直 | thumb + index + pinky |
| `rock` | 摇滚 | 食指+小指伸直 | index + pinky |
| `shaka` | 沙卡（打电话） | 拇指+小指伸直 | thumb + pinky |
| `gun` | 手枪 | 拇指+食指伸直，其余蜷曲 | thumb + index |
| `three_fingers` | 三指 | 恰好三根伸直（不含拇指的常规三指） | 实际伸出指 |
| `four_fingers` | 四指 | 恰好四根伸直 | 实际伸出指 |
| `two_fingers` | 两指（非剪刀手） | 恰好两根伸直但不像 V | 实际伸出指 |
| `unknown` | 未识别 | 判定点不足 / 明显矛盾 | 空 |

"手指伸出几根"这件事**任意一根都成立**：只伸中指、无名指、小指都能判成对应的单指手势，不再是"只有食指管用"。

### 13.2 判定流程

1. **手部尺度**：`scale = max(|P5-P17|, 0.6*|P0-P9|)`。握拳时掌宽被压小，单用 `|P5-P17|` 会把距离比值放大 5–7 倍，所以取双尺度上限。
2. **逐指状态**：每根指用三段指节的弯曲角 + 伸直度（`straightness`）+ 朝向（指尖相对 PIP 的像素高度）判 `extended / folded / unknown`。
3. **规则树**：先看 `ext==0`（握拳）→ 再看拇指-食指捏合距离（OK / pinch）→ 再看伸直集合与朝向（单指按朝上/朝下分、双指按 V 形分）→ 最后落到三/四/二指。
4. **官方 canned 融合**：`GestureRecognizer` 自带 18 类，项目映射 7 类（`Closed_Fist / Open_Palm / Pointing_Up / Thumb_Up / Thumb_Down / Victory / ILY`）。
   - 几何与 canned 一致 → `source=fused`，置信度 +0.1；
   - 几何 unknown，或几何置信度 < `canned_override_conf`（0.45）而 canned ≥ `canned_min_score`（0.55）→ 采纳 canned；
   - 两者矛盾 → **以 3D 几何为准**（深度信息比 2D 分类器可靠）；
   - 判定点不足（`decided < min_decided_fingers`=4）时，同样允许 canned 高分兜底。
5. **时序投票**：`solver` 保留最近若干帧的类别直方图（`_phist/_pstable`），连续同类别才切换，抑制单帧抖动。

`GestureRecognizer` 与 `HandLandmarker` 的 21 点实测**完全一致**（逐点差 0.00 px），所以换成前者只多花 1–2 ms，canned 结果是"白送"的。

### 13.3 参数（`config.json` → `handpose`）

| 键 | 默认 | 作用 |
|---|---|---|
| `enabled` | `true` | 关掉则只输出 `{n}_finger` |
| `pinch_ratio` | `0.55` | 拇指尖-食指尖距离 / 手部尺度，小于它算捏合类 |
| `pinch_index_out_min` | `0.45` | 捏合时食指指尖离自己 MCP 的最小伸出度（防止把"指人"误判成捏合） |
| `pinch_index_straightness_max` | `0.85` | 食指太直就不算捏合 |
| `fist_curl_deg` | `100.0` | 四指中位弯曲角阈值 |
| `fist_strong_straightness` | `0.95` | 有手指"明确伸直"时不判握拳 |
| `canned_enabled` | `true` | 是否启用官方 canned 第二判据 |
| `canned_min_score` | `0.55` | canned 单独采纳的最低分 |
| `canned_override_conf` | `0.45` | 几何置信度低于它才允许被 canned 覆盖 |
| `orientation_margin_px` | `6.0` | 指尖相对指节的上下最小像素差（判朝上/朝下） |
| `min_decided_fingers` | `4` | 至少几根指能判才出手势 |

`mediapipe` 段对应的两个新键：`backend`（`gesture` 默认 / `landmarker` 回退）、`gesture_model_path`（`models/gesture_recognizer.task`）。

### 13.4 实测（真实照片 + 平面深度 0.60 m）

`tools\check_handpose.py` 结果（`Log\handpose_samples.jpg`）：

| 样本 | 结果 | 说明 |
|---|---|---|
| 张开手掌 | `open_palm` 1.00 | canned `Open_Palm` 同向 |
| 剪刀手 | `victory` 0.96 | canned `Victory` 同向 |
| 握拳 | `fist` 0.93 | canned 返回 `None`，几何独立判对 |
| OK | `ok` 0.88 | canned 返回 `None`，几何判对 |
| 食指指人（正对镜头） | `thumbs_up` ✗ | 平面深度下食指沿光轴被透视缩短、其余指折叠，几何退化成"仅拇指" |
| 侧向点赞 | `iloveyou` ✗ | 侧视角下 MediaPipe 把食指/小指给成伸直，属关键点误差，不是规则问题 |

这两例在**真机深度**下应该恢复（3D 里食指是沿 Z 方向伸出，不会被压成短指节）；照片验证只覆盖"2D 关键点 → 手势"这一段，不能替代真机。

**性能**：真机 `main.py --source camera` 稳定 30 fps（首帧因模型加载有一次性开销），单帧推理约 9–10 ms，GUI 后台线程 31 fps。

### 13.5 GUI / CLI

- GUI 右侧新增"手势识别"面板：中文大字 + `class · conf · fingers · src`；状态栏 `pose=`。
- 叠加图首行：`pose: open_palm (1.00) gesture: 5_finger`。
- 命令行：`main.py --quiet` 每行追加 `pose=`；`--gesture` 可选值为规范 6 类 + 19 个语义类。
- `hand_pose` 是**新增字段**，`gesture` 仍是规范 `{n}_finger`，旧的 JSON 解析方不用改；要用语义手势就订阅 `hand_pose`。

---

## 14. 深度 / 激光 / IR：用相机自身能力压手势抖动（v1.2 起生效）

Gemini 2 是双目 + 红外结构光（激光投射器）+ 硬件 D2C，深度本身可用，但有三处会让手势"时对时错"：

1. **激光默认是关的**（本机实测 `OB_PROP_LASER_BOOL = 0`）。皮肤、白墙、深色衣料这类弱纹理表面没有投射纹理，双目匹配直接失败，手指边缘大面积丢深度。
2. **指尖深度经常缺失**（TIP 落在手轮廓外沿），五指状态在"伸直/蜷曲"阈值上来回翻。
3. **腕点压在袖口/桌沿**，`wrist=null` → 整帧 `insufficient_depth`，GUI 直接红字 `NO VALID CONTROL OUTPUT`。
4. 另外 MediaPipe 2D 关键点本身就抖 1–3 px，3D 反投影后是毫米级跳动。

对应的四层处理（都可单独关，便于 A/B）：

| 层 | 机制 | 配置 | 默认 |
|---|---|---|---|
| 硬件 | 开激光投射器（只读现值，必要时写入，失败不改） | `camera.laser.enabled` / `energy_level` | `true` / 保持设备档位 |
| 2D | 21 点一欧元滤波（低速强平滑、快动手不拖影，单帧跳 >60 px 自动重置） | `landmark_filter.*` | `true` |
| 深度 | 逐关键点跨帧中值（±5 mm 抖动压到 ±1.5 mm） | `depth.temporal_window` / `temporal_max_jump_m` | `5` / `0.05` |
| 深度 | 指尖 Z 用 pip→dip 线性外推补齐 | `depth.tip_extrapolate` | `true` |
| 深度 | 腕点/拇指根用 4 个 MCP 拟合掌面外推补齐（残差 >3 cm 就放弃） | `depth.palm_plane_fill` 等 | `true` |
| 决策 | 有效点 < 16 时**冻结**手势，不在坏帧上投票跳变 | `handpose.min_valid_points` | `16` |

### 14.1 两个测试程序

```bat
:: 1) 深度质量：同场景激光开关各跑一次，比较有效占比与时间噪声
.venv\Scripts\python.exe tools\depth_quality.py --frames 90 --laser 0
.venv\Scripts\python.exe tools\depth_quality.py --frames 90 --laser 1

:: 2) 手势稳定性：需要把手放进画面，跑 15 s，打印切换率/最长稳定/关节角抖动
.venv\Scripts\python.exe tools\stability_test.py --seconds 15
.venv\Scripts\python.exe tools\stability_test.py --seconds 15 --laser 0    :: A/B
```

`stability_test.py` 的判读口径：`切换率 < 10%` 视为稳定，`最长稳定 ≥ 1 s` 说明投票窗口够用；关节角 `mcp` 抖动 std 反映滤波效果（合成实验里 4.43° → 1.16°）。明细写 `Log\stability_*.jsonl`，两份配置可以直接 diff。

### 14.2 本机实测（无手场景，1.4 m 室内）

| 条件 | 0.2–1.5 m 有效占比 | 中央 ROI | 时间噪声 MAD 中位 |
|---|---|---|---|
| 激光关 | 0.056 / 0.057 | 0.016 / 0.012 | 5.0 / 4.0 mm |
| 激光开 | 0.061 / 0.064 | 0.024 / 0.022 | 5.0 / 5.0 mm |

近场覆盖率提升 10–80%，噪声基本不变——激光是"补纹理"，不是"降噪声"，所以噪声要靠时序中值那一层。**皮肤/袖口处的真实增益需要用 `depth_quality.py` 对着手测**，室内远景不能代表。

### 14.3 仍然存在的限制

- 掌面外推假设手腕与四个 MCP 共面；手腕大幅翻转（手背朝镜头）时会被残差门限拒绝，回到 `wrist=null`。
- 指尖外推只补 Z，不补像素；TIP 关键点本身偏 5 px 时（侧向手势），角度仍会偏。
- 若激光打开后出现深度"斑点噪声"（结构光散斑），把 `camera.laser.enabled=false` 或降 `energy_level` 复测。

## 15. 深度约束的关节角求解（`ik_refine`，可 A/B，v1.3）

### 15.1 问题

像素由 MediaPipe 给（稳），深度由 D2C 给（有噪声）。反投影是

\[ X=\frac{(u-c_x)z}{f_x},\quad Y=\frac{(v-c_y)z}{f_y} \]

深度一抖，X、Y、Z 同时被缩放，指节向量的方向和长度一起变；关节角只看方向，所以角度跟着抖。

### 15.2 做法

真手指有一条硬约束：相邻指节骨长在时间上近似恒定。于是把"深度"当未知量解：

- 未知量：pip / dip / tip 三个关节的深度 \(z_1,z_2,z_3\)，像素 \((u,v)\) 固定不动；
- 约束：\(|P_{k+1}(z)-P_k(z)|=L_k\)，\(L_k\) 取最近 21 帧中值（抗噪）；
- 求解：**解析解（默认）**——逐关节解一元二次方程 \(kz^2-2mz+(c-L^2)=0\)，
  取离实测深度最近的根（无实根取顶点 \(m/k\)），O(1) 无迭代；
  另留 `descent`（坐标下降）做对照，精度略低且慢 4 倍；
- 正则：解析解不需要（方程本身唯一），`descent` 模式才用 \(\sum (z_k-z_k^{meas})^2\)；
- 安全阀：单关节单帧修正上限 60 mm。

像素不参与优化，所以 2D 精度不受影响；深度很准时解≈实测值（近似恒等变换），深度越差修正越明显。

### 15.3 A/B 结果（合成手 + 注入深度噪声，20 帧，单位：度，method=analytic）

| 噪声 σ | 平均关节角误差（关 / 开） | 改善 | middle pip 抖动（关 / 开） |
|---|---|---|---|
| 0 mm | 0.00 / 0.00 | — | 0.00 / 0.00 |
| 2 mm | 1.05 / 0.51 | −51% | 0.92 / 0.28 |
| 5 mm | 2.38 / 1.12 | −53% | 2.19 / 0.63 |
| 8 mm | 3.70 / 2.11 | −43% | 3.41 / 1.12 |
| 12 mm | 5.52 / 3.86 | −30% | 4.86 / 3.30 |

结论：解析解在 2–8 mm 区间把误差降四到五成、抖动降五到七成，比坐标下降版（−31%/−30%/−11%）明显更强，且单帧只多 0.4 ms。

### 15.4 怎么 A/B

```powershell
.venv\Scripts\python.exe tools\ik_ab.py                 # 合成手 A/B 表
.venv\Scripts\python.exe main.py --source camera --ik off --frames 300 --log Log\ik_off.jsonl
.venv\Scripts\python.exe main.py --source camera --ik on  --frames 300 --log Log\ik_on.jsonl
.venv\Scripts\python.exe tools\stability_test.py --seconds 15 --ik off
.venv\Scripts\python.exe tools\stability_test.py --seconds 15 --ik on
```

`config.json` → `solver`：

| 键 | 默认 | 含义 |
|---|---|---|
| `ik_refine` | true | 总开关 |
| `ik_method` | analytic | `analytic` 解析解（快）/ `descent` 坐标下降（慢 4 倍、精度更低） |
| `ik_iters` | 10 | 仅 descent 用的迭代轮数 |
| `ik_step_m` | 0.02 | 仅 descent 用的首轮步长（米） |
| `ik_len_blend` | 1.0 | 骨长先验权重（1=纯时间中值） |
| `ik_len_max_ratio` | 0.25 | 骨长突变阈值，超过判定换手并重置历史 |
| `ik_reg` | 0.02 | 仅 descent 用的深度正则权重 |
| `ik_max_dz_m` | 0.06 | 单关节单帧最大修正 |

JSON 的 `diagnostics.ik_refined` 记录本帧生效的手指数量（0–5）。

### 15.5 代价与限制

- 耗时：解析解单帧求解 0.68 → 1.07 ms（约 +0.4 ms），真机实测稳定 30.0 fps（`--frames 90 --ik on`）；坐标下降版是 0.68 → 4.66 ms，若在 GUI 里感到卡顿，把 `ik_method` 改回 `analytic` 或先关掉 `ik_refine`。
- 只在手指"部分蜷曲/伸直"时收益明显；握拳时三关节挤在一起，骨长先验不稳，靠 `ik_max_dz_m` 保护。
- 先验是时间中值，快速张合（<0.7 s 完成一次）会有轻微滞后。
- 仍是"几何约束"而非学习式方法，不会自己变聪明；要比现有方案更有新意，需要自采数据 + 时序模型，而不是继续加规则。

### 15.6 GUI 掉帧排查（`tools/gui_perf.py`）

「卡」不一定是求解慢。用探针把 worker 与主线程分开计时：

```powershell
.venv\Scripts\python.exe tools\gui_perf.py --seconds 20            # 真机
.venv\Scripts\python.exe tools\gui_perf.py --seconds 20 --source synthetic
```

本机实测（i7-13700KF，Gemini 2 USB2.0，640×480@30）：

| 版本 | pipeline.step 中位 | 主线程渲染 中位 | 显示刷新 |
|---|---|---|---|
| v1.3 初版（坐标下降 + 全尺寸重绘） | 33.4 ms | 14.4 ms | 15.8 fps |
| 解析解 + cv2 缩放/原地换图 | 33.2 ms | 10.7 ms | 15.8 fps |
| 预览限 720 / 轮询 12 ms | 33.2 ms | 9.2 ms | 23 fps |
| 预览限 640 / 轮询 8 ms（当前） | 33.3 ms | 8.0 ms | 25.8 fps（≈ pipeline 帧率） |

结论：主线程 `ImageTk.PhotoImage` + canvas 重绘在 Windows 上约 4–10 ms，`after(30)` 又把刷新钉死在 ~25 fps；把轮询降到 8 ms、只在新帧时原地 `itemconfig`、预览限 640 后，显示帧率与 pipeline 基本对齐（30 fps 相机、面板 fps 显示 30.1）。

可调常量（`gui_app.py` 的 `App.__init__`）：

| 名称 | 默认 | 作用 |
|---|---|---|
| `_poll_ms` | 8 | UI 轮询间隔；调大更省 CPU，调小更跟手 |
| `_preview_max` | 640 | 预览最大边长；越大越清晰但主线程越慢 |

## 16. v1.3 变更记录

- 新增 `hand_teleop/ik.py`：深度约束的关节角求解（骨长先验 + 逐关节一元二次方程解析解），默认开启，`config.json → solver.ik_refine` 可 A/B；单帧求解 0.68 → 1.07 ms。
- 合成噪声 A/B：2–8 mm 噪声下关节角误差降 43–53%，`middle pip` 抖动降 52–69%（`tools/ik_ab.py`）。
- `main.py` 新增 `--ik on|off`；`tools/stability_test.py` 新增 `--ik`；JSON 诊断新增 `diagnostics.ik_refined`。
- GUI 掉帧修复：`ImageTk.PhotoImage` 前改用 `cv2.resize`、画布原地换图（不再 `delete("all")`）、预览限 640 px、轮询 30 ms → 8 ms；实测面板 fps 30.1、显示刷新由 15.8 → 25.8 fps。
- 新增 `tools/gui_perf.py`：分离 worker 与主线程计时，快速定位"卡"在求解还是画图。
- 自检 105 项全绿（新增 `test_ik_refine`，含 2/5/8 mm A/B 断言）。

## 17. v1.4：语义手势准确率

### 17.1 现场症状

四张 GUI 实拍里，四个常见手势全部判错，而且都朝"手指伸得更多"的方向错：

| 实际手势 | 系统判定 | 置信度 | 同一帧的关节角 |
|---|---|---|---|
| 剪刀手 yeah | `three_fingers` 三指伸直 | 0.78 | ring / pinky 为 `-` |
| 握拳 | `thumbs_up` 竖大拇指 | 0.98 | 除拇指外全 `-` |
| 食指向上 | `gun` 手枪 | 0.92 | middle / ring / pinky 为 `-` |
| OK | `open_palm` 手掌 | 0.82 | 五指齐全，但食指 68.8°/29.0° 明显是弯的 |

`valid=21/21` 却出现大量 `-`：像素点都在，缺的是**深度**。

### 17.2 两个根因

1. **手势判定根本没走 Gemini 2 的深度**。`handpose.use_world_landmarks` 原来是 `true`，于是 `pose_p3` 取的是 MediaPipe 的 world landmarks（纯视觉估计、没有真实米制尺度）。而 3D 判据里的 `reach = |TIP−腕|/|MCP−腕|`、拇指外展度 `|TIP−食指MCP|/掌宽` 全是**依赖真实尺度**的量，放在 world 坐标上就等于在猜。
2. **指缝里采到了背景**。蜷曲手指的 DIP/TIP 落在掌心前方或指缝中，5×5 邻域里没有手指像素，中值就取到后面 6–14 cm 的背景。TIP 被拉到远侧后 `reach` 虚高 → 蜷曲被判成伸直（多算一根指），同时该指 4 点不再齐全 → GUI 的关节角整根显示 `-`。

用合成手把这两个条件显式造出来即可复现：干净深度下 yeah→victory、食指→pointing、OK→ok；只把蜷曲指的 DIP/TIP 邻域改成背景，就立刻变成 `three_fingers` 和 `gun`——与现场完全一致。

### 17.3 改动

1. `handpose.pose_source: "depth"`（新默认，可选 `world`）：手势判定改用 Gemini 2 硬件 D2C 深度反投影的真实 3D；`use_world_landmarks` 保留作旧字段回退。
2. `gesture3d.cross_2d: true`：新增 `_finger_state_2d`，四指用像素直线度
   `straight_2d = |TIP − MCP| / Σ相邻关节像素距离`（透视投影近似保比，伸直 ≈0.95、蜷曲 ≈0.55–0.7），
   完全不碰深度。3D 拿不到点时由它兜底；3D 说伸而 2D 明显蜷时以 2D 为准（`reach` 最容易被污染）。
3. 拇指单独处理：`sep_2d = |TIP(4) − 食指MCP(5)| / 掌宽(5↔17)`，阈值 `≥0.80` 伸直、`≤0.62` 蜷曲。
   拇指的"蜷"是内收贴掌而不是折弯，像素上照样是一条直线，直线度判不了它。
4. 新增 `tools/pose_diag.py`：合成五种姿势（yeah / fist / 食指 / OK / 手掌）+ 人为把蜷曲指的 DIP/TIP 邻域写成背景，`--compare` 直接出 2D 交叉 on/off 对照表。

### 17.4 A/B（合成手，0.60 m，背景比手远 6 cm）

| 姿势 | 背景偏移 | 2D 交叉 off | 2D 交叉 on |
|---|---|---|---|
| yeah | 0.12 m | `three_fingers` ✗ 0.91 | `victory` ✓ 0.81 |
| 握拳 | 0.12 m | `fist` ✓ 0.91 | `fist` ✓ 0.81 |
| 食指向上 | 0.12 m | `gun` ✗ 0.91 | `pointing` ✓ 0.89 |
| OK | 0.12 m | `ok` ✓ 0.94 | `ok` ✓ 0.94 |
| 手掌 | 0.12 m | `open_palm` ✓ 0.35 | `open_palm` ✓ 1.00 |

背景污染下判错：off 2 例 → on 0 例；干净深度下五种姿势的判定不变（无退化）。

### 17.5 怎么复测

```powershell
.venv\Scripts\python.exe tools\pose_diag.py --compare          # 合成工况 A/B
.venv\Scripts\python.exe main.py --source camera --frames 90 --quiet
.venv\Scripts\python.exe tests\test_core.py                    # 112 项自检
```

单开关回退：`config.json → gesture3d.cross_2d`（关掉即回到 v1.3 行为）、`handpose.pose_source`（改回 `world`）。

### 17.6 限制

- 手指正对镜头（沿光轴）时 2D 投影缩短，`straight_2d` 会偏低；这种情形由 3D 的 `z_forward` 判据接管，`cross_2d` 不会误杀。
- `pose_source=world` 时不做"指尖被拉到远侧"的深度污染分支（world 的 z 与深度无关），只保留"3D 伸 / 2D 蜷 → 以 2D 为准"。
- 拇指的 0.80 / 0.62 阈值来自合成手比例，真机需按现场手型确认；GUI 里"图标 OK、实心 OK"若有一个判错，改这两个数即可。

### 17.7 顺带修掉的语义 bug：竖大拇指被判成握拳

真机截图里竖起大拇指，画面 `gesture=thumbs_up`，右侧"手势识别"却写"握拳 0.79"。

原因是 `classify_handpose` 的判序把握拳排在最前：四指中位弯曲角 119° 直接命中握拳分支，把"只伸拇指"的手型先截走了。修法是在握拳条件上补两个排除项：

- `not thumb_only`：只伸拇指（`fingers == ["thumb"]`）时不算握拳；
- `not thumb_abducted`：拇指外展度 `thumb_sep ≥ handpose.fist_thumb_sep_min`（默认 0.65）说明拇指是张开的而非压在掌心，也不算握拳。

## 18. v1.4 变更记录

### 18.1 语义手势

- `handpose.pose_source`（新默认 `depth`）：手势判定改用 Gemini 2 硬件 D2C 深度反投影的真实 3D，不再是 MediaPipe world landmarks 的视觉估计；`use_world_landmarks` 保留为旧字段回退。
- `gesture3d.cross_2d`（新默认 true）：新增 `_finger_state_2d`，四指用像素直线度、拇指用像素外展度，3D 缺深度时兜底、3D 与 2D 冲突时以 2D 为准，修"指缝采到背景 → 蜷曲判成伸直"。
- 握拳分支加 `not thumb_only` / `not thumb_abducted`（见 17.7）。
- 新增 `tools/pose_diag.py` 合成诊断台，`--compare` 直接打印 2D 交叉 on/off 判对表。

### 18.2 GUI 与性能

- `_refresh_view` 复用同一个 `ImageTk.PhotoImage`（`self._img_ref.paste(im)`），不再每帧重建 Tcl 图像对象。
- `StepResult` 新增 `read_ts`（该帧从相机取到时的墙钟），状态栏新增 `lat=<ms>`：这是"相机出帧 → 画到屏幕"的端到端延迟，和 `fps`（处理速度）不是一回事，判断卡顿应看这个。
- `tools/gui_perf.py` 修掉 `tick` 未注册 `after` 导致 n=0 的问题（每 50 ms 采样一次），worker hook 上限由 30 s 收到 6 s 并打印 `worker.error`。

### 18.3 实测数据（Gemini 2 / SN AY6G964009A / USB2.0）

| 指标 | 数值 |
|---|---|
| `pipeline.step`（含取帧，无手） | 中位 33.4 ms → 30.0 fps |
| 其中相机 `read`（含等帧） | 约 27–34 ms |
| MediaPipe 检测 | 8.3 ms |
| GUI 面板 fps | 30.0 |
| 状态栏 `lat` | 6 ms |

`ik_refine` on/off 在无手工况下都是 33.4 ms，说明求解不是瓶颈；之前测到的 46.7 ms 是进程启动首组受预热影响，不能作为常态。

### 18.4 已知环境问题（不是代码问题）

彩色流是 MJPG，靠 Windows Media Foundation **硬件解码**。日志里出现过：

```
HResult 0xc00d3704 "由于缺少硬件资源，硬件 MFT 启动流式传输失败"
```

表现为相机起不来、画面黑屏或掉帧。同时开着浏览器视频、剪映、播放器等占用硬解的程序时最容易触发，关掉后重启 GUI 即可恢复。排查卡顿时先看这条日志。

### 18.5 补齐 v1.3 漏传的改动

v1.3 发布时本地有约 30 个文件未提交，`hand_teleop/camera.py`（激光 `energy_level: auto`、硬件滤波、断流自动重启 `_apply_depth_hardware_filters`）、`detector.py`、`overlay.py`、`handpose.py`（`_tip_is_up`）等真实生效的代码不在 v1.3 里，别人 clone 下来跑不出同样的效果。本版一并补入，并新增 `hand_teleop/depth_roi.py`（深度 ROI/背景抑制的独立实现）。

### 18.6 自检

`tests/test_core.py` 共 112 项全绿，含 `test_pose_bg_robust`（污染工况 2D 交叉 on/off 对照，断言 off 必错、on 必对）与竖大拇指用例。

## 19. v1.5：Windows 低延迟运行时（治"卡"）

### 19.1 卡在哪：不是算力

实测这台机器（i7-13700KF，8 P-core + 8 E-core，24 线程；RTX 4060 Ti；16 GB）上，Python 侧一帧只花 8 ms（MediaPipe 检测），`pipeline.step` 中位 33.4 ms 正好卡在 30 fps 的采样节奏上，GPU 全程空闲。**所以"卡"不是算不过来，而是调度和长尾**：

- Win11 会把长时间无窗口交互的 Python 进程打成"效率模式"（EcoQoS / Power Throttling），降优先级、限频、往 E-core 上赶。切到浏览器、最小化再回来之后最容易触发。
- 13 代是大小核，采集线程被调度到 E-core 时，相机等帧的抖动会直接放大到画面上。
- 彩色 MJPG 需要在打开设备阶段拿到 Windows 的视频资源，被别的程序占着就会 `0xc00d3704`。

### 19.2 三件套（`hand_teleop/winperf.py`）

1. **退出 EcoQoS**：`SetProcessInformation(ProcessPowerThrottling)` 把 `EXECUTION_SPEED` 的控制位关掉，进程保持全速。
2. **P-core 绑定**：读 `GetLogicalProcessorInformationEx(RelationProcessorCore)`，按"每物理核 2 逻辑 = 超线程 = P-core"识别（13 代上这个判据比 EfficiencyClass 可靠——实测 P-core 的类号反而更大，按类号会绑反），把采集/推理线程的亲和掩码收到 P-core。
3. **线程优先级**：采集与推理线程 `ABOVE_NORMAL`，Tk 主线程保持 `NORMAL`，抢 CPU 时先保帧。

三个开关都在 `config.json → runtime`：

```json
"runtime": { "high_perf": true, "bind_pcores": true, "worker_priority": "above_normal" }
```

`high_perf: false` 时完全不碰系统设置，用于 A/B 对照。GUI 「设备 / 内参」面板会显示 `runtime: topo 16P(HT) + 8E, P-core, prio+`，一眼能确认是否生效。

### 19.3 A/B 实测（`tools/latency_probe.py`，各 15 s）

| 指标 | runtime 关 | runtime 开 |
|---|---|---|
| `step` p50 | 33.4 ms | 33.4 ms |
| `step` p99 | 39.5 ms | **35.3 ms** |
| `step` max | 51.0 ms | **39.2 ms** |
| `lat` p99 | 9.0 ms | **3.7 ms** |
| **帧间隔 p99** | **73.5 ms** | **35.5 ms** |
| 帧间隔 max | 137.5 ms | **40.0 ms** |

p50 完全不变（本来就满速），**变的是长尾**：帧间隔 p99 从 73.5 ms 掉到 35.5 ms（相当于从"每 2 秒卡一下、一卡就是 2 帧"变成"均匀 30 fps"），max 从 137.5 ms 掉到 40 ms。体感上的"顿"就是这些长尾造成的。

### 19.4 相机格式的实测结论（原计划的"软解绕开硬解"部分）

原设想是换一种彩色格式、绕开 Windows 硬件解码。实测后结论如下，都不是配置问题：

- **YUYV 走不通**：640×480@30 YUYV 单流就要 18.4 MB/s，叠加 640×400@30 Y16 深度再要 15 MB/s，超 USB2.0 实际带宽。`start` 能成功、D2C 档位也有 30 个，但 `wait_for_frames` 连续 20 次全空（0 帧）。这是带宽，不是驱动。
- **MJPG 本来就是软解**：`_frame_to_bgr` 对 MJPG 调 `cv2.imdecode`，实测 640×480 一帧 1.8 ms（`cv2.setNumThreads(1)` 时 p99 2.44 ms），走 libjpeg-turbo，**不碰 Media Foundation**。所以"被显卡硬解抢占"这个假设不成立。
- **`0xc00d3704` 发生在打开设备阶段**，是 Windows 视频资源被别的程序占住，不是解码器抢占。

于是把这一条落成两件更实用的事：

- `Gemini2Camera.start()` 改成 3 次退避重试（0.5 / 1 / 2 s），并对 `0xc00d3704` / `MFT` / `硬件资源` 翻译成中文提示：关掉浏览器视频、剪映、播放器，或换 USB 口。
- GUI 的采集循环把"单帧异常"和"启动失败"分开：单帧异常记到 `last_step_error` 并在状态栏显示 `STEP-ERR:`，然后 `continue`。以前任何一次 `step` 抛异常都会让 worker 线程整体退出，界面永久停在最后一帧——**外观上和"卡死"一模一样**，这本身就是一类假卡顿。

### 19.5 怎么复现与验证

```powershell
.venv\Scripts\python.exe tools\latency_probe.py --seconds 20 --runtime off   # 对照组
.venv\Scripts\python.exe tools\latency_probe.py --seconds 20 --runtime on    # 实验组
```

对照组必须独立进程跑：EcoQoS 一旦退出，同一进程内无法再进入，同进程 A/B 没有意义。

判断卡顿只看两列：**帧间隔 p99** 和 `step` p99。`lat` 是"这一帧相对最近 60 帧里最快到达的那帧多等的时间"（相机时间戳是设备时钟，墙钟偏移取滑动最小值估计），反映调度抖动，不是绝对端到端延迟。

## 20. v1.6：RTMPose + CUDA 关键点后端（换掉 MediaPipe 回归）

### 20.1 为什么要换

v1.4 用几何（像素直线度 + 深度外展度）去救手势分类，但**关键点本身不准的时候，几何规则也救不回来**。MediaPipe 的 hand landmark 是"检测框 → 裁剪 → 回归"，在遮挡、拳型、侧手时会长尾抖动、点位整体漂移（`Log/pose_mp_vs_rtm.png` 里 victory 那格，21 点明显挤在掌心）。RTMPose 是 SimCC（坐标分类）方案，对关键点的空间分布约束更强，开源界公认精度更高。

v1.6 把整条"检测 → 回归"换成 **RTMDet-nano（手部检测）+ RTMPose-m hand5（21 点回归）**，全链路 ONNX Runtime + CUDA，MediaPipe 只保留作为 A/B 对照。

### 20.2 两个模型与来源

| 模型 | 文件 | 输入 | 输出 |
|---|---|---|---|
| RTMDet-nano hand | `rtmdet_nano_8xb32-300e_hand-267f9c8f/end2end.onnx`（3.9 MB） | `[1,3,320,320]` BGR，letterbox | `dets[1,N,5]`(x1,y1,x2,y2,score)、`labels[1,N]` |
| RTMPose-m hand5 | `rtmpose-m_simcc-hand5_..._74fb594/end2end.onnx`（53.8 MB） | `[1,3,256,256]` RGB，ImageNet 归一化 | `simcc_x/y[1,21,512]`（split_ratio=2） |

下载（openmmlab 站点国内可达，`github.com` / `huggingface.co` 在这台机器上不可达）：

```powershell
curl.exe -L -o rtmpose.zip https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip
curl.exe -L -o rtmdet.zip  https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip
```

解压到 `models/` 下（`config.json → pose_refine.det_model / model` 已按解压后的实际路径写好）。

### 20.3 CUDA 装起来的三个坑（照着踩会静默回 CPU）

1. **ORT 版本要和 CUDA 匹配**：`pip install onnxruntime-gpu` 装到 1.32 需要 **CUDA 13**，本机是 CUDA 12 → 报 `Require cuDNN 9.* and CUDA 13.*` 后**静默回落到 CPU**，不报错，只是慢。用 `onnxruntime-gpu==1.20.2`（CUDA 12 + cuDNN 9）。
2. **cuDNN / cuBLAS 走 pip 包**：`nvidia-cudnn-cu12==9.1.0.70`、`nvidia-cublas-cu12`、`nvidia-cuda-nvrtc-cu12`、`nvidia-cuda-runtime-cu12`，不用装 CUDA Toolkit。
3. **少一个 cufft 就起不来**：只装 cudnn+cublas+cudart 时 `LoadLibrary failed with error 126`；补 `nvidia-cufft-cu12` 才成功。这些 DLL 的 `bin` 目录必须在 `import onnxruntime` **之前**塞进 `os.add_dll_directory` + `PATH`，已封装成 `rtmpose.py` 里的 `_preload_cuda_dlls()`（模块导入即执行）。

生效验证：`EP: ['CUDAExecutionProvider', 'CPUExecutionProvider']`。

### 20.4 两种接入方式

`config.json → pose_refine`：

```json
"pose_refine": {
  "enabled": true,
  "mode": "full",
  "engine": "rtmpose",
  "device": "auto",
  "det_model": "models/rtmdet_nano_hand/.../end2end.onnx",
  "model": "models/rtmpose_m_hand5/.../end2end.onnx",
  "pad_ratio": 1.25,
  "score_min": 0.30
}
```

- **`mode: "full"`**：MediaPipe 完全不参与，检测和 21 点都由 RTM 出。**精度最好**，代价是丢掉 MediaPipe 自带的 canned 手势识别（`gesture` 分类只能靠 geometry3d）。
- **`mode: "refine"`**：MediaPipe 先出框和点，RTMPose 在它给的 ROI 上重算一遍替换点位。保留 canned 手势，但多跑一路，且 ROI 由 MediaPipe 的 21 点反推——握拳时 ROI 会缩到掌心，点位会飘（这也是最终选 `full` 的原因）。

命令行切换（`config.json` 的默认值不用动）：

```powershell
.venv\Scripts\python.exe main.py --source camera --pose rtm      # RTMDet+RTMPose
.venv\Scripts\python.exe main.py --source camera --pose mediapipe # 原链路
.venv\Scripts\python.exe gui_app.py --autostart --pose rtm
```

`pose_refine.enabled=false` 或后端初始化失败时自动回退 MediaPipe，不会因为缺模型文件起不来。

### 20.5 实测数据（RTX 4060 Ti）

| 项 | CPU (ORT) | GPU (CUDA) |
|---|---|---|
| RTMPose 单模型 | 6.79 ms (p50) | **2.48 ms (p50) / 3.72 ms (p99)** |
| RTMDet-nano 单模型 | 2.80 ms | — |
| `det.detect`（含 letterbox + 归一化） | — | 5.38 ms |
| `pose.infer_box`（含裁剪 + 归一化 + SimCC 解码） | — | 4.20 ms |
| **全链路** | 28.7 ms | **9.20 ms (p50) / 10.90 ms (p99)** |

真机 `--pose rtm` 跑 40 帧：界面稳定 **30.0 fps**，无掉帧。

要诚实说一句：**9.2 ms 跟 MediaPipe 的 8.3 ms 基本打平，延迟上没有数量级优势**。原因是两个小模型摊上 GPU 的 H2D/D2H + kernel 启动开销，推理本身只占 2.5 ms，剩下的都是预处理和后处理在 CPU 上。RTMPose 在这套链路里换来的是**精度**（见下），不是速度。真要再压延迟，得把预处理也搬到 GPU（TensorRT 或 ORT 的 CUDA 预处理图），那是下一步。

### 20.6 精度对照

`Log/pose_mp_vs_rtm.png`（绿 = MediaPipe，橙 = RTMDet+RTMPose，同一张六格手型图）：

- `open_palm`：两者基本重合。
- `victory` / `thumbs_up` / `ok`：**MediaPipe 的点明显聚在掌心一侧**，RTM 的点分散在真实指节上。
- `fist`：两者都偏挤（拳型本来就难），RTM 略好。

六格全部检出、21/21 点齐全，检测框分数 0.67–0.85。

### 20.7 踩过的两个正确性坑

1. **RTMDet 要 BGR，不是 RGB**。一开始按 RGB 归一化（`mean=[123.675,116.28,103.53]`），框明显偏小、`victory` 格直接检不到手。改成 BGR 均值 `[103.53,116.28,123.675]` 后六格全中。
2. **ROI 应该由检测器给，不能由 MediaPipe 的点反推**。refine 模式下用 21 点算 bbox，握拳时 bbox 缩到掌心，橙点直接飘出拳头；`pad_ratio` 从 1.25 加到 1.6 只能缓解。这条直接促成了 `full` 模式。

### 20.8 v1.6.1 修复："很多时候直接不认识手"

现象：举着手，界面 `pose: unknown (0.00) / valid: 0/21 / wrist xyz: null`，右下角关节角全是 `-`，底栏一闪而过 `LSTEP: ... convert float NaN to integer`，`lm` 年龄一路涨到 100~200 ms。

三个叠在一起的根因：

1. **低置信点置 NaN，把整帧带崩（主因）**。`RTMPoseHand.infer_box` 原来写 `pts_new[~ok] = np.nan`，而 `depth_sampler` 里是 `int(round(float(u)))`——`int(round(nan))` 抛 `ValueError: cannot convert float NaN to integer`。异常发生在 `AsyncHandDetector._loop` 里，被 catch 后 `self._latest = None`，于是**每一帧都没有关键点**，`_latest_ts` 也不更新，`lm` 年龄就一直涨。这不是"检测不到手"，是"结果被异常清空了"。
   - 修：SimCC 的 argmax 位置永远是有限值，低置信只通过 `scores` 往下传，不再置 NaN；`depth_sampler` 开头挡 `NaN/inf`（返回 invalid 而不是抛异常）；`overlay` 跳过非有限点，避免 `astype(int32)` 画出界。

2. **RTMDet 阈值 0.30 对这台相机太紧**。实测真实画面（手贴近镜头、在脸侧、背景是窗帘/椅背）上 RTMDet-nano 的最高分只有 **0.24~0.28**，一直低于阈值 → 整帧检不到。离线六格图能到 0.67~0.85，所以之前离线测试看不出来。
   - 修：`det_score_min` 默认 **0.20**，并加**框保持**：本帧检测失败时用上一帧成功的框放大 1.25× 继续回归（`box_hold_ms: 400`），跟丢不再等于立刻瞎。

3. **跟丢后没有任何兜底**。`full` 模式把 MediaPipe 整个拆掉了，RTMDet 一失败就没第二条路。
   - 修：`fallback_mp`（默认 true）。RTMDet 失败时临时用 MediaPipe 出框、再交给 RTMPose 回归。MediaPipe 实例是懒加载的，且构造时强制 `pose_refine.enabled=false`，只当"出框器"用，不会重复跑两遍回归。

验证数字：`Log/gui_check4.png` 那帧原本 det 分 **0.24 → 检出**；把 `det_score_min` 人为调到 0.9 强制失败后，兜底路径返回 pose 分 0.79 / 0.42 / 0.58，全部有结果。

界面上一眼判断是否健康：`pose:` 后面不是 `unknown (0.00)`、`valid: 21/21`、`lm` 年龄 **< 40 ms**、底栏没有 `LSTEP:`。四项里任何一项不对，就是上面三类问题之一。


