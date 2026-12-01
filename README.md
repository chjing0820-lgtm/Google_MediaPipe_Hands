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
├─ hand_teleop/
│  ├─ config.py                 # 默认参数 + 硬约束校验
│  ├─ types.py                  # Intrinsics / CameraFrame / LandmarkResult / TeleopResult
│  ├─ camera.py                 # Gemini2 采集（硬件 D2C、mm→m、逐帧内参）
│  ├─ detector.py               # MediaPipe Tasks HandLandmarker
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
│  └─ window_shot.py            # 窗口截图（开发自检）
├─ tests/test_core.py           # 67 项算法自检（无相机、无 GUI 依赖）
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

期望输出以 `全部通过` 结尾，覆盖：深度 5×5 中值/8 像素下限/0.2–1.5 m 范围、反投影、关节角定义、手势门控、旋转矩阵正交性与 det=+1、JSON 规范、合成手端到端精度（3D < 3 mm、角度 < 1.5°）、unknown / insufficient_depth 分支。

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
| `wrist_pose.position` | 关键点 0 的相机坐标 XYZ，单位 m，精度 0.1 mm |
| `wrist_pose.rotation_4x4` | 列向量 `[x y z]`：`y`=腕→中指MCP，`z`=掌面法向 `(0-5)×(0-17)`，`x=y×z`；右手系、det=+1，可直接做手眼外参 `T_base_hand = T_base_cam @ R` |
| `finger_angles.*` | 三关节弯曲角，度，`θ = 180° − angle(BA,BC)`，伸直=0；`null` = 该指未被手势要求输出或关键点 invalid |
| `mcp/pip/dip` 的取点 | 统一用"腕 + 四指节"五点链在中间三关节测量：食指~小指 mcp=(0,MCP,PIP)@MCP、pip=(MCP,PIP,DIP)@PIP、dip=(PIP,DIP,TIP)@DIP；拇指 mcp=(0,CMC,MCP)@CMC、pip=(CMC,MCP,IP)@MCP、dip=(MCP,IP,TIP)@IP |
| `valid_landmark_count` | 深度有效的关键点数 0–21 |
| `status` | `ok`：腕部位姿可用且至少一路手指指令可用；`gesture_unknown`：手势为 unknown，全部角度 null；`insufficient_depth`：无有效点、或腕部链路（0/5/17/9）不可用、或手势要求的手指全无角度 |

手势门控：`1_finger`→只输出**实际伸出的那一根**（`diag.single_finger` 会写明是哪根；手动指定 `1_finger` 时无几何信息，输出五指全部角度），`2_finger`→拇指+食指，`3_finger`→+中指，`4_finger`→+无名指，`5_finger`→五指，`unknown`→全部 null。

> 规范里只有 2–5 指；`1_finger` 是本模块的**扩展类别**，由 `gesture.allow_single_finger`（默认开）控制：**任意一根**伸直 + 其余四指中至少 3 根判为蜷曲。所以食指指人、拇指点赞、单独翘中指/无名指/小指都能判出来，具体是哪根看 `finger_angles` 里唯一非 null 的那一项。若上位机严格只接受规范五类，把该开关置 `false` 即可回退。

每帧还带一份 `diag`（不进 JSON）：逐点 `u,v,z,有效邻域像素数,xyz`、原始五指角（未门控）、内参与解算耗时——上位机与日志用。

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
→ 检测输入降到 `320×240`（`mediapipe.input_width/height`），归一化坐标按原图尺寸放大；实测单帧 8.6 → 6.6 ms。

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
