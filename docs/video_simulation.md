# 视频参考 → 机器人接触仿真 → 多相机视频

`video-sim` 将抓苹果实验中可复用的部分整理为配置驱动工具。运行代码位于
`photara_forge/video_sim/`，G1/苹果的物体名和实验参数只放在示例配置生成器里。
运行时不读取旧实验脚本、不拼接修改脚本源码，也不依赖某个机器的盘符。

第一版支持 **URDF 机器人记录重放、刚体道具、指定运动的驱动器和柔顺滑动夹指**。
支持多个夹指、多个自由道具和多个标定相机。它不支持任意布料/软体任务的自动建模，
也不提供全身力矩控制或“只输入任意 RGB 视频就自动还原机器人动作”的能力。
其他 demo 必须提供可用的关节/基座记录，或准备好的物体运动轨迹。

## 安装与依赖

```powershell
python -m pip install -e '.[dev]'
python -m photara_forge video-sim --help
```

需要分别准备：

* 主 Python：仓库已有的 numpy/scipy/OpenCV/Pillow 依赖。
* `runtime.physics_python`：能导入兼容 `stiff_physics` 的 Python。
  可以通过 `source_root`、`native_dir`、`dll_directories` 指向已经构建好的 StiffGIPC。
  工具不会自动编译、安装 wheel 或更改全局 Python 环境。会检查所需 API 并记录实际原生库哈希。
* `runtime.blender` 或 `BLENDER_BIN`：Blender 可执行文件。**OptiX 时序降噪要求支持
  `scene.cycles.use_optix_temporal_denoising` 的定制构建**；普通版本缺少此能力时明确失败。
* NVIDIA OptiX GPU；FFmpeg 和 ffprobe 在 PATH，或在 runtime 中指定 `ffmpeg`/`ffprobe`。
* 可选：安装 BlenDLSS5，且真实 NVIDIA 后端可用。不能以 CPU preview 冒充 DLSS5。

Blender 不需要安装 scipy；规划/IK 与物理在主进程或单独物理 Python 中进行。
工程脚本作为代码执行，因此配置和输入应该来自可信来源；Blender 文件的自动执行被关闭。

## 最小运行与阶段

复制 `examples/video_sim/template.json`，将对象、URDF link、输入路径和校准替换成新 demo。
配置文件中的相对路径基于配置文件目录；可以使用 `${DEMO_ROOT}` 等环境变量。
未解析的变量会报错。

```powershell
$env:DEMO_ROOT = 'D:/my_demo'
$env:BLENDER_BIN = 'D:/tools/blender.exe'
python -m photara_forge video-sim --config examples/video_sim/template.json --out runs/my_demo --until planning
python -m photara_forge video-sim --config examples/video_sim/template.json --out runs/my_demo --resume --until validation
python -m photara_forge video-sim --config examples/video_sim/template.json --out runs/my_demo --resume --until render
```

`--until` 是调试/分段执行，不意味着整体通过。默认运行到视觉验收交接。

| 阶段 | 输入与工作 | 主要产物 |
| --- | --- | --- |
| reference | 整数 ns 时间戳、每相机延迟；读取关节和基座；检查源帧 | `reference.json`, `recording.npz` |
| geometry | 在首帧 URDF 姿态读取 evaluated Blender 网格；构造显式碰撞代理 | `geometry.json`, `collision.npz`, `prepared.blend` |
| planning | 记录 FK、任务空间平滑、配置的位移修正、有限关节 IK/桌面避让 | `trajectory.npz`, `planning.json` |
| physics | StiffGIPC 固定子步、指定驱动器、柔顺夹指、自由道具 | `simulation.npz`, `physics.json` |
| retarget | 将物理中驱动器的实际运动重新拟合回完整 URDF 层级 | `baked_trajectory.npz` |
| bake | 通过真实机器人 link 层级回写手臂/夹指；自由刚体回写物体根节点 | `scene.blend`, 回写误差 |
| validation | 仿真完整性、形变、声明的持续抓持、全视觉网格采样避障与初始支撑 | 数值检查报告 |
| render | 每个镜头连续渲染；核对时序历史；可选真实 DLSS5；编码并解码验证 MP4 | 各相机 MP4、参考对比图 |
| acceptance | 查看全部参考/渲染和结构证据，确认每项视觉要求 | `request.json` / 验收报告 |

输出状态：`checkpointed` 表示已完成指定分段；`awaiting_evidence` 表示缺标定/轨迹等证据；
`awaiting_review` 表示等待视觉验收；`needs_review` 表示检查不通过；`failed` 是执行/数据错误；
**只有所有阶段包括视觉验收通过才返回 `passed`**。CLI 对交接返回 2，失败返回 1，
通过或主动要求的分段完成返回 0。

## 输入约定

### 场景与机器人

复用已有 `.blend`。新对象的照片重建仍走仓库 SAM3 → MoGe → 组件建模 → 联合布局 →
结构/材质/外观验收流程，不用手工 blockout 替代。保留对应感知证据与尺度来源。
`bodies` 中每个物体至少包含 `id`、Blender `object`、`role`。

* `fixed`：静态碰撞环境。
* `kinematic`：指定运动的手掌/工具，不是自由刚体控制器。
* `slider`：StiffGIPC 动态夹指；必须绑定唯一 prismatic drive。
* `free`：自由道具；只由接触/重力决定运动。工具不将其绑到夹爪。

机器人绑定通过 `robot.root_object`、`robot.link_prefix` 或 `robot.links` 映射；
每个机器人 body 声明 `robot_link`。网格相对于 link 的偏移从 evaluated 场景中取得。
基座保持 URDF 米制尺度，不独立缩放手臂或夹指。`animation_root` 可让道具的多个
材质/表面子对象跟随同一自由刚体，避免只移动苹果主体、漏掉果梗。

碰撞代理显式选择：`mesh`（封闭且非零体积）、`convex_hull` 或本地坐标 `box`。
不会偷偷将凹形夹爪凸包化；橡胶垫盒子的形态与范围需要视觉校验。
`support_samples` 可减少凸包取点，但不是物体形状精度保证。

`requires_support: true` 的 body 必须在 `supports` 中声明支撑者。初始 Z-up 接触检查
只有高度间隙和 XY 重叠；完整模块/桌腿/脚底支撑库存、隐藏结构与真实稳定性仍由人/agent 复核。
场景中没有纳入 `bodies` 的房间家具不会自动成为物理碰撞体。
可以用顶层 `evidence: ["perception/workflow.json", "calibration_report.json", ...]`
引用既有 SAM3/MoGe/布局与标定证据；这些文件作为不可变输入进行哈希校验。

### 关节与基座记录

支持 ROS JSONL（`topic` 默认 `/joint_states`，`message.name/position/header.stamp`）或 CSV：

```csv
timestamp_ns,shoulder_joint,elbow_joint,finger_joint
1793004104281933024,0.1,-0.3,0.01
1793004104315266357,0.11,-0.29,0.01
```

URDF 所有非固定、非 mimic 的主动关节必须有值，不会用零补齐。
支持 fixed/revolute/continuous/prismatic、origin 和 mimic，其他关节类型明确拒绝。
基座 CSV：`timestamp_ns,x,y,z,qx,qy,qz,qw`；四元数 xyzw，旋转用 Slerp。
也支持 NPZ 的显式键映射，或有证据的 `base_motion.static_transform`。
超过配置允许的时间覆盖误差会停止，不静默外推长时间动作。

`timeline.reference_camera` 定义统一输出的时间网格，30fps 时第 k 帧为 `(k-1)/30` 秒。
每个相机：`physical_joint_time = image_header_time + state_time_offset_s`。
最近曝光的偏差与同步有效性逐帧保留，尾部缺帧不能假称同步通过。

### 相机与空间标定

格式见 `examples/video_sim/calibration.example.json`。其数值只是占位示意，不能当作真实标定。

* `K` 使用原始图像像素，不能拿缩略图坐标直接填入。
* `T_link_optical` 从 OpenCV optical 坐标映射到 URDF parent link：右 X、下 Y、前 Z。
* `T_scene_ground` 把记录基座的 ground 坐标映射到 Blender 世界，单位米、Z-up。
* 默认按配置应用固定安装外参；`preserve_scene_mount: true` 只适用于已经人工审核过的
  场景相机修正。此时参考对比仍使用配置 K/畸变，外参一致性必须复核。
* 参考对比先用 OpenCV 去畸变；Blender 输出是未畸变 pinhole 图像。
* Blender 的 pixel aspect 只用于表达 fx/fy 比例；视频编码使用方形像素，避免播放器拉伸。

房间 COLMAP 相机和稀疏点只能给出相对尺度，除非有独立米制锚点。
可以先通过静态特征/桌角/地面/脚底与 URDF 联合登记，再写入标定配置。
本版本不自动执行 COLMAP↔机器人视频的全局定位、地平面恢复或尺度优化。
不能因为苹果在渲染里落在桌上，就认为桌子与真实机器人高度已标定准确。
`placement.scale_provenance` 应记录视觉推断及不确定性；缺少测量时不声明毫米级精度。

### 已准备好的运动轨迹

没有测得关节时，可提供 `trajectory.path` 的 NPZ：`times`（秒）、`body_ids`、
`body_transforms`（N×B×4×4）。或者用 `times_key`/`transforms_key` 映射旧文件。
每个 kinematic/slider body 必须有轨迹。轨迹需要覆盖输出时间范围，旋转是 SO(3)，无反射/缩放。
这只重放显式 body 轨迹；不自动生成没有关节记录的完整机器人运动。
当同一配置也提供关节记录，工具检查 body 与 URDF FK 一致；有偏差必须声明有限 IK 任务，
不能把渲染手掌从整个手臂上拆出来独立平移。

## 规划与柔顺夹持

`planning.tasks` 定义 effector body、允许修改的关节、`max_joint_delta` 和
`max_position_error_m`/`max_orientation_error_rad`。支持高斯任务空间平滑和
`translation_offsets: [{time_s, world_delta_m}]`。位移修正是显式的场景判断，
不会将单个二维中心误差直接当作完整三维真值。

`clearance` 在 IK 中以完整视觉网格与固定支撑的保守 AABB 检查桌面间隙。
当记录接近姿态与支撑冲突时，会先有限上移目标点，逐帧记录
`clearance_projection_z_m`；超过任务的 `max_clearance_lift_m`（默认 0.10m）立即停止，
不能无限抬手掩盖场景标定错误。这个投影改变了动作，仍需与参考镜头比较。
这是一种 Z-up 桌面约束，不能代替任意形状障碍物的优化或连续碰撞规划。
共享关节的多个任务会在最终一起复核；本版本不提供耦合的多末端全局求解器。

每个 `drives` 条目声明 child body、kinematic parent、`axis_parent`、`anchor_parent` 和
`limits_m`。限制与目标使用 StiffGIPC 初始状态为零的相对 prismatic 坐标。
示例中的方向/力号专属于 G1 夹指，其他夹爪必须检查符号。
`closure`/`force` 用秒定义开始、结束和值，使用五次平滑过渡，避免突加闭合力。

`physics.hz` 必须是输出 fps 的整数倍。逐子步用刚体插值指定驱动器；使用
`move_kinematic_bodies` 保留自由刚体的摩擦历史。动态夹指使用有限驱动刚度，
自由物体始终不接收指定位置。
可选 `physics.centering` 是有界的预抓取位置反馈：声明 `tracked_body`、`movers`、
`start_s/end_s`、`max_displacement_m`、`max_speed_m_s`；只能改动 kinematic 驱动器。

如使用解析地面，请声明 `physics.ground: {normal, offset_m}`，并只为需要它的 body
开启 `ground_collision`。示例苹果将该平面设在桌面高度，同时排除苹果↔桌子网格碰撞，
避免重复约束。夹指仍与有限桌子碰撞。修改高度后必须重跑规划、仿真和验证。

## 检查、修复和验收

默认数值检查包含有限完整轨迹、相对于初始物体坐标的 affine 形变，避免把原有缩放
误判为仿真变形。`acceptance.holds` 同时检查持续抬起和相对夹爪位置漂移，不能只看最后高度。
`acceptance.clearance_pairs` 使用 evaluated Blender 视觉网格，以配置的 `subframes` 频率采样；
报告写明保守 AABB 和离散采样局限。

```powershell
# 输入/配置未变，重新处理规划及其后所有阶段
python -m photara_forge video-sim --config demo.json --out runs/demo --resume --retry-from planning --until validation
```

每次重试写新 attempt，不修改旧检查点；已通过文件、源图像和关键输入均校验哈希。
修改物理参数、时间范围、相机或规划配置时创建新的 run。
物理的 `simulation.partial.npz` 只供诊断，**不能恢复 StiffGIPC 内部速度/接触/摩擦状态**；
物理重试从开始重新仿真。

首次完整执行会在 acceptance 输出 `request.json`。复制其中 `dependencies`，并为
`camera_scale`、`support_inventory`、`reference_motion`、`all_camera_views`、
`contact_morphology` 各写 `{"passed": true/false, "evidence": ["实际查看的证据/残余问题"]}`。
将文件路径放到配置 `visual_review`，再 `--resume`。此响应路径是唯一允许在原 run
修改的配置项；review 必须匹配当前全部检查点哈希。
不能只写一个 `approved: true` 跳过所需检查。

## 视频输出

`render.samples` 默认 32，关闭自适应提前停止，输出每帧 32 spp。
OptiX 使用 Albedo+Normal 引导和时序历史，关闭 motion blur，逐镜头连续渲染，切换镜头重置。
工具解析 native 日志，要求每个镜头恰好一次 reset，后续 N-1 帧 reuse；只有开关打开但没有
实际时序执行时不会通过。

```json
"render": {
  "samples": 32,
  "cameras": ["head", "wrist_left", "wrist_right"],
  "crf": 17,
  "dlss5": {
    "enabled": true,
    "addon_module": "bl_ext.user_default.dlss5_compositor",
    "settings": {"intensity": 0.65, "local_structure": 0.65, "local_tone": 0.4, "style": "1", "model_passes": 1}
  }
}
```

DLSS5 逐帧检查真实 NVIDIA backend 和 Depth/Motion guide，不允许静默 preview。
由于插件不能直接后处理编码视频，渲染先在系统临时目录完成 PNG/guide，处理后编码
H.264 MP4、校验帧数/方形像素并完整解码；输出目录不交付 PNG 序列。
插件自身 guide cache 可能保留在 Blender 的临时缓存中。
每个 MP4 旁输出抽样的去畸变参考对比图及同步误差；这些是验收证据，不是自动视觉通过。
本工具不会自动覆盖用户输入 `.blend`；检查后的 bake 场景是可独立打开的产物。

## 复用抓苹果 demo

```powershell
python examples/video_sim/make_apple_config.py `
  --scene 'D:/my/robot_pick_apple_simulated.blend' `
  --urdf 'D:/my/g1_29dof_mode_15_with_dex1_1.urdf' `
  --recording 'D:/my/SH-CJ-261023-2-P1-74_videos' `
  --calibration 'D:/my/robot_apple_localization.json' `
  --base-motion 'D:/my/localization_evidence.npz' `
  --trajectory 'D:/my/robot_trajectory.npz' `
  --blender 'D:/tools/blender.exe' `
  --stiff-source 'D:/src/Stiff-GIPC' --native-dir 'D:/src/Stiff-GIPC/build_311/Release' `
  --dll-dir 'D:/python/Lib/site-packages/stiff_physics/_native' `
  --dlss5 --out runs/apple_config.json

python -m photara_forge video-sim --config runs/apple_config.json --out runs/apple_reusable --until validation
```

生成器保留苹果实验已知的夹指垫形状、估计质量/摩擦、闭合时序和约 60.4cm 桌面高度。
这些数值**只属于这个 demo**；更换视频后需重新检查。
可用 `--frames 6` 做短序列 smoke；这不验证抓持和完整动作。
不提供 `--trajectory` 时使用原始关节 FK；工具不承诺原始记录在当前估计场景里能抓住苹果。
完整重跑不保证与旧 scene 的每个物理步骤逐位一致，也不能消除原有相机/尺度系统误差。

## 验证

```powershell
python -m pytest tests/test_video_sim.py -q
```

测试检查 ns 时钟精度、时间覆盖、Slerp、URDF FK/mimic、SO(3) 插值、native COM 转换、
自由物体不接收指定运动、抓持失败门控、Triangle/AABB SAT、检查点改动检测和视觉 review 绑定。
真实 StiffGIPC/Blender/GPU 集成需要本地配置环境；在没有 GPU 的 CI 中不声称运行了真实仿真。

本次实现已用现有 G1/苹果场景完成 6 帧三镜头集成 smoke：真实 StiffGIPC 动态夹指与自由苹果、
有限 IK/桌面避让、动画回写、视觉网格检查、32 spp OptiX Albedo+Normal 时序降噪、
NVIDIA DLSS5 Depth/Motion 与三路 MP4 编码/完整解码均通过。
每镜头日志为一次 reset、五次 reuse，DLSS5 分别处理六帧。
不提供视觉 review 时正确停在 `awaiting_review`。该短序列测试不证明完整抓持或新 demo 的视觉还原精度；
本次封装没有重新跑完整 252 帧抓取验收。
