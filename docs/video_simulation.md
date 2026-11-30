# 视频参考 → 机器人接触仿真 → 多相机视频

## 桌面位置随机化

固定站位时，可以用 `--bounds` 定义原位周围的矩形测试区。加 `--include-boundary` 会额外测试四个角和四条边的中点。报告分别统计原位、随机点和边界点，边界失败也会使批次进入 `needs_review`。建议先从原位附近的小范围起步，再用不同随机种子复测后扩边。测试通过仅覆盖实际运行的点。

用 `--xy X Y` 可以指定水果中心在 Blender 世界坐标中的绝对位置（米）。可重复提供多个点。它和相对原位随机采样的 `--bounds` 二选一。每个点独立通过桌面支撑、IK、接触仿真和 Blender 回写门控，适合逐点检查桌面的覆盖范围。

```powershell
python -m photara_forge randomize-pick --config runs/apple_config.json --out runs/apple_targets --fruit apple --palm palm --support table --xy -0.12 -0.02 --xy -0.20 0.04 --approach 3 4.7
```

指定的是当前姿态下水果网格的 XY 包围盒中心。站位、手和参考动作的朝向保持由基线配置决定。桌面边缘、障碍物附近或需要换站位的点可能失败，单个点通过也不代表附近所有点通过。

从单水果的接触式抓取配置出发。配置需声明固定桌面、自由水果、两根对向驱动夹指、一个手掌 IK 任务，以及一段持续抬起和抓持的 `acceptance.holds` 窗口。

```powershell
python -m photara_forge randomize-pick --config runs/apple_config.json --out runs/apple_xy_42 --fruit apple --palm palm --support table --bounds -0.02 0.02 -0.02 0.02 --approach 3 4.7 --samples 4 --seed 42
```

XY 是相对于基线水果位置的 Blender 世界米制偏移，顺序为 X 下限、X 上限、Y 下限、Y 上限。开始和结束时间以输出首帧为零，在闭合前完成目标过渡。每个样本保留水果高度和姿态，并检查全水果投影是否在桌面凸轮廓的边缘余量内。采样区应避开桌洞和障碍物。

工具为每个位置写独立配置和工作流，重新求解手掌运动并执行接触仿真。结果写入 `results.json`，单列原位基线，随机样本的成功率包含所有失败。抓取通过需要持续抬起、相对夹爪稳定、通过声明的避碰检查，而且抓持窗口内有实测的双指同时接触。默认 80% 的仿真子步每指至少检测到 0.05 N，可在基线 `acceptance.holds` 中调整。接触统计使用 StiffGIPC 原生 `get_contacts`。

使用 `--prepare-only` 只生成配置。使用同样参数加 `--resume` 继续。批量跑到物理验证，选定样本可单独运行 `video-sim --resume --until render`。目标位置取自仿真场景中的采样值。视频定位精度需另外评估。

报告还记录抓持窗口内每指与水果之间的净接触力峰值。若有可信的夹持力上限，可给 hold 配置 `max_contact_force_n`，超限即失败。驱动器本身的力限制使用 `drives[].max_drive_force_n` 和 `physics.audit_drive_substeps`。未配置上限时，批量成功率只统计接触、运动和几何指标。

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
凹形盘子、香蕉可显式使用 `collision: {"type": "mesh", "target_triangles": 1600}`；
这需要可选 `fast_simplification` 包，只简化碰撞网格，保留原视觉网格，并重新检查封闭性与体积。
它不会将盘子的凹槽填成凸包；简化后的接触形态仍需查看。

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
长序列可用 `planning.warm_start_path` 指向先前 `trajectory.npz` 或失败尝试的
`ik_candidate.npz`，仅作 IK 初值；原始关节、URDF 限制和误差门限仍全部检查。
候选关节每 60 帧保存，首次不可达即停下并记录帧号，避免丢失整段诊断。
`planning.tasks[].orientation_weight` 调整求解目标的旋转权重，不能替代姿态误差验收。
`pin_initial_pose: true` 保持首帧原始末端目标，防止平滑改变已经准备好的接触初态。
`planning.joint_offsets` 可按关节声明 `[{"time_s": ..., "value": ...}, ...]` 命令修正，
使用五次平滑插值并检查 URDF 限制；原始关节记录不被改写，修正另行保留。
持盘阶段可在任务的 clearance 中声明 `body: "plate"`、`carried_by: "palm"` 和
`start_s/end_s`，仅以初始相对位姿预测携带物的避障包络。盘子在物理阶段仍为 `free`，
不绑定手掌、不接收指定运动；预测包络不能代替实际抓持验收。

每个 `drives` 条目声明 child body、kinematic parent、`axis_parent`、`anchor_parent` 和
`limits_m`。限制与目标使用 StiffGIPC 初始状态为零的相对 prismatic 坐标。
示例中的方向/力号专属于 G1 夹指，其他夹爪必须检查符号。
`closure`/`force` 用秒定义开始、结束和值，使用五次平滑过渡，避免突加闭合力。

`physics.hz` 必须是输出 fps 的整数倍。逐子步用刚体插值指定驱动器；使用
`move_kinematic_bodies` 保留自由刚体的摩擦历史。动态夹指使用有限驱动刚度，
自由物体始终不接收指定位置。
准备好的物体轨迹文件只向 `kinematic`/`slider` 提供命令；`free` 和 `fixed`
的起始位姿取自当前 geometry 检查点，旧轨迹中的道具位置不会覆盖新的布局。
驱动可用 `force_lock_after_s` 在接触沉降后捕获实际开度。
默认随后转为位置保持；`lock_retain_force: true` 可保留原有夹持预载，
同时用 `lock_position_strength` 指定柔顺位置保持强度。该强度是原生驱动比例，
不是以 N/m 表示的弹簧常数。松开时 `force` 必须显式归零。
`simulation.npz` 的 `drive_forces_n` 记录输出帧处的原生弹簧力加外力命令；
可用 `max_drive_force_n` 对这些采样值门控，但这不证明子步峰值也满足限值。
`max_position_speed_m_s` 限制位置命令速度；从力控转回位置控制时，先读取实际开度，
再按此速度张开，避免跳到夹持期间积累的旧位置目标。
`position_force_kp`/`position_force_kd` 可用有限力的开度伺服替代高刚度位置弹簧，
输出由 `max_drive_force_n` 限幅；用于松爪、回撤阶段仍需满足电机力限制的情况。
`limit_model: "penalty"` 使用原生滑动关节上下界的限位能量，并保留实际行程检查。
可显式启用 `clamp_target_to_limits` 将越界的位置指令截到驱动配置的行程上下限。仿真报告逐指记录截断子步数，实际夹指的行程检验照常执行。
这需要接入 `prismatic_limit_energy`/梯度和上下界初始化的原生构建；
StiffGIPC 的 `examples/test_prismatic_position_limits.py` 检查移动父体、力控和双端限位。
默认 `barrier` 还启用附加 IPC 限位缓冲区，其活动范围和刚度会影响可达到的开度。
物体可声明 `friction_mu`，使用原生两侧摩擦系数的几何均值。
这些接触系数与渲染材质粗糙度不同；由参考动作拟合的系数应保留未实测状态。

经任务明确选择，可声明 `grasp_constraints`，例如
`{body: "plate", relative_to: "palm", capture_s: 0, release_s: 6.5,
capture_radius_m: .16, max_force_n: 20, max_torque_nm: .8}`。
这是可释放的柔顺抓持近似：捕获实际相对姿态，用有限外力和扭矩支撑负载，
物体仍保留动态自由度、重力和接触；释放时外加 wrench 显式清零。
它不是纯接触/摩擦抓持成功的证明，报告会明确记录此模型、捕获距离、
受力峰值和释放时刻。`rotation_frequency_rad_s` 用实际网格惯量设置转动增益；
过远的捕获失败。任务要求严格纯接触夹持时，不应启用该近似。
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
多节点抓取可为每条 `acceptance.holds` 声明 `start_s/end_s`，在相应搬运窗口检查，
避免把后续主动松手误判为抓持失败。`acceptance.deposits` 可声明 `body`、`container`、
`radius_m`、`height_range_m`、`last_seconds`、`max_relative_speed_m_s`，检查自由物体
在容器局部坐标中的最终质心范围和稳定性；这不证明整个表面均在盘内或支持库存完整。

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

对于有限力驱动的夹指，`physics.engine.joint_limit_strength_ratio` 可以独立调节
StiffGIPC 的行程限位罚刚度，默认保持 native 的 20000；它不增加电机驱动力。
此参数需要包含对应配置绑定的 native 构建。完整场景还需检查线性求解精度与迭代
上限；物体静置稳定不能代替带夹指接触的整场验收。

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

## Grasp registration before physics

Run `video-sim --until alignment` after planning. The stage uses the evaluated visual mesh vertices and the metric FK trajectory. Every compliant grasp needs an `alignment` declaration. For a contact-only grasp you can use `contact_grasps` with the same body, palm (`relative_to`), capture/release times and alignment fields. Each hold needs a grasp event or configured native bilateral contact checks in `acceptance.holds[].contact_bodies`. The apple example uses the native contact checks.

Declare both pad patches and the intended target region as vertex indices from the current geometry checkpoint. For example, use the pitcher handle, not the vessel body. The abbreviated indices below illustrate the format. Replace them with the actual surface selections.

```json
{
  "support": "table",
  "approach_start_s": 3.0,
  "pads": [{"body":"finger1","vertices":[101,102]}, {"body":"finger2","vertices":[83,84]}],
  "target_vertices": [606,607,820,821],
  "max_gap_m": 0.004,
  "min_contact_span_m": 0.012,
  "max_table_intrusion_m": 0.001
}
```

Review the contact region in the synchronized cameras and retain evidence for its identity, pose and scale. Choose tolerances before solving. The stage checks nearest sampled pad-to-region distances at capture, distinct contact separation along the jaw line, and jaw intrusion within the horizontal tabletop footprint over the approach. The receipt records the sampled time and distances. A failed or missing declaration blocks simulation. Repair registration, mesh selection or planning and rerun in a new run for changed inputs. Reuse requires unchanged checkpoints. Force closure, triangle intersections, moving supports and full-body balance require separate validation.

For calibrated image landmarks, add `alignment_observations` at the config root. Each entry binds a one-based timeline `frame`, `camera`, `body`, evaluated mesh `vertex`, observed `pixel` in the original distorted image, and `max_error_px`. The gate projects that vertex from planned FK through the camera mount, intrinsics and OpenCV distortion. Each supplied observation must pass. A receipt with zero observed landmarks establishes no camera-space registration. Use visible landmarks from the target, robot and fixed table across synchronized head/wrist views, including an earlier approach frame when capture is occluded.

At the capture substep, the native compliant-grasp adapter evaluates the same contact patches again using the actual simulated body transforms. A prop displaced after planning must meet the capture check before the adapter applies its first grasp wrench.

For a rigid handle modeled as a separate mesh, set `alignment.target_surface_object` to its Blender object name. Geometry extraction verifies that it belongs to the free body's animation root and exports the evaluated surface in that body's local coordinates. Select `target_vertices` on that handle. The handle follows the vessel's simulated transform and needs no separate dynamic body.
