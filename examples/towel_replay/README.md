# 从第 3070 帧接续桌面擦拭仿真

该实验重放右手夹取折叠毛巾、搬运、贴桌擦水和松爪的候选轨迹。第 1–3070 帧来自已导出的交接场景。原实验使用新折层后，曾在搬运到第 3247 帧时失去双侧接触，擦净盘沿和杯底旁全部水迹仍待验收。可从夹持姿态、夹入深度、抬腕路径和折层连接位置继续调试。

## 输入与运行

使用 Python 3.11 和能运行 StiffGIPC CUDA 后端的环境。本机验证版本为 stiff-physics 0.8.5.5+mpm.f4d4ebe、usd-core 26.5、trimesh 4.5.1、fast-simplification 0.1.13、python-fcl 0.7.0.11、NumPy 1.26.3 和 SciPy 1.15.3。还需 rtree 用于三角面最近点查询。Windows 测试使用了与 Python 3.11 匹配的本地原生构建。Linux 可使用上游相应平台的 wheel，尚未在 Linux 上验证这个实验。[StiffGIPC 源码版本](https://github.com/haoxiangNtu/Stiff-GIPC/tree/f4d4ebee75c44035792db35522e0a56eccfd43d3) · [上游运行时](https://github.com/haoxiangNtu/stiff-physics/releases/tag/v0.8.5.5)

在仓库根目录执行下面的命令。第一条下载已调整毛巾的场景，最后两条先做短程试算，再接着运行。求解器、工作目录和输入文件分别通过模块名和参数指定。

~~~sh
gh release download video2sim-3070 -R fenghuayumo/photara-forge -p service_frames_0001_3070.usdc
python -m pip install numpy==1.26.3 scipy==1.15.3 usd-core==26.5 trimesh==4.5.1 fast-simplification==0.1.13 python-fcl==0.7.0.11 rtree
python -m examples.towel_replay.solve --scene service_frames_0001_3070.usdc --output runs/towel --stop 3072
python -m examples.towel_replay.solve --scene service_frames_0001_3070.usdc --output runs/towel --resume --stop 3944
~~~

USDC 的 SHA-256 为 `d8e2fad995ff28c373d23d76239205d3f9536123fd9ae77f6d907c2db0a9de98`。首次运行使用空输出目录。同一运行恢复时沿用输入文件和子步数。每帧默认 4 个物理子步，帧率为 30 fps。

## 计算路径

- `reference_motion.npz` 保存这条记录的校准参考运动。连杆矩阵和关节参考从显示帧 3070 起排列，两个手掌引导数组从 3071 起排列。另有盘沿的旋转截面碰撞网格。它们为求解器提供目标，实际手掌、手指、接触反力和布料位置由运行过程产生。
- `arm_ik.py` 从 USDC 内嵌的 URDF 读取关节轴、限位和连杆关系，对腰部及右臂做逆运动学。求解器从 USDC 的末帧恢复夹爪、桌面、物体、毛巾和桌面液滴。
- `solve.py` 保留交接毛巾的 448 个外层节点，在体内细分出两片沿一边相连的布层，共 880 个节点。连接边、内层间距和夹持力目标是建模假设。夹爪使用对称开合的驱动目标，实体手掌、指尖和毛巾由 StiffGIPC 计算。回退时重建刚体惯性预测和法向接触，以减少从检查点恢复时的夹持突跳。
- 倒水阶段的 DFSPH 粒子已随 USDC 交付。擦水按单向吸收近似处理，代码检查布面到各溢水粒子的距离、指尖接触和桌面支撑。布层分开后，渲染表面的绑定和实际布面接触还需要独立对照。

## 工作缓存与验收

`motion.npz` 保存连续显示帧、桌面坐标系中的手掌和两指变换、校正关节值、原生布层节点和四面体、逐子步接触力（牛顿）、桌面支撑力，以及每个水粒子首次接触的显示帧。`wet_contact_frame` 为 -1 表示该粒子尚未接触。轨迹快照与两个交替使用的原生检查点写入输出目录，失败后可从已保存帧恢复。改变拓扑或物理参数时应从新目录起算。原生检查点应使用相同的后端构建及碰撞网格恢复。

验收时检查离桌阶段两指是否持续承载、夹持材料点相对指垫的滑移、手和毛巾对桌面及道具的穿插，以及擦到每个粒子时的真实布面距离和桌面支撑。最后复核全部 24 个溢水粒子、放回桌面的支撑和松爪后的静置。到达指定帧只表示运行结束。正式缓存和完整视频的发布需要另行验收。
