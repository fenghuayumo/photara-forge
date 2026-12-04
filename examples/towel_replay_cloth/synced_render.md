# 服务场景同步渲染

已有动作和布料缓存的 `robot_pick_repaired.blend` 可以直接导出。使用支持 Cycles DLSS 的 Blender、OptiX GPU、NVIDIA DLSS 5 扩展，以及 PATH 中的 ffmpeg 和 ffprobe。

## 渲染四路相机

以下 PowerShell 命令在仓库根目录运行。每个机位单独启动 Blender；相机和机器人在同一场景帧由 Cycles 求值。渲染开启持久化缓存，DLSS 使用原生分辨率。临时 PNG 在编码和解码验证结束后自动清理。

```powershell
$dir = 'outputs/robot_pick_apple'
$toolsDir = 'examples/towel_replay_cloth'
foreach ($view in 'head','wrist_left','wrist_right','overview') {
    blender -b "$dir/robot_pick_repaired.blend" --python-exit-code 1 -P "$toolsDir/render_synced_camera.py" -- $view "$dir/robot_pick_dlss5_$view.mp4"
    if ($LASTEXITCODE -ne 0) { throw "Render failed for $view" }
}
```

单机位试渲可以在输出文件名后加 `--first 2999 --last 3001` 并另选文件名。合成脚本读取从场景第 1 帧开始的全长机位文件。

## 合成抓取到放回的连续回放

以现有七格视频提供实拍三路、机位标签和原帧号，替换四个仿真区域。以下命令输出 975 帧，30 fps，包含起止帧。省略帧范围会生成全长 3944 帧。

```powershell
python "$toolsDir/compose_synced_views.py" "$dir/robot_pick_repaired_7views.mp4" $dir "$dir/towel_grasp_wipe_return_7views.mp4" --first 2970 --last 3944
```
