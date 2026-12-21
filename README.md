<div align="center">

<img src="https://raw.githubusercontent.com/NEKOparapa/purin-desktop/main/public/app-icon.png" width="96" alt="Purin MaixCAM Logo" />

# Purin MaixCAM

**安静守望房间与书桌的端侧视觉 · 抗外放音乐语音感知终端**

基于 Sipeed MaixCAM Pro（SG2002 RISC-V + 1TOPS NPU），在本地完成人物姿态变化检测与音乐抑制语音切片，通过 HTTPS 向 Purin 提交驻留关键帧和候选语音片段。主 Agent 还可以按需拍照、短时收音，两项权限默认关闭。

<p>
  <img src="https://img.shields.io/badge/Hardware-MaixCAM%20Pro%20(SG2002)-EA580C?style=flat-square" alt="MaixCAM Pro" />
  <img src="https://img.shields.io/badge/NPU-YOLOv8n--Pose%201TOPS-18181B?style=flat-square" alt="YOLOv8n-Pose" />
  <img src="https://img.shields.io/badge/Audio-YAMNet%20%2B%20Ogg%2FOpus-18181B?style=flat-square" alt="YAMNet Opus" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-18181B?style=flat-square&logo=python" alt="Python 3.11+" />
</p>

<p>
  <a href="https://github.com/NEKOparapa/Purin">🧠 Purin 核心大脑</a> ·
  <a href="https://github.com/NEKOparapa/purin-desktop">💻 Desktop 桌面端</a> ·
  <a href="https://github.com/NEKOparapa/purin-mobile">📱 Mobile 移动端</a> ·
  <a href="https://github.com/NEKOparapa/purin-esp32">📟 ESP32 墨水屏终端</a> ·
  <b>📷 MaixCAM 空间感知</b>
</p>

</div>

---

## ✨ 核心设计

1. **只传关键帧，不推全天视频流**
   - 调用 MaixCAM Pro 板载 1TOPS NPU 运行 `/root/models/yolov8n_pose.mud`（17 关键点人体姿态检测）。
   - 自动维护「空间驻留区间（`camera.presence_span`）」：仅在 **进场确认（1.5s 防抖）**、**显著位移或姿态切换（1 分钟冷却）** 以及 **长时静坐心跳（1 小时）** 时抓拍 JPEG；不再因拍满 4 张而提前上传，仅在 **单段满 2 小时** 或 **离场 25s** 时结算上报（段内超过 4 张时自动按时间跨度均匀抽稀保留首尾及代表性关键帧，适配服务端单批 4 图上限）。

2. **零声纹注册、无需跨端同步的「外放音乐抗干扰」音频切片**
   - 可用 YAMNet 对语音、音乐和歌声打分。未安装模型或推理依赖时改用 NumPy 频谱分类。分类可能出错，也无法确认说话者身份。
   - **连续占空比自适应抑制**：持续高占空比声音出现时自动进入背景外放抑制模式，仅放行音量显著高出背景音乐底噪（`+4.5 dB`）且 `Speech` 置信度突增的近场人声，并保留 `1.0s` 环形预录缓冲防止吞字。
   - **本地音画就地联动**：当摄像头连续 3 分钟未检测到房间有人（人离开房间但音箱仍在播放）时，端侧自动抑制音频上传。
   - **云端兜底清洗**：单段语音编码为 16kHz 单声道 `Ogg/Opus` 上传至 `/v1/perceptions/audio`，云端自动过滤残留音乐符号与常见 ASR 幻觉字幕。

3. **三图标功能首页、触屏配对与连接器 / 采集独立开关**
   - 点开应用先进入 **「设备配对 · 连接器 · 信息采集」** 三图标功能首页，停留在首页时相机与麦克风保持休眠关闭。
   - **设备配对**：查看当前服务地址与设备 ID，支持触屏扫码配对 / 重新配对，以及二次确认解除配对。
   - **连接器**：触屏独立开关 **主动拍照（`maixcam_snapshot`）** 与 **短时收音（`maixcam_listen`）** 并自动落盘 `config.json`；开启后停留本页即可进入连接器在线待命模式（不做常驻感知上传）。
   - **信息采集**：实时取景（含 HUD 姿态框预览）与 **视觉驻留 / 环境语音** 两个独立采集开关同屏控制，保留 **隐私暂停（Privacy Pause）** 与 **息屏运行**（默认 45 秒无触控自动关闭背光，触屏唤醒）。
   - 暂停会丢弃未完成的驻留、预录和正在收集的主动请求，暂停发送已有队列。已经发出的请求无法撤回。恢复后只续传当前绑定下已完成的常驻数据。重新配对或换服会隔离旧队列，旧文件不会自动删除。
   - 常驻感知按绑定存入 `spool/`，音频和图片分别退避重试。冲突项隔离为 `*.rejected.json` 和对应数据，受队列容量限制。用 `python3 /maixapp/apps/purin_maixcam/main.py status` 查看当前绑定的待传、隔离数量和权限。

## 让主 Agent 拍照和收音

可直接在设备触屏 **「连接器」** 页面点按开关启用 **主动拍照** 与 **短时收音**（也可在 `config.json` 顶层分别设置布尔值 `allow_snapshot` 和 `allow_listen`）。两项互相独立，省略或写成字符串不会授权。关闭这两项仍可运行常驻感知。请在取得现场人员同意后启用。

| 工具 | 还需要的配置 | 主 Agent 得到的结果 |
| --- | --- | --- |
| `maixcam_snapshot` | Purin 开启 `events.perception.image.enabled`，配置 `events.perception.image.model` 和视觉模型密钥 | 一张新照片的文字描述 |
| `maixcam_listen` | 设备 `audio.enabled` 和 Purin `events.perception.audio.enabled` 均开启，配置 ASR 密钥，麦克风与人体检测可用 | 环境语音转写，无法确认说话者身份 |

在主对话中可说“拍张照片看看现在桌上有什么”或“听一下接下来 5 秒的声音”。工具通过 `Mcp` 的 `search` 搜索 `maixcam`，用返回的完整 provider 指定设备。拍照参数为 `{}`，收音可传 `{"seconds": 5}`，接受 1 至 10 的整数，默认 5 秒。设备每次只处理一个请求。服务端先返回调用 ID，识别完成后通知主 Agent，也可用 `purin:receipts` 查询。

主动采集直接提交给 Purin 进行识别，原始文件不进入设备离线队列或 Purin 的感知历史。文字回执会保留，识别请求会将媒体交给配置的模型服务。主动收音期间不做常驻语音切片。暂停期间只发状态心跳，未领取的旧请求不会在恢复后执行。

常驻感知仍按驻留区间上报，提交和自动归纳都可能延迟。未启用图像识别时，常驻关键帧仍会存入 Purin 等待识别。服务端音频默认关闭，设备启动后须先通过心跳确认音频已开启才会打开麦克风。通过后台设备列表可查看感知、暂停或传感器异常状态。

---

## 🚀 快速部署到 MaixCAM Pro

### 1. （可选）下载轻量 YAMNet ONNX 模型
```bash
python scripts/download_models.py
```
脚本校验 [Qualcomm YAMNet](https://huggingface.co/qualcomm/YamNet) 固定版本发布包的 SHA-256 和类别表，同时安装 `yamnet.onnx`、`yamnet.data` 和 `yamnet-labels.txt`。外置权重必须与模型放在同一目录。设备缺少兼容的 ONNX Runtime 时会回退至 NumPy 分类器。

### 2. 一键同步到局域网内的 MaixCAM Pro
先确认设备已联网，安装 MaixPy、NumPy、人体检测模型和音频编码依赖（libopus 或带 Opus 的 PyAV）。部署机需要 SSH 和 SCP。建议先更新 Purin 服务端，再更新设备。

```bash
python scripts/deploy_maixcam.py root@192.168.1.50
```

脚本会更新 `/maixapp/apps/app.info` 中本应用的条目并运行 `doctor`。健康检查覆盖 MaixPy 导入、模型文件、分类器选择和 Opus 试编码。模型能否在 NPU 上加载、画面与触屏操作仍须在设备上验证。

打开 **Purin 空间感知**，扫描 Purin 管理后台生成的配对二维码。也可运行 `python3 /maixapp/apps/purin_maixcam/main.py pair -`，通过标准输入提供配对链接，结束输入后用 `python3 /maixapp/apps/purin_maixcam/main.py run` 启动。请使用直接访问的 HTTPS 地址，配对和上传不跟随重定向。

---

## ⚙️ 自定义配置（`config.json`）

可在数据目录（MaixCAM 上默认为 `/root/.local/share/purin-maixcam/config.json`）按需覆盖默认阈值：

```json
{
  "device_name": "书房 MaixCAM",
  "allow_snapshot": false,
  "allow_listen": false,
  "collect_vision": true,
  "collect_audio": true,
  "vision": {
    "scene": "书房桌面",
    "detect_fps": 6.0,
    "leave_timeout_seconds": 25.0,
    "motion_cooldown_seconds": 60.0,
    "heartbeat_interval_seconds": 3600.0,
    "max_span_seconds": 7200.0
  },
  "audio": {
    "enabled": true,
    "alsa_device": null,
    "speech_threshold": 0.30,
    "music_threshold": 0.42,
    "music_prominence_db": 4.5,
    "empty_room_suppress_after_seconds": 180.0
  },
  "display": {
    "auto_dim_seconds": 45.0
  }
}
```
> **远场拾音提示**：若房间较大，可在 MaixCAM Pro 的 Type-C 口接入免驱 USB 全向麦克风，并将 `audio.alsa_device` 设为对应 ALSA 设备名（如 `"hw:1,0"`），同时摆放时尽量遵循「近人远音箱」。
