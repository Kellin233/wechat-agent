## 微信语音消息设计

目标是让角色听懂语音，并在适合的对话中用固定音色回复。Windows 端已分步验证 VB-CABLE 录音和微信原生语音气泡。百炼客户端已通过合成和转写联调，Agent 主流程已接入语音收发，已用模拟对话模型和真实百炼服务验证转写、合成、出站及清理。真实微信完整自动收发仍待联调。

语音客户端位于 `wechat_agent/providers/dashscope_voice.py`。本机联调使用独立的 `httpx.Client(timeout=35, trust_env=False)` 直连北京地域，避免环境代理导致 TLS 握手超时。合成后按实际 PCM 数据修正 WAV 时长，再交给播放或转写流程。

## 本地配置

在[百炼北京地域控制台](https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key)创建项目专用 API Key，确保业务空间有权调用目标模型。将密钥填入 Agent 服务端项目根目录的 `.env`，变量为 `DASHSCOPE_API_KEY`。模型和接入地址使用同一地域。不要将密钥提交到仓库、写入角色文件或传到 Windows 适配器。

从项目根目录启动服务时，`AgentConfig.from_env()` 会加载当前目录的 `.env`，已有进程环境变量优先。修改后重启服务。微信本地测试脚本使用 Windows 离线合成，无需云端密钥。

## 接收和转写

- 适配器按会话和消息 ID 提取语音，解码 SILK 为单声道 PCM16 WAV，通过现有事件接口上传。保留发送人、消息 ID、引用关系及语音类型。
- 服务端调用 [qwen3-asr-flash](https://help.aliyun.com/zh/model-studio/non-realtime-speech-recognition-user-guide)，将转写文本交给已有对话、记忆和工具流程。首版只处理语音内容。
- 私聊遵循会话开关。群聊默认仅处理明确触发的语音。引用语音并发送 `/转文字` 时只转写引用目标。关联不到目标时提示用户重新引用。
- 已启用的群允许超级管理员或该群的 `group_mod` 开启全量转写。开启后，语音中的角色别名可以触发回复，其余内容按现有群聊策略处理。全量转写会将群成员语音提交给云服务，启用前应告知群成员。
- 转写失败时，对直接请求提示重说或重发，普通群聊背景消息跳过。按会话和消息 ID 去重，避免重复转写和回复。

## 回复和音色

模型通过 `send_voice(text, instruction)` 请求语音回复。用户明确要求语音时优先满足，平时以文字为主，结合人设和上下文决定。链接、代码和复杂数据优先发文字。每轮只发一种消息类型，语音决策在文本拆分和出站入队之前完成。调度提醒沿用现有文字流程。

服务端使用 [cosyvoice-v3-flash](https://help.aliyun.com/zh/model-studio/non-realtime-tts-user-guide)。角色关联固定音色（voice_id），可配置基础语速、音高和风格。情绪指令受模型与音色能力限制。[声音复刻](https://help.aliyun.com/zh/model-studio/voice-cloning-and-voice-design)只使用已授权的样本，角色配置只引用复刻后的音色 ID。

每条以 3～15 秒为主。按语义分句并检查合成时长，超过上限时拆分重新合成。整轮保留完整文本供历史和记忆使用。音频仅临时保存，在转写、发送或失败处理后清理。

## Windows 发送流程

服务端下发带命令 ID 的音频任务。适配器下载音频，使用互斥锁串行操作微信和系统录音设备。

- 保存默认输入设备的三个角色，切换为 CABLE Output，确认目标会话和虚拟麦克风状态。
- 微信 4.2.0.53 点击「发语音」开始录音。确认微信进程在使用虚拟输入后，将音频播放到 CABLE Input。播放结束再核对会话，点击「发送语音」。
- 检查新增语音气泡，记录投递结果并上报回执。无论成功或异常，都在清理阶段恢复原设备并释放锁。
- 提交前失败时取消录音。仅在确定本轮尚未发出任何消息时允许降级为文字。已提交但结果不明时记录待核实状态，禁止自动重发或补发文字。

## 语音偏好与权限

普通用户的语音偏好按会话 ID 和发送人 ID 隔离。用户说“先别发语音”或“以后不要发语音”时默认静默 30 分钟。“两小时别发语音”按指定时长处理，“这次只发文字”只影响本轮，“可以发语音了”解除静默。长期偏好由角色和系统配置控制。

管理员可发送 `/语音 接收 开`、`/语音 回复 关`、`/语音 全量转写 开`。每个命令的最后一个参数可选“开”或“关”。前两项受系统总开关约束，第三项仅适用于群聊。群管理员权限来自本群的 `group_mod` 授权。

同一用户的连续消息沿用现有合并窗口（`AGENT_BURST_QUIET_S`），设为 0 时关闭等待。群内语音保留独立发言人身份。普通工具沿用发送人的权限，删除、权限修改等敏感操作需以文字重发。

## 角色配置

在角色文件开头已有的元数据块中添加以下可选字段。语速取值为 0.5 到 2.0。音高和风格作为自然语言指令传给支持的音色，实际效果由音色决定。

```yaml
voice_id: longanyang
voice_rate: 1.0
voice_style: 自然、轻松
voice_pitch: 音调稍低
```

如需[复刻音色](https://help.aliyun.com/zh/model-studio/voice-cloning-user-guide)，请先确认有权将样本上传至百炼，并在项目目录用 `python scripts/voice_enroll.py sample.wav --authorized` 提交授权 WAV。此操作在云端创建音色，需将就绪的 ID 写入 `voice_id`，不经聊天工具自动创建。

## 配置与验收

| 服务端配置 | 默认值 | 作用 |
|---|---|---|
| VOICE_INPUT_ENABLED | true | 语音转写 |
| VOICE_OUTPUT_ENABLED | true | 原生语音回复 |
| VOICE_GROUP_TRANSCRIBE_ALL | false | 群内全量转写 |
| VOICE_MAX_DURATION | 30 | 单条回复上限，单位为秒 |

支持按会话覆盖收发开关。缺失云端配置或设备时保留文字聊天。角色未配置音色时采用 `VOICE_ID`，默认为 `longanyang`。当任一录音设备正被使用时，适配器在提交语音前回退为文字。

开发阶段实发仅限文件传输助手。先用 `python scripts/voice_route_probe.py --device "VB-Audio Virtual Cable" --speech` 验证音频回环，再运行 `scripts/voice_auto_probe.py` 检查控件。加 `--send` 会尝试发送一条合成语音。核对气泡数量、时长、回听内容和设备恢复。检查网关返回的语音策略时使用已鉴权的 `POST /wechat/agent/voice-policy`。接收引用时仅查找本会话最近 500 条语音，未落盘的音频可能无法转写。每轮最多尝试拆成 4 条，仍超长时整轮回退为文字。

## Windows 本地私聊联调

在项目根目录的 `.env` 设置 `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY` 和唯一测试小号 `VOICE_TEST_PEER`。测试服务每次启动生成随机本机网关令牌，保留系统原有配置。微信客户端须已登录，适配器须有可用的现有会话，小号备注名须唯一。

- 双击 `start_voice_test.bat`。服务只在 `127.0.0.1:8787` 接收请求，仅监听小号启动后发来的文字和语音，关闭群聊、群列表同步和管理员权限。独立注册语音工具，其他业务工具和定时任务不启动。
- 从小号发送“请用语音告诉我今天心情怎么样”，再发“这次只用文字回复”。确认分别收到可回听的语音和文字。说“先别发语音”后检查静默，发送“可以发语音了”恢复。
- 本地测试使用 `deepseek-flash`，消息文本和相关对话上下文提交给 DeepSeek，语音识别和合成提交给百炼。音色拒绝风格参数时去掉指令重试一次。运行数据及状态日志在 `data/voice_test/`。
- 在项目目录运行 `.venv\Scripts\python.exe scripts\voice_test_local.py status` 检查状态。双击 `stop_voice_test.bat` 停止监听，等待正在进行的发送和设备恢复。重启时不重发上一轮遗留的消息。

