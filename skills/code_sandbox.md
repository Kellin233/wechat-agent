---
name: code_sandbox
description: 在隔离沙箱中运行 Python / JavaScript / Shell 程序、数学与概率模拟、绘制数据图表与图片处理
triggers: [运行程序, 跑程序, 跑代码, 运行代码, 执行代码, 跑一下, 写代码, 写个脚本, 脚本, 代码, python, js, nodejs, bash, shell, 画图, 画个图, 画一张, 图表, 柱状图, 折线图, 模拟, 抽卡模拟, 蒙特卡洛, p图, 处理图片, 沙箱]
tools: [run_code]
---
# 隔离沙箱运行程序与制图指南

1. 需要验证代码、精确计算、做概率/抽卡模拟、绘制图表或处理图片时，调用 `run_code` 在隔离容器内实际运行，绝不口算或编造运行结果。
2. 优先使用 Python 模式（持久 IPython 环境，已内置 numpy / pandas / matplotlib / seaborn / Pillow / opencv 与 Noto CJK 中文字体）；画图时直接调用 plt.show()，生成的图片会自动附带发回聊天。
3. 需要处理本群已发过的图片时，传入该图片的媒体编号，代码内直接读取 /workspace/input 对应文件，处理完保存为图片并填入输出文件列表即可自动发回。
4. 沙箱禁止访问内网地址，仅用于正常计算、制图与脚本验证；拿到执行输出后，用简洁自然的口吻汇报核心结果或报错原因，不刷屏贴超长日志。
