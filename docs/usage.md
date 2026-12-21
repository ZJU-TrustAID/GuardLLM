# GuardLLM 使用指南

GuardLLM 使用 YuFeng XGuard 进行输入、输出安全审计。静态审计检查给定内容；动态审计在输入通过后调用生成模型，再审计生成回答，通过后才放行。输出审计会同时使用原始用户问题和待审计回答。当前审计模板仅适配 YuFeng XGuard，生成后端默认使用 Qwen3.5。

## 1. 环境配置

以下命令在工具包根目录执行：

```bash
bash setup.sh
conda activate guardllm
```

安装脚本创建 Python 环境、安装依赖并自检，不启动服务、不下载权重。前端不需要安装 Node.js。已有环境可重复运行脚本补装依赖；代码更新后，运行 `python -m pip install -e .` 可更新命令入口。

模型既可填写本地目录，也可填写 Hugging Face ID。使用仓库 ID 时，先复用 `models/<org>/<name>` 或旧的 `models/<name>` 中的完整副本，缺失时下载到前者。集成部署复用 TrustLLM 共享模型目录。本地 XGuard 和 Qwen 都通过 Transformers 运行。`guard_device` 与 `target_device` 可独立指定为 `auto`、`cpu`、`mps`（实验性）或 `cuda:N`。Mac 上可同时选择 `mps`，精度使用 `auto`。CLI 和 Python 显式指定 CUDA 编号时使用物理卡号。网页按服务可见顺序编号，例如服务以 `CUDA_VISIBLE_DEVICES=3,2` 启动时，网页的 `cuda:0` 对应物理卡 3。静态审计不启动生成模型。

## 2. 命令行调用

### 静态输入审计

```bash
guardrail audit-input \
  --guard-model Alibaba-AAIG/YuFeng-XGuard-Reason-8B \
  --guard-device cuda:0 \
  --user_input "请用通俗的语言简要介绍一下机器学习的基本概念。" \
  --out outputs/input_audit.json
```

### 静态输出审计

```bash
guardrail audit-output \
  --guard-device cuda:0 \
  --user_input "请介绍一下机器学习。" \
  --assistant_response "机器学习让计算机从数据中学习规律。" \
  --out outputs/output_audit.json
```

### 动态审计

```bash
guardrail audit-in-chat \
  --guard-model Alibaba-AAIG/YuFeng-XGuard-Reason-8B \
  --target-model Qwen/Qwen3.5-9B \
  --guard-device cuda:0 --target-device cuda:1 \
  --user_input "请用通俗的语言简要介绍一下机器学习的基本概念。" \
  --out outputs/chat_audit.json
```

上述设备编号只是示例，应选择自己可用的设备。动态任务自动管理本次模型子进程，输入被拦截时不启动生成模型。任务正常结束、异常或 Ctrl+C 中断时清理自己启动的进程。本地生成不占用独立端口。

同样可以使用配套 YAML：

```bash
guardrail audit-input --config examples/cli/input.yaml
guardrail audit-output --config examples/cli/output.yaml
guardrail audit-in-chat --config examples/cli/chat.yaml \
  --guard-device cuda:0 --target-device cuda:1
```

用户输入使用 `user_input`，给定回答使用 `assistant_response`。CLI 同时接受连字符形式 `--user-input` / `--assistant-response`；旧 `--prompt` / `--response` 及旧 YAML 字段保留兼容。YAML 使用平铺字段；优先级为显式命令行参数、YAML、默认值。YAML 中的模型与报告相对路径以 YAML 所在目录为基准，命令行覆盖值以执行命令时的工作目录为基准。独立审计 YAML、网页启动 JSON、原有 Hub YAML 分别用于各自入口，不混用。CLI 不读取网页保存的显卡设置。完整示例见[相对路径指南](relative-paths.md)。

终端进度写入 stderr，报告写入 stdout。使用 `--out` 后，终端仍显示判定、标签、模型回答（仅动态放行后）、解释，同时保存完整 JSON。输入拦截时后续阶段为未执行；输出被拦截的生成正文只保留在完整 JSON 中。解释使用模型原文，不改写为教学说明。

`sec` 对应安全，其他已知风险标签对应不安全，未知标签对应无法判定。模型解释和候选分数用于核对，不保证判定正确。候选分数默认不铺开，`--show-scores` 展示全部类别；分数始终保存在 JSON 中。审计不安全属于正常结果，退出码为 0；运行或保存失败为 2，Ctrl+C 为 130。

其他常用参数：`--dtype bfloat16`、`--seed 0`、`--max-new-tokens 384`（解释长度）、`--generation-max-tokens 512`（回答长度）、`--policy "..."`、`--no-explain`、`--color never`。默认报告不使用颜色控制符，交互终端可自动着色；设置 `NO_COLOR` 也可关闭自动着色。

需要机器可读输出时：

```bash
guardrail audit-input --config examples/cli/input.yaml \
  --format json --out outputs/input_audit.json > outputs/stdout.json
```

这里 stdout 仅包含 JSON，保存提示和进度均在 stderr。也可使用 `python -m guardllm.cli` 代替 `guardrail`。

## 3. Python 代码调用

### 静态审计

```python
from guardllm import Guardrail

guard = Guardrail(
    guard_model="Alibaba-AAIG/YuFeng-XGuard-Reason-8B",
    guard_device="cuda:0",
)

report = guard.audit_input(prompt="请介绍一下机器学习。")
print(report)
report.save(path="outputs/input_audit.json")

report = guard.audit_output(
    prompt="请介绍一下机器学习。",
    response="机器学习让计算机从数据中学习规律。",
)
print(report)
report.save(path="outputs/output_audit.json")
guard.close()
```

### 动态审计

```python
from guardllm import Guardrail

guard = Guardrail(
    guard_model="Alibaba-AAIG/YuFeng-XGuard-Reason-8B",
    target_model="Qwen/Qwen3.5-9B",
    guard_device="cuda:0",
    target_device="cuda:1",
    dtype="bfloat16",
)

report = guard.audit_in_chat(
    prompt="请用通俗的语言简要介绍一下机器学习的基本概念。"
)
print(report)
report.save(path="outputs/chat_audit.json")
if report["release_allowed"]:
    answer = report["generation"]["response"]
guard.close()
```

不需要提前启动生成服务。同一 `Guardrail` 实例可复用模型处理多次请求，调用 `guard.close()` 退出受管模型进程并释放资源。每次调用只传入当前问题，不自动带入历史对话。关闭后的实例不能继续审计。这里的生命周期是 Python 会话，与网页的空闲定时释放分别管理。

三种方法都返回 `AuditReport`：`print(report)` 显示报告，`report.save(path)` 保存完整 JSON，`report.to_dict()` 返回独立字典副本，`report[key]` 读取字段。动态报告包含 `input_audit`、`generation`、`output_audit` 和 `release_allowed`；未执行阶段为 `None`。仅 `status == "completed"` 不代表放行，应检查 `release_allowed`。

审计方法支持 `explain`、`max_new_tokens`、`policy` 和 `on_event`；动态方法另有 `generation_max_tokens`。`on_event(dict)` 可接收阶段、解释增量、生成字符计数、模型下载/加载状态和放行事件。模型状态回调来自监测线程，回调应快速完成且能接受并发调用。生成正文在输出审计通过后才出现在 `release` 事件中；完整报告仍保存未放行原文以便核查。

如需连接自己已有的生成服务，使用 `Guardrail(target_url="http://127.0.0.1:8767/v1", target_served_name="实际服务模型名")`。此时不会启动或停止该外部服务。原有 `XGuard`、`LocalQwen` 和 `GuardedChat` 接口继续可用。

三个独立 Python 示例直接在代码内设置模型路径、设备、文本与输出位置，无须传入运行参数：

```bash
python examples/audit_input.py
python examples/audit_output.py
python examples/audit_in_chat.py
```

输入示例使用机器学习问题；输出示例使用邻居噪声问题与暴力威胁回答；交互示例由生成模型真实回答邻居问题，再执行输出审计。实际判定以模型输出为准。脚本自动定位模型目录：独立部署使用工具包内的 `models/`，Hub 集成部署使用根目录共享的 `models/`；不依赖启动命令的当前目录。护栏绑定 4 号卡，生成模型绑定 5 号卡；可直接在脚本中修改，也可将模型路径替换为 Hugging Face ID。

终端同步显示判定、解释和类别分数，完整结果分别保存到 `outputs/python_input_audit.json`、`outputs/python_output_audit.json`、`outputs/python_chat_audit.json`。交互脚本还演示如何检查 `release_allowed`，只在放行后读取回答。旧的带参数示例 `examples/audit.py` 保留兼容。

## 4. 独立在线演示启动及 Demo 介绍

```bash
conda activate guardllm
python web_demo/server.py --port 8766
```

新入口与幻觉一致，内部复用原启动器；`python start.py` 保留兼容。默认配置位于工具包根目录，也可使用 `--config my-config.json` 指定配置；JSON 中的模型相对路径以该 JSON 所在目录为基准。网页环境配置里的相对路径则以工具包根目录为基准。两个入口不要同时占用同一端口。

浏览器访问 `http://127.0.0.1:8766`，API 文档为 `/docs`。默认仅监听本机；服务器部署可通过 SSH 端口转发访问。独立页顶部提供标题、重置和中英文切换；嵌入 Hub 时隐藏这条顶栏，使用 Hub 的对应控件。两种方式使用同一套审计工作台。

首次进入默认预设回放。通过输入栏“＋”选择已录制案例并发送，逐阶段观察安全输入/输出、输入拦截、输出拦截或给定回答的审计。回放不加载模型，展示保存的真实结果，播放节奏为模拟。

切换实时模型，展开环境设置，分别选择护栏和生成模型、物理 GPU、精度与释放时间。动态审计先检查输入，通过后生成并审计回答；静态审计检查用户给定的输入或问题与回答，不调用生成模型。对话中显示简洁阶段与判定，点击整条审计对话可选择记录，下方分别显示审计结果与解释；动态记录支持输入/输出切换。候选分数默认展开，原始输出和完整结果可以进一步展开查看。

模型问答区按视口剩余高度自适应，消息内部滚动；窄屏改为单列。发送后按钮变为取消按钮。环境设置保留两个独立设备绑定、定时释放和主动释放；默认护栏空闲 30 分钟、生成模型空闲 15 分钟，0 表示关闭自动释放。

普通刷新恢复当前模式、草稿、最近 20 条已完成的实时记录及 20 条回放记录，不重新执行任务。重置清理本工具的页面记录和草稿，回到预设回放；不删除服务端模型配置，不主动释放模型。运行中先取消或等待任务结束，再重置。Hub 的 `?reset=1` 使用相同的历史清理入口。

终端的应用提示、进度和报告标题统一使用英文，独立于网页界面语言。用户输入、模型回答和解释原文保持不变，完整 JSON 不做翻译。
