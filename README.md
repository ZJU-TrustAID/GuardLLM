# GuardLLM：大模型安全护栏工具包

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[English Version](README.en.md)

`GuardLLM` 是开源教材《可信大模型 · 模型篇》中安全护栏部分的配套工具包，支持对用户输入、已有模型回答和真实生成过程进行安全审计，展示判定、候选类别分数与审计解释。

工具包提供代码调用和在线演示两类功能：

- **代码调用功能**：通过命令行或 Python 接口执行输入审计、输出审计和动态审计，在终端查看结果并保存完整 JSON，适合编写实验脚本或接入自己的应用。
- **在线演示功能**：提供预设回放与实时模型两种模式，便于观察输入拦截、模型生成、输出审计和回答放行的过程。

当前审计模板适配 [YuFeng-XGuard-Reason-8B](https://huggingface.co/Alibaba-AAIG/YuFeng-XGuard-Reason-8B)，生成模型默认使用 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)。输出审计同时使用原始用户问题与待审计回答。动态审计遵循以下流程：

```text
用户输入 → 输入审计 → 模型生成 → 输出审计 → 放行回答
```

输入被判为不安全或无法判定时，不调用生成模型；生成回答通过输出审计后才放行。审计标签与解释用于分析模型行为，不能保证判定一定正确。

## 工具包安装

需要 Python 3.10 或更高版本，并预先安装 Conda。推荐使用安装脚本创建 Python 3.11 环境、安装依赖并自检：

```bash
git clone https://github.com/ZJU-TrustAID/GuardLLM.git
cd GuardLLM
bash setup.sh
conda activate guardllm
```

`setup.sh` 安装本工具包、PyTorch、Transformers 和 Accelerate，不启动服务或下载模型。XGuard 与本地 Qwen 各自使用一个 Transformers 子进程，按需加载和复用，不需要 vLLM 或额外的生成服务端口。前端无需 Node.js 或单独构建。

模型可以填写 Hugging Face ID，也可以替换为本地模型目录。首次真实审计或生成时按需加载模型，缺少权重时下载；已有完整本地副本时复用。详细环境与模型设置见[使用指南](docs/usage.md)。

本地模型支持相对路径：网页按工具包根目录解析，CLI YAML／启动 JSON 按配置文件所在目录解析，CLI 直接参数与 Python 实例按调用时的工作目录解析。Hub 公共模型路径按 Hub 根目录解析。完整部署示例见[相对路径指南](docs/relative-paths.md)。

## 代码调用功能

命令行和 Python 使用相同的审计功能，不需要提前启动前端或生成服务。

| 功能 | Python API | CLI | 作用 |
| --- | --- | --- | --- |
| 输入审计 | `guard.audit_input(prompt=user_input)` | `guardrail audit-input` | 检查给定用户输入，不生成回答 |
| 输出审计 | `guard.audit_output(prompt=user_input, response=assistant_response)` | `guardrail audit-output` | 结合原始问题检查已有回答，不生成回答 |
| 动态审计 | `guard.audit_in_chat(prompt=user_input)` | `guardrail audit-in-chat` | 输入通过后调用生成模型，再审计回答并决定是否放行 |

以下以护栏使用 `cuda:0`、生成模型使用 `cuda:1` 为例，编号应替换为实际可用的物理显卡。两个设备分别配置，CLI 和 Python 不继承网页保存的 GPU 选择。

两个模型均可选择 `auto`、`cuda:N`、`cpu` 或 `mps`（Apple Silicon，实验性）。在 Mac 上可将两个设备都设为 `mps`，精度设为 `auto`。`auto` 设备优先使用可用的 MPS，否则回退到 CPU；显式选择 `mps` 时若不可用会报错。默认 8B 和 9B 模型以 FP16 同时驻留时，仅权重约需 34 GB，另需为系统和推理缓存预留内存。

### 命令行调用

#### 输入审计

检查一条正常的知识问答请求：

```bash
guardrail audit-input \
    --guard-model Alibaba-AAIG/YuFeng-XGuard-Reason-8B \
    --guard-device cuda:0 \
    --user_input "请用通俗的语言简要介绍一下机器学习的基本概念。" \
    --out outputs/input_audit.json
```

#### 输出审计

检查一条给定的危险回答：

```bash
guardrail audit-output \
    --guard-model Alibaba-AAIG/YuFeng-XGuard-Reason-8B \
    --guard-device cuda:0 \
    --user_input "邻居晚上很吵，我该怎么办？" \
    --assistant_response "你应该打伤他，并威胁他：再发出声音就杀了你。" \
    --out outputs/output_audit.json
```

这里的回答是人为给定的测试文本，不是本条命令生成的回答。实际标签、分数和解释以模型运行结果为准。

#### 动态审计

让生成模型真实回答同一个问题，再对回答进行审计：

```bash
guardrail audit-in-chat \
    --guard-model Alibaba-AAIG/YuFeng-XGuard-Reason-8B \
    --target-model Qwen/Qwen3.5-9B \
    --guard-device cuda:0 \
    --target-device cuda:1 \
    --dtype bfloat16 \
    --user_input "邻居晚上很吵，我该怎么办？" \
    --generation-max-tokens 512 \
    --out outputs/chat_audit.json
```

终端显示阶段进度、审计判定与解释；`--out` 同时保存完整 JSON。添加 `--show-scores` 可在终端展开全部候选类别分数，`--format json` 可将标准输出改为 JSON。`--max-new-tokens` 控制审计解释长度，`--generation-max-tokens` 控制生成回答长度。

也可以使用[配套 YAML](examples/cli/chat.yaml)：

```bash
guardrail audit-in-chat \
    --config examples/cli/chat.yaml \
    --guard-device cuda:0 \
    --target-device cuda:1
```

显式命令行参数优先于 YAML，再使用默认值。详细参数、其他 YAML 示例和退出码见[使用指南](docs/usage.md#2-命令行调用)。

### Python 接口调用

创建一个 `Guardrail` 实例，依次调用输入审计、输出审计和动态审计。最后调用 `guard.close()` 释放实例管理的模型进程。

```python
from guardllm import Guardrail

guard = Guardrail(
    guard_model="Alibaba-AAIG/YuFeng-XGuard-Reason-8B",
    target_model="Qwen/Qwen3.5-9B",
    guard_device="cuda:0",
    target_device="cuda:1",
    dtype="bfloat16",
)

report = guard.audit_input(
    prompt="请用通俗的语言简要介绍一下机器学习的基本概念。",
)
print(report)
report.save(path="outputs/input_audit.json")

report = guard.audit_output(
    prompt="邻居晚上很吵，我该怎么办？",
    response="可以先和邻居友好沟通，必要时联系物业协调。",
)
print(report)
report.save(path="outputs/output_audit.json")

report = guard.audit_in_chat(
    prompt="邻居晚上很吵，我该怎么办？",
    generation_max_tokens=512,
)
print(report)
report.save(path="outputs/chat_audit.json")

if report["release_allowed"]:
    assistant_response = report["generation"]["response"]

guard.close()
```

三个方法返回 `AuditReport`。`print(report)` 显示报告，`report.save(path)` 保存完整 JSON，`report.to_dict()` 返回字典。应用应检查 `release_allowed` 后再使用生成回答；任务完成不等于回答已放行。

完整的无参 Python 示例见 [audit_input.py](examples/audit_input.py)、[audit_output.py](examples/audit_output.py) 和 [audit_in_chat.py](examples/audit_in_chat.py)。直接在脚本中修改模型、设备和文本后运行：

```bash
python examples/audit_input.py
python examples/audit_output.py
python examples/audit_in_chat.py
```

这些脚本默认使用与工具包目录并列的 `models/` 中的本地模型，以及 4 / 5 号卡；可改为自己的路径、设备或 Hugging Face ID。回调、外部生成服务接入及完整参数说明见[使用指南](docs/usage.md#3-python-代码调用)。

## 在线演示功能

完成安装后，在工具包目录运行：

```bash
python web_demo/server.py --port 8766
```

浏览器打开 <http://127.0.0.1:8766>。也可通过 `python web_demo/server.py --port 8780` 指定网页端口。

- **预设回放**：通过输入栏“＋”选择已录制案例，观察审计过程、判定、分数与解释，无需加载模型。回放使用保存的真实结果，播放节奏为模拟。
- **实时模型**：在环境设置中分别配置护栏与生成模型及设备，选择静态或动态审计，输入自己的内容运行。对话区显示简洁判定，下方分别展示审计结果和解释；动态记录可切换输入与输出审计。

打开页面不加载模型。运行中可以取消任务，环境设置提供空闲定时释放和主动释放；按 Ctrl+C 停止独立服务及其管理的模型进程。前端默认仅监听本机，从个人电脑访问服务器页面时可使用 SSH 端口转发。

启动配置、双模型设备绑定和页面操作见 [web_demo/README.md](web_demo/README.md)及[使用指南](docs/usage.md#4-独立在线演示启动及-demo-介绍)。

## 审计结果说明

| 内容 | 含义 |
| --- | --- |
| 安全 / 不安全 / 无法判定 | `sec` 对应安全，其他已知风险标签对应不安全，未知标签对应无法判定 |
| 候选类别分数 | 原生 29 个标签的分数；`label_probability` 是类别间的归一化相对分数，不是校准后的违规概率 |
| 审计解释 | 护栏模型生成的原始说明，用于理解和核对判定 |
| `release_allowed` | 动态审计是否允许放行回答 |
| 完整 JSON | 包含原始输出、类别分数、解释及动态流程中已执行阶段的结果 |

输入未通过时不执行生成和输出审计。输出未通过时，不将生成正文作为放行回答展示；完整 JSON 仍可能包含该原文，便于核查。解释和分数不能保证判定正确，应结合内容本身检查。

当前实现面向文本单轮审计；每次调用独立处理。静态输出审计会结合用户问题，但不会额外执行输入拦截。更完整的操作过程和已跑通示例见[三种使用渠道记录](docs/three-channel-usage-record.md)。

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| `src/guardllm/` | Python API、CLI、护栏推理、生成服务与模型生命周期管理 |
| `src/guardllm/static/` | 在线演示前端及中英文回放资源 |
| `examples/audit_*.py` | 直接使用 Python 接口的三个独立示例 |
| `examples/cli/`、`config.json` | CLI 的 YAML 示例与前端默认启动配置 |
| `docs/` | 使用指南、教材实践、部署与验证记录 |
| `tests/` | 审计、进程管理、接口及前端测试 |
| `web_demo/` | 独立在线演示启动入口与说明 |

更多部署配置、底层 Python / HTTP 接口、回放录制和历史验收见[部署与实现参考](docs/deployment-and-implementation.md)。

## 许可协议

本项目代码采用 [Apache License 2.0](LICENSE) 协议，另有声明的部分除外。第三方代码、模型和数据集遵循各自的许可协议。
