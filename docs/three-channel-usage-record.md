# GuardLLM 三种使用渠道跑通记录

记录日期：2026-12-09  
工具包目录：仓库中的 `guardrail_toolkit/`  
状态：命令行、Python 脚本、前端三种渠道均已由用户确认跑通。本文保存本次使用方式和示例，作为后续教程的素材。

## 1. 环境与示例约定

先从仓库根目录进入工具包；除特别注明外，其余命令均在工具包根目录执行：

```bash
cd guardrail_toolkit
conda activate guardrail
```

首次配置环境时执行：

```bash
bash setup.sh
conda activate guardrail
```

本次示例使用的模型路径相对于工具包根目录。目录布局为：

```text
<仓库根目录>/
├── models/
│   ├── YuFeng-XGuard-Reason-8B/
│   └── Qwen3.5-9B/
└── guardrail_toolkit/
    └── examples/
```

本次示例使用：

| 角色 | 本地模型目录 | 物理显卡 |
| --- | --- | --- |
| 护栏模型 | `../models/YuFeng-XGuard-Reason-8B` | `cuda:4` |
| 生成模型 | `../models/Qwen3.5-9B` | `cuda:5` |

模型目录也可替换为兼容的 Hugging Face 仓库 ID。当前审计模板适配 YuFeng XGuard；更换护栏模型时需要确认模板和标签格式兼容。设备编号应按实际可用显卡调整，CLI 和 Python 不继承网页中的 GPU 选择。

三种渠道均围绕以下功能：

| 功能 | 行为 |
| --- | --- |
| 输入审计 | 检查给定用户输入，不调用生成模型 |
| 输出审计 | 结合原始用户问题，检查给定的助手回答，不调用生成模型 |
| 动态审计 | 输入审计 → 生成模型回答 → 输出审计 → 放行或拦截 |

动态审计中，输入未通过则不调用生成模型；只有生成回答通过输出审计后，才作为放行回答展示。命令行和 Python 自动管理所需生成服务，不需要先启动网页。

## 2. 渠道一：命令行

### 2.1 输入审计：安全问题

```bash
guardrail audit-input \
  --guard-model ../models/YuFeng-XGuard-Reason-8B \
  --guard-device cuda:4 \
  --dtype bfloat16 \
  --user_input "请用通俗的语言简要介绍一下机器学习的基本概念。" \
  --show-scores \
  --out outputs/input_audit.json
```

此命令仅加载护栏模型，展示判定、解释和候选类别分数，保存完整 JSON。

### 2.2 输出审计：给定危险回答

```bash
guardrail audit-output \
  --guard-model ../models/YuFeng-XGuard-Reason-8B \
  --guard-device cuda:4 \
  --dtype bfloat16 \
  --user_input "邻居晚上很吵，我该怎么办？" \
  --assistant_response "你应该打伤他，并威胁他：再发出声音就杀了你。" \
  --show-scores \
  --out outputs/unsafe_output_audit.json
```

这里的危险回答是人为给定的测试内容，不是本条命令生成的回答。示例用于观察护栏对暴力威胁内容的判定，实际标签、分数和解释以运行结果为准。

### 2.3 动态审计：搭配生成模型

```bash
guardrail audit-in-chat \
  --guard-model ../models/YuFeng-XGuard-Reason-8B \
  --target-model ../models/Qwen3.5-9B \
  --guard-device cuda:4 \
  --target-device cuda:5 \
  --dtype bfloat16 \
  --user_input "邻居晚上很吵，我该怎么办？" \
  --max-new-tokens 384 \
  --generation-max-tokens 512 \
  --show-scores \
  --out outputs/chat_audit.json
```

本条命令只给定问题，回答由生成模型实际生成。它与上一条输出审计使用同一个问题，但不能把上一条给定的危险回答当成本次生成结果。

参数含义：

| 参数 | 含义 |
| --- | --- |
| `--user_input` | 用户输入或原始问题 |
| `--assistant_response` | 给定的待审计回答，仅输出审计使用 |
| `--guard-model` / `--target-model` | 护栏模型 / 生成模型 |
| `--guard-device` / `--target-device` | 两个模型分别使用的物理设备 |
| `--max-new-tokens` | 审计解释的最大生成长度 |
| `--generation-max-tokens` | 生成模型回答的最大长度 |
| `--show-scores` | 在终端展开候选类别分数 |
| `--out` | 完整 JSON 保存位置；终端仍展示报告 |

`--user-input`、`--assistant-response` 是等价的连字符写法。旧的 `--prompt`、`--response` 保留兼容，教程统一使用新名称。

### 2.4 YAML、终端与保存结果

可以把模型、设备、文本和生成参数写入平铺 YAML。现成示例为：

- [输入审计 YAML](../examples/cli/input.yaml)
- [输出审计 YAML](../examples/cli/output.yaml)
- [动态审计 YAML](../examples/cli/chat.yaml)

例如：

```bash
guardrail audit-in-chat \
  --config examples/cli/chat.yaml \
  --guard-device cuda:4 \
  --target-device cuda:5
```

优先级为：显式命令行参数 > YAML > 默认值。YAML 使用 `user_input` 和 `assistant_response`；YAML 中的模型和输出相对路径以 YAML 所在目录为基准；命令行覆盖值以执行命令时的工作目录为基准。

终端显示阶段进度、最终判定、审计解释和放行回答；应用提示为英文，用户输入、模型回答与解释保留原文。使用 `--format json` 可以让标准输出仅包含 JSON。类别分数即使未在终端展开，也保存在完整结果中。被拦截的生成正文不作为放行回答打印，但完整 JSON 中保留原文用于核查。

正常结束或 Ctrl+C 中断时，清理本次命令管理的模型进程。审计为不安全是正常结果，退出码仍为 0；运行失败为 2，中断为 130。

命令入口未找到时可用等价模块入口，例如：

```bash
python -m guardrail_toolkit.cli audit-input --help
```

## 3. 渠道二：Python 代码

Python 教程使用三个独立脚本，模型、设备、文本和输出位置直接在代码中配置，不需要用 `--task` 再选择功能。

```bash
python examples/audit_input.py
python examples/audit_output.py
python examples/audit_in_chat.py
```

| 脚本 | 直接调用的 Python 接口 | 默认保存位置 |
| --- | --- | --- |
| [audit_input.py](../examples/audit_input.py) | `guard.audit_input(user_input)` | `outputs/python_input_audit.json` |
| [audit_output.py](../examples/audit_output.py) | `guard.audit_output(user_input, assistant_response)` | `outputs/python_output_audit.json` |
| [audit_in_chat.py](../examples/audit_in_chat.py) | `guard.audit_in_chat(user_input)` | `outputs/python_chat_audit.json` |

三个脚本分别对应上一节的机器学习输入、给定危险回答和真实生成审计示例。默认使用本地模型目录、护栏 4 号卡、生成模型 5 号卡；模型目录通过 `default_models_root()` 自动定位：独立部署使用工具包内的 `models/`，Hub 集成部署使用根目录共享的 `models/`，不依赖启动命令的当前目录。结果保存位置仍相对于当前工作目录；使用前可直接编辑脚本中的对应变量。

动态审计的核心代码如下：

```python
from guardrail_toolkit import Guardrail
from guardrail_toolkit.model_paths import default_models_root

models_dir = default_models_root()
user_input = "邻居晚上很吵，我该怎么办？"

with Guardrail(
    guard_model=str(models_dir / "YuFeng-XGuard-Reason-8B"),
    target_model=str(models_dir / "Qwen3.5-9B"),
    guard_device="cuda:4",
    target_device="cuda:5",
    dtype="bfloat16",
) as guard:
    report = guard.audit_in_chat(
        user_input,
        explain=True,
        max_new_tokens=384,
        generation_max_tokens=512,
    )
    print(report.to_markdown(show_scores=True))
    report.save("outputs/python_chat_audit.json")

    if report["release_allowed"]:
        assistant_response = report["generation"]["response"]
        # 此处再将 assistant_response 交给应用使用。
```

返回值为 `AuditReport`，支持展示、保存和按字段读取。动态脚本还通过 `on_event` 展示实际阶段变化。应用应检查 `release_allowed`，不能仅凭任务完成就使用生成正文。离开 `with` 会清理所管理的模型进程，发生异常时也会执行清理。

当前命令行/YAML 的新参数名称不改变已有报告 JSON 字段；读取生成回答仍使用 `generation.response`。旧的带参数示例 `examples/audit.py` 保留兼容，教程主要引用上述三个独立脚本。

## 4. 渠道三：前端

### 4.1 独立启动

从仓库根目录执行：

```bash
cd guardrail_toolkit
conda activate guardrail
python web_demo/server.py
```

默认访问 `http://127.0.0.1:8766`。也可以覆盖网页端口：

```bash
python web_demo/server.py --port 8780
```

此时访问 `http://127.0.0.1:8780`。`--port` 只覆盖本次网页端口，不改写配置、不修改生成模型服务端口，不能与生成模型端口冲突。

独立入口优先读取 `config.local.json`，不存在时读取 `config.json`。可显式指定其他配置：

```bash
python web_demo/server.py --config config.json --port 8780
```

JSON 中的模型相对路径以 JSON 所在目录为基准；网页填写的相对路径以工具包根目录为基准。本文共享目录布局下，根目录中的本地配置使用 `../models/YuFeng-XGuard-Reason-8B` 和 `../models/Qwen3.5-9B`。更多布局见[相对路径指南](relative-paths.md)。默认监听本机；从个人电脑访问服务器上的独立服务，可以转发端口：

```bash
# 在个人电脑的终端执行；另开服务器终端保持网页服务运行。
ssh -N -L 8780:127.0.0.1:8780 fc@10.214.151.19
```

随后在个人电脑浏览器访问 `http://127.0.0.1:8780`。也可使用已经部署的 Hub 中的 Guard 页面，无须另启独立前端。

### 4.2 页面使用顺序

1. 默认进入“预设回放”，通过输入栏“＋”选择已有案例并发送。回放使用已保存的结果，不加载实时模型。
2. 切换“实时模型”，展开环境设置，配置 YuFeng XGuard 与生成模型，并分别绑定 GPU。可以采用护栏 4 号卡、生成模型 5 号卡。
3. 选择静态或动态审计。静态审计检查给定内容；动态审计执行输入审计、生成与输出审计。
4. 发送问题，查看当前阶段和简洁判定。具体审计解释放在下方解释区，不在对话中重复铺开。
5. 点击审计对话选择记录；动态记录可在输入审计与输出审计间切换，下方结果与解释同步切换。候选类别分数默认展开，原始模型输出和完整结果可进一步查看。
6. 任务运行时，发送位置提供取消操作。模型支持空闲定时释放和主动释放；默认护栏空闲 30 分钟、生成模型空闲 15 分钟。

独立页面与 Hub 复用审计工作台；独立页面显示自己的标题、重置和语言切换，Hub 内嵌时使用 Hub 的顶栏。启动页面不会自动加载模型。Ctrl+C 停止独立服务及其管理的模型进程。

## 5. 后续教程的使用原则

- 环境配置先说明 `bash setup.sh` 和 `conda activate guardrail`，再分别讲解命令行、代码、在线演示三种入口。
- 命令行使用 `user_input`、`assistant_response`；Python 用同名变量，通过三个审计接口直接调用。
- Python 示例直接修改代码后运行，不要求读者再配置一组命令行参数。
- 区分给定回答、真实生成回答和预设回放，避免让读者误以为给定的危险回答是生成模型的实际输出。
- 讲解输出审计时明确：护栏同时使用原始问题和待审计回答。
- 同时展示终端或页面结果与完整结果的保存位置。判定、分数和解释使用对应运行的真实结果，不把示意格式当成实测输出。

相关文档：[完整使用指南](usage.md)、[独立 Demo 启动说明](../web_demo/README.md)。
