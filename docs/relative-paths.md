# 相对路径与可迁移部署

模型权重和运行环境需要自行准备，但配置无需包含当前服务器的绝对路径。程序内部会自动解析出完整路径。

| 入口 | 模型相对路径的基准 |
| --- | --- |
| 网页环境配置（独立页、Hub 内嵌页） | Guard 工具包根目录 |
| CLI `--config` YAML | YAML 所在目录 |
| 独立前端 `--config` JSON | JSON 所在目录 |
| CLI 直接传入 `--guard-model`、`--target-model` | 执行命令时的工作目录 |
| Python `Guardrail(...)` 直接传入模型路径 | 创建实例时的工作目录；后续延迟加载沿用这一位置 |
| Hub 公共模型配置 | Hub 根目录，Hub 解析后传给 Guard |

CLI 参数覆盖 YAML 同名字段时，覆盖值遵循命令行的基准。YAML 的 `out` 相对于 YAML 所在目录；命令行 `--out` 和 Python `report.save(...)` 相对于执行时的工作目录。

本地模型字符串建议以 `./` 或 `../` 开头，避免与 `org/model` 形式的 Hugging Face 仓库 ID 混淆。明确指定的本地路径不存在时会报错，不会作为仓库 ID 下载。

兼容旧配置中的 `models/模型名`。指定目录存在时直接使用。缺失时，在同一模型根目录下查找唯一完整的 `组织名/模型名`。简写 `models/模型名` 和 `./models/模型名` 还会查找共享模型根目录（可用 `TRUSTLLM_MODELS_ROOT` 指定）。多个组织有同名完整模型时，请写明组织名。这个过程不会联网或复制权重。

## 独立部署

准备以下目录（权重文件不随代码仓库提供）：

```text
GuardLLM/
├── models/
│   ├── YuFeng-XGuard-Reason-8B/
│   └── Qwen3.5-9B/
├── examples/
│   ├── local_models.json
│   └── cli/chat_local.yaml
└── web_demo/server.py
```

在工具包根目录执行：

```bash
guardrail audit-in-chat --config examples/cli/chat_local.yaml
python web_demo/server.py --port 8766 --config examples/local_models.json
```

这是两个独立入口，分别按需运行即可。JSON 和 YAML 中的模型位置均按各自文件目录解析，CLI 报告写入工具包的 `outputs/chat_local.json`。设备可通过配置或 CLI 指定为可用 GPU。

网页里同一模型填写 `./models/YuFeng-XGuard-Reason-8B` 和 `./models/Qwen3.5-9B`。保存的 `config.local.json` 使用相对于工具包根目录的路径；连同模型移动整个目录后，原路径关系仍然成立。

Python 也可直接使用相对路径：

```python
from guardllm import Guardrail

guard = Guardrail(
    guard_model="./models/YuFeng-XGuard-Reason-8B",
    guard_device="auto",
)

report = guard.audit_input(prompt="请简要介绍机器学习。")
print(report)
report.save(path="outputs/input_audit.json")
guard.close()
```

三个无参数 Python 演示脚本会自动选择模型目录：独立部署使用工具包内的 `models/`；直接放在含 `hub/` 的根目录下时，使用该根目录的共享 `models/`。

## 接入 Hub

```text
trustllm/
├── hub/
├── models/
│   ├── YuFeng-XGuard-Reason-8B/
│   └── Qwen3.5-9B/
└── GuardLLM/  ← clone 的工具包，目录名可更改
```

安装 `setup.sh` 声明的环境后，重启 Hub。默认扫描根目录及其直接子目录，通过 `chapter.yaml` 识别 Guard；放在其他位置时配置 Hub 的 `chapter_dirs`。

Hub 公共模型配置填写 `models/YuFeng-XGuard-Reason-8B` 和 `models/Qwen3.5-9B`；Guard 内嵌网页的环境配置填写 `../models/YuFeng-XGuard-Reason-8B` 和 `../models/Qwen3.5-9B`。两处基准不同，因此文本不同，最终指向同一目录。Guard 会先校验并解析网页中的路径，再向 Hub 同步已确认的位置。

如果在这一结构中使用 CLI，直接参数可以填写 `../models/...`；复制本地 YAML 示例后，把模型路径改为 `../../../models/...`，因为该 YAML 位于工具包的 `examples/cli/` 下。JSON 示例的模型路径则改为 `../../models/...`。

移动目录后应重启服务，让运行时重新解析路径。浏览器或已有 Hub 会话中曾缓存的绝对路径不会自动迁移，应重新填写相对路径并保存。预设回放使用静态记录，不需要模型目录。
