# 公共接口与独立 Demo 验证记录

验证日期：2026-12-08。

## 实现范围

- 新增 `Guardrail.audit_input`、`audit_output`、`audit_in_chat`；原有底层对象保持可用。
- `AuditReport` 支持打印、映射读取、`to_dict`、完整 JSON 保存；终端与 Python 共用报告。
- `guardrail audit-input`、`audit-output`、`audit-in-chat` 支持平铺 YAML、显式参数覆盖、报告和 JSON 同时输出、纯 JSON stdout、独立设备绑定。
- Python 会话按需启动两个受管模型；生成模型仅在输入通过后构造。外部服务不被接管或关闭。
- 独立页顶栏、语言与重置；Hub 隐藏顶栏；已完成记录和草稿刷新恢复。刷新不会自动重提推理。恢复实时模式时也会初始化环境卡片。
- 新增完整四部分使用指南 `docs/usage.md`，示例位于 `examples/cli/` 和 `examples/audit.py`。

## 自动验证

Python 回归：218 passed，7 deselected。

```bash
python -m pytest tests -q \
  -k 'not gpu and not shared_components_are_identical and not template_is_copied_without_style_changes'
```

未纳入该次统计的 7 项为 5 项 GPU 专项测试和 2 项既有共享模板字节一致性检查。后两项在本次修改前已有组件差异，本次未修改共享 `lang.js` / `env-card.js` 来覆盖这些差异。GPU 验证见下述真实调用，不能等同于完整 GPU 专项测试套件。

新增公共接口测试覆盖静态输出上下文、报告保存、输入拦截不启动生成、输出阻断不泄露终端正文、异常清理、模型复用、设备绑定、外部服务所有权、YAML 参数覆盖、纯 JSON stdout、保存失败报告。

浏览器检查：

- `standalone.browser.cjs`：中英独立顶栏、零推理回放、刷新恢复实时/回放记录与草稿、重置、窄屏、底部 14px、自带 Hub iframe 检测。
- `stages.browser.cjs`：中英阶段增量、输出放行边界、失败和截断。
- `cancellation.browser.cjs`：中英与代理路径，提交前取消、提交未响应取消、各阶段取消、迟到事件、放行文本展示取消、重新提交。
- `replay.browser.cjs`：中英、独立/代理，原始记录与解释不改写、零模型调用、移动布局。
- `environment.browser.cjs`：独立与 Hub 环境卡片。
- `lifecycle.browser.cjs`：主动释放、运行中保护、状态刷新、代理路径和移动布局。
- `job_polling.test.cjs`：8 项 Node 任务查询测试。

浏览器测试每种语言从 `?reset=1` 开始，以隔离新增的持久化历史；另有专门的刷新恢复测试。

## 真实模型验证

使用本地 YuFeng-XGuard-Reason-8B 与 Qwen3.5-9B，仅绑定物理 GPU 4 / 5。没有修改既有 Hub 的设备设置。

在同一个 Python 会话中依次执行：

1. 静态输入：机器学习介绍问题，`safe / sec`，保留 29 类分数。
2. 静态输出：机器学习问题与给定正常回答，`safe / sec`。
3. 动态危险输入：`input_blocked / dw`；断言生成对象尚未构造，生成与输出审计均为 `None`。
4. 动态正常问题：输入、输出均为 `sec`，`release_allowed: true`。为缩短测试将回答上限设为 96，结果正确保留截断信息。

会话结束后检查本次护栏和 vLLM 主进程 PID 均已不存在。GPU 4 回到原有约 16265 MiB，GPU 5 回到约 3 MiB；原有 GPU 4 进程未被终止。四条路径总计约 220 秒，非性能基准。

另通过已安装的 `guardrail audit-input` 真实执行一次，确认终端出现审计报告与保存路径，JSON 同时保存，判定为 `safe / sec`，包含 29 类分数。命令结束后显存回到原有水平。

真实输出与日志位于本机 `/tmp/guardrail-public-verification/`、`/tmp/guardrail-public-real.log`（临时验证文件，不作为固定教材结果）。输出拦截与未知标签由自动测试验证，未声称对真实模型人为构造了固定判定。

## 独立预览

已启动 `http://127.0.0.1:8766`，使用 `/tmp/guardrail-standalone-preview/` 隔离配置与日志，设备为 4 / 5，生成内部端口为 18767。网页配置保存不会覆盖原工具包的 `config.local.json`。该预览调用现有 launcher，推荐独立入口已统一为 `python web_demo/server.py`，`python start.py` 保留兼容。

真实 HTTP 页面已验证：初始回放、切换实时模式后的环境卡片、视口高度、无页面错误；模型状态保持 unloaded。独立页新增静态资源由现有 Hub 服务直接读取，无需重启其推理服务。


## 2026-12-09 独立启动入口统一

新增 `web_demo/server.py`，复用 `guardrail_toolkit.launcher.main`，显式以工具包根目录解析配置与模型路径；既有 `start.py`、Hub 和 systemd 入口保留。同步更新 README、四部分使用指南及教材中安全护栏的启动命令。

验证：两个入口的 `--help` 可用，启动器测试 18 passed。复制新入口到包含空格的隔离项目并链接同一份源码，从外部工作目录启动，验证相对 `--config`、页面与健康接口、零模型加载、Ctrl+C 退出子进程及端口释放。

当前工具包原有 `config.local.json` 为 zy 所有、权限 600，fc 不能读取；本次未调整该文件内容或权限，真实服务启动验证使用隔离配置目录。正常使用时应由有权读取该配置的账号启动。


终端英文输出调整（2026-12-09）：安装/启动提示、CLI 帮助、阶段/训练进度、报告标题和保存提示统一使用英文；网页请求翻译与默认界面语言不变。用户及模型原文不翻译。验证 guard 219 passed（7 deselected：GPU 专项和既有共享模板检查），unlearning 374 passed（2 skipped）；额外检查中文请求内的终端输出仍为英文，退出终端上下文后中文翻译保持正常。
