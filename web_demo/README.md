# GuardLLM 独立 Demo

在工具包根目录执行，与 HalluLLM 使用相同的启动形式：

```bash
bash setup.sh                 # 首次安装或补装依赖
conda activate guardllm
python web_demo/server.py --port 8766
```

浏览器访问 `http://127.0.0.1:8766`。没有模型文件也可以打开网页、浏览预设回放和修改配置。静态输入或输出审计只需要 XGuard，实际生成回答时才加载 Qwen。若本地模型路径失效，可在环境配置中修正路径或切换到 Hugging Face 仓库，保存后重试。

默认优先读取工具包根目录的 `config.local.json`，不存在时读取 `config.json`。也可指定完整配置：

```bash
python web_demo/server.py --port 8766 --config my-config.json
```

如需指定网页端口：

```bash
python web_demo/server.py --port 8780
# 也可与配置文件同时使用
python web_demo/server.py --config my-config.json --port 8780
```

此时访问 `http://127.0.0.1:8780`。`--port` 优先于配置文件和已保存的网页端口，仅本次启动生效，不改写配置文件。端口范围为 1–65535。本地 Qwen 和 XGuard 各自在独立的 Transformers 子进程中运行，不占用额外端口。兼容入口 `python start.py --port 8780` 同样支持。

环境配置中，两个模型可以分别选择 `auto`、`cpu`、`cuda:N` 或 `mps`（Apple Silicon，实验性）。选择同一设备时，需要为两个模型的权重和推理缓存预留足够内存。

配置文件路径以工具包根目录为基准，文件中的模型相对路径以该文件所在目录为基准，从其他工作目录使用脚本绝对路径启动时也相同。

按 Ctrl+C 停止网页和它管理的模型进程。新入口复用原启动器，保留双 GPU 绑定、按需加载、空闲及主动释放、取消任务和退出清理。`python start.py` 继续作为兼容入口，Hub 和 systemd 的已有启动配置可以继续使用；两个入口不要在同一端口同时启动。

完整操作见 [使用指南](../docs/usage.md)。
