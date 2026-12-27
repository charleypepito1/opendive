![OpenDive - 用语音控制你的电脑](docs/assets/hero_banner.png)

<p align="center">
  <strong>OpenAI Skydive 的开源替代方案，支持 macOS、Windows 和 Linux。</strong><br>
  说话即可操作电脑，安静环境下也可打字。在旧款 2020 Mac M1（8 GB 内存，0 张独立显卡）上流畅运行，更好的硬件速度更快。
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://charleypepito1.github.io/opendive/">官网</a> ·
  <a href="https://github.com/charleypepito1/opendive/releases/latest">最新版本</a> ·
  <a href="docs/BENCHMARKS.md">实测基准</a> ·
  <a href="docs/MCP.md">MCP 服务器</a> ·
  <a href="docs/getting-started.md">安装指南</a>
</p>

## 下载安装包

独立桌面安装包内置悬浮 HUD 与后台服务，**无需安装 Python 或 Rust**。

| macOS | Windows | Linux |
| :---: | :---: | :---: |
| [Apple Silicon (.dmg)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.dmg) | [x64 (.exe)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64-setup.exe) | [x64 (.deb)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.deb) |

社区构建目前未做商业签名，打开前请参考 [校验下载文件](docs/getting-started.md#verify-your-download) 核对 `SHA256SUMS.txt`。

## 实测对比（传统截图循环 vs OpenDive，旧款 M1 8 GB）

左：传统云端视觉循环（每次点击都重新截图并请求云端模型）。右：OpenDive Learn-Once 本地像素记忆（第 1 个目标由视觉模型识别一次，之后 30 个目标在 M1 CPU 上纯 NumPy 本地重定位，**0 次 LLM 调用，$0 费用，官方 Aim Trainer 成绩 `212 ms` / 约 `283` 次/分钟**，无需 PyTorch 或 4.5 GB 额外模型下载）。

![传统云端视觉循环对比 OpenDive Learn-Once Aim Trainer 1x 实速](docs/assets/vs_aim_trainer.gif)

### 旧款 2020 Mac M1（8 GB，0 GPU）实测数据

| 能力 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **Aim Trainer 移动目标** | **`212 ms` 官方均速**（`30/30` 仅 `7.24 秒`，本地匹配中位数 `20.8 ms`） | 第 1 次视觉学习，其余 30 次纯本地 `$0` 匹配，无 DOM 作弊，无 PyTorch |
| **Chimp Test 流式 SSE 视觉** | **连续 `7/7` 关（`49/49` 点击，`0` 失误）**，首步提前最多 `1,509 ms` | JSON 第 1 步闭合即执行，其余步骤边流式生成边点击 |
| **Learn-Once `$0` 工作流回放** | **`0.39 ms` 调度开销，`0` 次 LLM 调用（`$0`）** | 跨原生桌面应用与浏览器自动编译回放，界面变化时自动视觉自愈 |
| **分屏协同 + 语音触发词** | **50/50 独立区域，不抢焦点** | 右侧草拟邮件回复，左侧照常工作或玩 Wordle，随时说 `"clue"` 获取无剧透提示 |
| **本地写作风格 + RED 审批** | **最多粘贴 15 条个人消息本地学习（`0600`）** | 拒绝 AI 腔调，敏感发送前强制弹窗审批，双击 `Esc` 急停 |

完整实验方法与复现步骤见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## MCP 服务器与诊断工具

- **作为 MCP 服务器接入 Claude Code / Codex / Cursor：** 运行 `uv run opendive mcp`，配置示例见 [docs/MCP.md](docs/MCP.md)。
- **零调用环境自检：** 运行 `uv run opendive doctor --json` 检查系统权限、音频与依赖健康度。

## 隐私与安全

本地语音识别、`< 5 ms` 快捷指令、`$0` 编译回放与原生无障碍树读取均在本机运行。遇到密码管理器、网银标签页和无痕窗口时自动开启 Blindfold 遮蔽保护。详见 [SECURITY.md](docs/SECURITY.md) 与 [Apache-2.0 协议](LICENSE)。
