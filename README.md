# AI Cover Workflow Console（本地 AI 翻唱自动化工作流控制台）

面向 **无本地高性能独显** 用户的本地 Web 控制台，将 **三段 UVR 干声分离**（去伴奏 → 去和声 → 去混响）与 **Applio (RVC) 批量翻唱** 串成一条可视化、断点续跑的自动化工作流。

采用 **双通道解耦架构**：所有文件浏览、上传、分组、扫描模型与成品下载全部直连 Google Drive（**0 GPU 消耗**），仅在执行重算力分离与推理时按需拉起 Google Colab T4 GPU，跑完自动释放。

---

## 架构概览

```mermaid
flowchart LR
    UI["本地 Web 控制台\nFastAPI :8765"]
    subgraph A["通道 A · Google Drive 直连 (0 GPU)"]
        RC["rclone"]
        GD["Google Drive\n批次 / 干音 / 模型 / 成品"]
        RC <--> GD
    end
    subgraph B["通道 B · Colab GPU 算力 (按需启动)"]
        CL["google-colab-cli"]
        T4["Colab T4 GPU\nUVR 三段分离 + Applio 批量推理"]
        CL <--> T4
        T4 <--> GD
    end
    UI --> RC
    UI --> CL
```

### 核心特性
- **0 GPU 日常操作**：通过 `rclone` 直连 Google Drive，支持原生 64MB 分块断点直传、按需懒加载批次详情、云端 0 流量秒移男/女声分组（干音与成品可直接去 Google Drive 网页版在线试听，不在本地落盘试听缓存）、自动扫描 `ApplioBackup` 模型（自动配对 `.pth` 与 `.index` 并过滤 `G_`/`D_` 训练权重）、4 线程高速直下成品到本地自定义目录。
- **开箱即用模型导入（空云盘友好）**：在 **⚙ 设置** 支持管理**多条 Hugging Face 模型仓库列表**（可选备注名、排序/行内编辑、指定默认项，支持同仓库不同子目录分别保存）；第 4 步可见快捷卡勾选后可随时**下拉切换仓库**（切换仅当前会话生效，带解析缓存与自动 `.index` 配对），也可在高级折叠栏粘贴任意 `huggingface.co` / `hf-mirror.com` 链接或 `owner/repo` 简写直拉（默认勾选「同时保存到仓库列表」，写入 `MyDrive/ApplioBackup/` 不占本地带宽），或本地 0 GPU 直传 `.pth` / `.index` / `.zip`。
- **一键三段 UVR 分离**（Colab 独立 `/content/uvr_venv`，默认 WAV，断点续跑）：
  1. `model_bs_roformer_ep_317_sdr_12.9755.ckpt` — 人声 / 伴奏分离
  2. `bs_roformer_karaoke_anvuew.ckpt` — 去和声（保留主唱）
  3. `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` — 去混响（产出纯干音）
  - 在卡片 2 **「高级选项」** 中可按阶段单独开启 **「不保留滤项」**（单轨输出，省去多余伴奏/和声/混响占用云盘空间与核验耗时），并提供 **「保留标签」** 输入框（默认留空自动识别，方便后续兼容不同输出标签的新分离模型）。
- **人工确认 + Applio 批量翻唱**（Colab 独立 `/content/Applio/.venv`）：
  - 在控制台手动勾选每首干音归属 `女声/` 或 `男声/`，分别确认 AI 模型、共振峰（女声默认关闭，男声默认 `M to F`）及 `Pitch` 音高变调后再一键批量推理，跑完可自动释放 GPU。
- **防呆与自动释放 GPU**：关闭控制台黑框 / 按 `Ctrl+C` 时自动掐断本地任务并由脱离控制台的短命清理器释放 Colab GPU；空闲 15 分钟或关闭全部网页 5 分钟自动停机（支持顶部横幅续期与启动遗留 GPU 提醒）。
- **防踩坑与交互增强**：居中弹出 Google 授权 / 云盘挂载确认窗（浏览器点允许并**切回本页**即自动检测继续）、云盘与 Colab Google 账号不一致提醒、右上角浅色/深色录音室主题切换；支持带前导空格的云盘批次名、智能防超长文件名截断、多歌单首异常容错隔离、Colab 断连自动重试、实时任务进度卡与去刷屏日志。

---

## 下载桌面版（推荐 · 无需安装 Python / uv）

直接前往 [**GitHub Releases**](https://github.com/pingshazikdjnd/ai-cover-workflow/releases/latest) 下载对应系统的安装包即可运行：

* **选 `full`（完整版，推荐）**：已内置 Python 运行时、`google-colab-cli` 与官方 `rclone`，**无需安装 Python、无需安装 `uv`、无需单独下载 `rclone`**，真正零依赖双击即用。
* **选 `lite`（精简版）**：体积更小，不需要装 Python，但未内置 `colab` 与 `rclone`；`rclone` 可在启动后的网页顶部直接一键下载，若本机没有外置 `colab` 命令，点网页端一键安装 `colab-cli` 时需要用到本机 `uv`。

| 平台 | 文件说明 |
| :--- | :--- |
| **Windows 64 位** | `*-setup.exe`（标准安装向导，无需管理员权限）或 `*-portable.zip`（解压到任意盘双击 `ai-cover-workflow.exe`） |
| **macOS (Apple Silicon / Intel)** | 分别对应 `*-macos-arm64.dmg` 与 `*-macos-x64.dmg`；拖入「应用程序」后若提示未签名/已损坏，在终端执行一次 `xattr -cr "/Applications/AI Cover Workflow.app"` 即可打开 |

---

## 源码运行（支持平台与前置依赖）

> **提示**：下载上方 **`full`（完整版）**桌面安装包的用户**无需看本节**（也不用装 `uv`）。仅当你从源码运行，或使用 `lite`（精简版）且需要网页一键安装 `colab-cli` 时，才需要安装 `uv`。
>
> `start.bat` / `start.ps1` 面向 **Windows 10 / 11** 设计；macOS / Linux 可在安装依赖后运行 `python launcher.py` 或 `uvicorn backend.server:app --host 127.0.0.1 --port 8765`。

使用前仅需手动安装 **`uv`**，其余组件（Python 虚拟环境、官方 `rclone.exe`、`google-colab-cli`）均支持首次启动自动拉取或在网页端一键安装：

1. **安装 uv**（Python 包与虚拟环境管理）
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. **`rclone` 与 `google-colab-cli`（自动安装，无需手动提前下载）**
   - 首次双击 `start.bat` 时，脚本会自动从 [rclone 官网](https://downloads.rclone.org/) 下载最新 Windows 版解压至 `bin\rclone.exe`，并通过 `uv` 自动安装 `google-colab-cli`。
   - 若网络需要代理才能下载，直接打开网页控制台 → 右上角 **⚙ 设置** 填入本地 HTTP 代理 → 点击顶部 **「一键下载官方 rclone」** / **「一键安装 colab-cli」** 即可（也可手动放入 `bin\rclone.exe` 或 `winget install Rclone.Rclone`）。

---

## 快速开始

1. 克隆本仓库：
   ```powershell
   git clone https://github.com/pingshazikdjnd/ai-cover-workflow.git
   cd ai-cover-workflow
   ```
2. （可选）如需使用本地 HTTP 代理，可复制 `config.example.json` 为 `config.json` 并填写 `proxy_url`（也可启动后在页面右上角 **⚙ 设置** 中填写）。
3. 双击运行 **`start.bat`**（或在终端运行 `.\start.ps1`）：
   - 首次运行会自动使用 `uv` 创建 `.venv` 并安装 FastAPI 依赖；
   - 端口 `8765` 就绪后会自动打开浏览器访问 `http://127.0.0.1:8765`。
4. 首次打开后按顶部引导条依次完成：
   - 点击 **云盘授权** 完成 Google Drive OAuth 授权（凭据仅保存在本地 `rclone.conf`，已被 `.gitignore` 排除）；
   - 点击 **设置 → 切换 Colab 账号** 登录同一 Google 账号（可在 **⚙ 设置** 中预先添加常用的 Hugging Face 模型仓库并指定默认项）；
   - 随后按界面 **1 → 2 → 3 → 4** 步骤即可完成全流程翻唱（首次挂载云盘触发授权弹窗时，在浏览器点允许后**切回本页**即可自动检测继续）。

---

## Google Drive 目录结构约定

默认在 `MyDrive/` 下使用以下目录（均可在控制台 **⚙ 设置** 中自定义）：

| 目录路径 | 用途说明 |
| :--- | :--- |
| `MyDrive/music/<批次名>/` | 原曲入口（可手动传云盘，或在控制台第 1 步直传） |
| `MyDrive/Vocal and Instrumental Separation/` | 第 1 步伴奏留外层，人声自动归入 `/<批次名>/`（若高级选项勾选该阶段「不保留滤项」，则外层目录不会写入副轨） |
| `MyDrive/De-harmony/` | 第 2 步和声留外层，主唱自动归入 `/<批次名>/`（若高级选项勾选该阶段「不保留滤项」，则外层目录不会写入副轨） |
| `MyDrive/De-reverb/` | 第 3 步混响留外层，干音归入 `/<批次名>/`，人工分组后移入 `女声/` 与 `男声/`（若高级选项勾选该阶段「不保留滤项」，则外层目录不会写入副轨） |
| `MyDrive/ApplioBackup/` | 存放训练好的 RVC/Applio 模型（每个模型一个子目录，含 `.pth` 与 `.index`） |
| `MyDrive/推理后音频/<批次名>/` | 女声批与男声批翻唱成品统一汇总输出目录 |

### UVR 高级选项说明（新手必看：省云盘空间 / 兼容新模型）

#### 什么是「不保留滤项」？该怎么勾？

- 所谓「滤项」，就是每个阶段被分离出去、默认存放在云盘外层目录的另一条音轨：第 1 阶段是**伴奏**，第 2 阶段是**和声**，第 3 阶段是**混响**。
- **默认 3 个阶段都不勾选**（不替使用者做决定，所有副轨都会正常保留在云盘外层目录）。
- **常见勾选建议**：
  - **标准 AI 翻唱混音**（后面还要把翻唱人声和原曲伴奏合在一起）：第 1 阶段**保持不勾选**（留住伴奏），第 2、3 阶段勾选 **「不保留滤项（和声 / 混响）」**，只留纯净主唱干音，可省一半以上云盘空间与落盘核验时间。
  - **只需要纯干音**（自己已有伴奏或只提取干音素材）：3 个阶段全部勾选即可。
- 如果此前勾选了「不保留滤项」跳过了某阶段副轨，之后又想补产出伴奏/和声/混响，取消勾选对应开关并同时勾上 **「覆盖已有重跑」** 即可重新生成。

#### 「保留标签」输入框需要填吗？

- **使用界面内置默认模型的小白完全不用填，留空即可**（系统会自动匹配默认主轨：`Vocals` / `noreverb` / `dry`）。
- 该输入框用于兼容未来输出标签不同的新分离模型：例如你在 `config.json` 中手动替换了其它 `audio-separator` 模型文件名（界面会自动保留你的模型配置不覆盖），或希望在某阶段提取指定音轨（若在第 1 阶段填 `Instrumental` 提取伴奏，请记得同时取消勾选第 2、3 阶段，避免把伴奏继续送去做去和声与去混响）。
- 填写时**直接填标签名即可，无需打括号**（如 `Vocals`、`noreverb`、`dry`、`Instrumental`）；大小写与空格差异会自动对齐模型原生标签，若不确定新模型的输出标签或填错，运行日志会直接列出该模型实际支持的标签名方便对照填入。

---

<a id="custom-drive-oauth"></a>
## 自备 Google Drive OAuth 凭据（可选提速指南）

默认情况下，`rclone` 使用公共共享 `client_id` 连接 Google Drive；高峰期极易触发 `403 rateLimitExceeded` 接口限流，导致刷新批次慢、直传重试体积翻倍。按以下 4 步免费申请个人 OAuth 凭据即可显著提速：

1. **创建项目并启用 Google Drive API**：前往 [Google Cloud Console](https://console.cloud.google.com/) 新建一个项目（完全免费，无需绑定银行卡），进入左侧 **API 和服务 → 库**，搜索并 **启用 Google Drive API**。
2. **配置身份平台并发布为自用正式状态**：进入左侧 **Google Auth Platform（Google 身份验证平台）→ 开始**，填写任意应用名称与支持邮箱，受众选择 **外部（External）**；完成创建后进入左侧 **Audience（目标对象）**，点击 **Publish App（发布应用）**（仅个人自用、测试人数 100 人以内无需提交 Google 官方审核，却可彻底避免 `403 access_denied` 以及 Testing 模式下每 7 天授权失效的问题）。
3. **创建桌面端客户端并下载 JSON**：进入 **Clients（客户端）→ 创建客户端**，应用类型务必选择 **桌面应用（Desktop app）**（**切勿选 Web 应用**），创建完成后直接点击 **下载 JSON**。
4. **一键导入并重新授权**：回到控制台右上角 **⚙ 设置 → 可选：自备 Google Drive OAuth Client ID**，点击 **导入 Google OAuth JSON** 选中下载的文件，保存设置后再点击顶部 **云盘授权**。首次授权若出现「Google 尚未验证此应用」，点击左下角 **「高级」→「转至 xxx（不安全）」**，并在权限页务必勾选 **Google 云端硬盘全部读写权限**。

---

## 常见问题（FAQ）

- **网络代理该怎么填？**
  - 建议使用 **HTTP 代理**（如 `http://127.0.0.1:7897`），不要填写 `socks5h://`（Python `urllib` 不兼容 `socks5h`）。留空则直连。
- **为什么没把 `rclone.conf` 和 `config.json` 传进仓库？**
  - `rclone.conf` 包含个人 Google Drive 访问令牌，`config.json` 包含本机路径与配置，均已写入 `.gitignore` 防止泄露。
- **Colab 首次跑 UVR 或 Applio 比较慢？**
  - 每次新申请的 Colab T4 运行时，首次执行 UVR 或 Applio 会自动创建独立 Python 3.12 环境并下载对应模型（约 1~2 分钟）；同一会话未释放前会直接复用环境。
- **云盘刷新批次或“保存分组”很慢（几十秒才完成）怎么办？**
  - 默认使用 `rclone` 公共共享 `client_id`，高峰期容易触发 Google Drive API 限流（单次云端移动可能耗时 50 秒以上）。
  - 建议按上方 [自备 Google Drive OAuth 凭据（可选提速指南）](#custom-drive-oauth) 导入免费的个人桌面端 OAuth JSON 并重新点击 **云盘授权**，速度会显著提升；后续如需切回默认公共授权，在 **⚙ 设置** 点击 **清空恢复默认** 并保存、重新 **云盘授权** 即可。
- **直传时进度已接近或达到原文件大小，却又出现 2× / 3× 体积继续上传、耗时很长是怎么回事？**
  - 这不是多上传了未知文件，而是 `rclone` 在触发 Google Drive 限流（常见于使用公共共享 `client_id` 时返回 `403 rateLimitExceeded`）或网络超时后自动从头重试，`rclone` 的累计统计会把历次重试字节叠加计入总计数（例如 41.9 MB 歌曲重试 3 轮会累计统计为 `125.6 MiB`），云盘最终仍只保存与原文件大小完全一致的单个文件。
  - 控制台会自动过滤调试噪音，并将公共 `client_id` 警告、限流退避与“第 N 轮重传”说明直接写入日志与进度条，同时默认采用 **64MB 分块**减少分片请求次数；如需彻底避免限流与反复重传，按 [自备 Google Drive OAuth 凭据（可选提速指南）](#custom-drive-oauth) 配置即可。
- **为什么明明勾了“翻唱完自动释放 GPU”，日志却提示已保留 GPU 运行时？**
  - 为防止 Colab Drive FUSE 缓存尚未回传到云端就销毁 VM 导致丢歌（含开启“覆盖已有成品”重跑同大小 WAV 的场景），控制台在自动释放前会通过 `rclone` 轮询校验每个新写入文件的大小与 **MD5**。若本地未连云盘或云端同步超时，会主动保留 GPU 运行时并发出黄色警告，确认 Google Drive 成品齐备后手动点击右上角 **释放 GPU** 即可。
- **忘记点“释放 GPU”直接关掉控制台黑框或网页会持续扣配额吗？**
  - 按 `Ctrl+C` 或直接点黑框 `×` 关闭控制台时，会立即终止本地子进程并通过脱离控制台的 `backend.gpu_reaper` 短命进程触发 `colab stop`（结束后自动退出，绝不在后台续跑重任务）；同时后台空闲 15 分钟（或全部网页关闭 5 分钟）也会自动停机。可在 `config.json` 中通过 `idle_timeout_minutes` / `no_client_timeout_minutes`（设为 `0` 即关闭）调整阈值。
- **云盘看得到歌曲/模型，但 Colab 跑分离或翻唱时提示找不到目录/文件？**
  - 请确认顶部 **云盘授权（rclone）** 与 **设置 → 切换 Colab 账号** 登录的是**同一个 Google 账号**，避免本地读写与 Colab 挂载指向不同账号的 Google Drive。
- **支持局域网其他设备访问或公网反代吗？**
  - 不建议也不默认支持。后端仅绑定本机 `127.0.0.1:8765`，并启用了 `Host`、`Origin` 与自定义请求头校验以防止跨站请求伪造（CSRF）和 DNS Rebinding；通过非 `127.0.0.1` / `localhost` 域名访问会返回 `HTTP 403`。

---

## 致谢

本项目基于以下优秀开源项目构建，特此致谢：
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) / UVR5 Roformer 模型作者（Viperx、Anvuew 等）
- [IAHispano/Applio](https://github.com/IAHispano/Applio)
- [rclone](https://rclone.org/)
- [google-colab-cli](https://pypi.org/project/google-colab-cli/)

## License

[MIT License](LICENSE)
