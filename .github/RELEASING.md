# 发版与自动打包指南

本仓库采用 **GitHub App 机器人 + Changesets** 自动发版，并在推送 `v*` tag 后通过 GitHub Actions 云端并行打包 **Windows（绿色便携 `.zip` + Inno Setup `-setup.exe`）** 与 **macOS（Apple Silicon `arm64` + Intel `x86_64` `.dmg`）**，每个平台均提供 **Full（内置 `google-colab-cli` 与 `rclone`）** 与 **Lite（精简外置依赖）** 两种版本。

## 一次性的 GitHub App 密钥配置

本仓库复用你现有的 `rick-release-bot` GitHub App（与 `biliup-1.0.7`、`zhihu-backup` 相同）：
1. 在 GitHub **Settings → Developer settings → GitHub Apps → `rick-release-bot` → Install App** 中，将其安装到 `pingshazikdjnd/ai-cover-workflow`。
2. 在仓库 **Settings → Secrets and variables → Actions → Repository secrets** 添加：
   - `RELEASE_APP_CLIENT_ID`
   - `RELEASE_APP_PRIVATE_KEY`

## 日常发版流程

1. 首次发版前：在 Actions 页手动运行 **Release** workflow 并勾选 `force_tag`，或推送常规提交并合并 `chore(release): version packages` PR。
2. 以后只要提交或合并符合 Conventional Commits 的 PR（`feat:` 升 minor，`fix:`/`perf:` 升 patch）到 `main`：
   - `release.yml` 自动生成 `.changeset/*.md` 并由机器人创建/更新 `chore(release): version packages` PR；
   - 合并该 PR 后自动同步 `package.json`、`pyproject.toml`、`backend/server.py` 与 `CHANGELOG.md`，并推送 `vX.Y.Z` tag；
   - `build-release.yml` 自动在云端出包并发布到 GitHub Releases。
3. 如需不打 tag 直接在云端试打安装包，可在 GitHub Actions 手动运行 **Build and Release**（`workflow_dispatch`）并在运行页下载产物。
