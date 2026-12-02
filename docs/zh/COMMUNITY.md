# 社区、安全与发布指南

[English](../en/COMMUNITY.md) | [简体中文](../zh/COMMUNITY.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

## 贡献指南

欢迎通过 issue 和 Pull Request 参与项目。较大的算法或接口修改，请先在 issue 中讨论实现方案。

### 开发环境

按[复现说明](REPRODUCIBILITY.md)配置 Python 3.11 和所需依赖，再安装开发工具：

```bash
python -m pip install -e '.[test]'
```

SimNIBS 集成需要 4.6.0；FSL 仅用于可选的本地数值对照。

### 修改约定

每个 Pull Request 聚焦一个改动。英文和中文指南同步更新，`docs/` 下保留的完整兼容副本也要同步。公开源码注释、docstring、CLI 帮助和错误信息使用英文。

数值修改应说明影响哪个处理阶段，使用相同输入、参数和求解器设置进行比较，报告坐标约定、张量差异及相关 QA 结果。性能报告需说明硬件、线程数、缓存状态和计时范围，具体方法见[算法说明](METHODS.md)和[性能记录](BENCHMARKS.md)。

不要提交患者数据、凭据、缓存或生成的仿真结果。改编代码应保留来源与许可说明。

### 检查方法

按改动范围选择检查。文档修改运行：

```bash
python scripts/check_markdown_links.py
python scripts/verify_version.py
git diff --check
```

代码修改运行 Ruff 和相关测试；共享数值内核的修改还需要执行 `python scripts/run_coverage.py`。硬件相关修改应在对应设备上运行，无法执行的检查请在提交中注明。

Pull Request 应说明问题、修改后的行为和检查方法，并在[更新记录](CHANGELOG.md)中补充用户可见的变化。

## 行为准则

参与 issue、讨论和 Pull Request 时，请尊重其他参与者。

- 围绕技术问题讨论，不进行人身攻击。
- 提供建设性反馈，欢迎不同经验水平的贡献者。
- 尊重隐私、署名和数据使用条款。

骚扰、歧视、威胁、曝光他人隐私及反复干扰讨论的行为不可接受。维护者可视情节移除内容、发出警告或限制参与。

行为问题请通过仓库所有者 [GitHub 主页](https://github.com/ayakacxy)提供的联系信息私下反馈，避免在公开 issue 中发布个人信息。维护者会尽可能保密处理。

## 安全政策

安全修复面向最新发布版本和 `main` 分支。

### 报告漏洞

安全缺陷请通过 [GitHub 私密漏洞报告](https://github.com/ayakacxy/dwi2cond-xp/security/advisories/new)提交，说明受影响版本、复现步骤、影响和建议的缓解措施。尚未修复的漏洞应避免公开披露。

复现示例请使用合成输入。附件中应移除凭据、身份信息和受访问限制的医学数据。

### 范围

软件包读取扩散影像、张量、网格和配置文件，并可调用已安装的 SimNIBS 求解器。项目不上传输入数据，也不收集遥测信息。数值结果异常通常应作为软件缺陷报告；由安全漏洞导致的问题除外。具体渠道见[使用支持](COMMUNITY.md)。

## 技术支持

安装和使用问题请在 [GitHub Discussions](https://github.com/ayakacxy/dwi2cond-xp/discussions) 中提出。软件缺陷、性能问题和功能建议请使用仓库的 [issue 模板](https://github.com/ayakacxy/dwi2cond-xp/issues/new/choose)。

报告中请提供软件包版本、操作系统、Python 和 SimNIBS 版本、所选预处理与配准模式、工作进程数、完整命令及报错信息。小规模合成示例有助于复现问题。性能报告还需说明图像尺寸、缓存状态和计时包含的步骤。

分享日志或 QA 文件前，移除患者数据、凭据和私有路径。欢迎使用英文或中文报告问题；安全问题请按[安全政策](COMMUNITY.md)提交。

超出本软件包范围的 SimNIBS 或 FSL 行为，请向相应上游项目咨询。

## 发布流程

发布附件通过 GitHub 的 annotated 版本标签提供，标题直接使用版本号，如 `v0.4.0`。目前不发布到 PyPI。

### 准备

1. 整理[更新记录](CHANGELOG.md)中对应版本的内容，同步版本元数据。
2. 同步中英文和旧路径下的完整文档副本，检查示例、本地链接、图片和公式。
3. 按改动范围执行检查。数值修改需要完整发布检查；纯文档修正检查源码不变性和安装包。
4. 构建并检查分发文件：

```bash
python scripts/verify_version.py
python scripts/check_markdown_links.py
python scripts/verify_release.py --repository .
python -m build --outdir .work/package/dist
python -m twine check .work/package/dist/*
check-wheel-contents .work/package/dist/*.whl
python scripts/build_release_metadata.py --dist .work/package/dist
python scripts/verify_release.py --dist .work/package/dist
```

正常代码发布的最终提交应通过 Linux、macOS、Windows、打包和安全检查。完整数值检查为 `python scripts/run_coverage.py`，环境和依赖审计命令见[复现说明](REPRODUCIBILITY.md)。

### 发布

从已验证提交创建 annotated 标签。发布工作流构建 wheel 和源码包，生成 CycloneDX SBOM 与校验文件，签发分发文件证明，并发布对应版本说明。更新记录必须包含该标签的非空章节。

Release 正文使用一种语言，并链接到完整译文；标题使用版本号。发布到其他注册表需要单独配置。

### 修正历史标签

已发布标签通常保持固定。经授权修正时，先记录旧标签对象、提交、Release ID 和附件摘要，并在 `refs/tags/` 以外保留备份引用。

文档修正应保持计算源码、依赖和测试不变，构建包含修正文档的包并验证后再替换附件。使用旧对象 ID 和 `--force-with-lease` 只更新指定标签，保留原附件及说明以便回退。

同版本算法替换需要源码复核、数值回归和完整发布检查，版本说明应描述行为变化，不能作为纯文档修正处理。

### 核对公开版本

下载发布后的 wheel、源码包、SBOM 和校验文件，检查：

- 标签指向预期提交，Release 已公开；
- 下载文件的 SHA-256 与 `SHA256SUMS` 及上传文件一致；
- 包内源码、README 和文档与该提交对应；
- 安装、导入、版本和 CLI 帮助正常；
- 可用来源证明对应这些文件摘要及预期工作流；
- 页面标题及翻译链接正确。

在项目台账记录提交、附件摘要、检查结果和回退位置。重建安装包后需要新的来源证明，旧摘要的证明不适用于替换文件。
