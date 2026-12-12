# Linux 原生评分环境

原生评分适用于 x86-64 Linux。推理继续使用训练用的 Python 和 CUDA。评分使用独立的 Python 3.11 CPU 环境、Chromium、TeX 和 Bubblewrap。Bubblewrap 为每条模型生成的程序提供无网络的执行环境，无需启动服务。

## 先检查评分节点

在将要运行评分的节点、仓库根目录执行。此命令只检查系统依赖，不下载模型。登录节点和计算节点的内核策略可能不同。

```bash
python scripts/setup_vinci_native.py --check-system
```

检查成功后，用普通用户运行一次安装命令。评测入口在首次使用原生评分时也会调用安装器。提前在可联网节点安装到共享磁盘可以节省 GPU 作业时间。

```bash
python scripts/setup_vinci_native.py
```

安装器查找 Python 3.11 并建立虚拟环境。如果当前节点提供 Conda，也可以自动创建 Python 3.11 环境。使用站点已有的 Python 时可传 `--python /path/to/python3.11`。默认目录是仓库下的 `work/vinci-eval/native`。自定义位置时，在安装和运行评测的终端中设置同一个变量。

```bash
export VINCI_NATIVE_ROOT=/path/on/shared-disk/vinci-native
python scripts/setup_vinci_native.py
```

请选择独立目录。安装器会检查系统工具和用户命名空间，再安装固定版本的评分包、Chromium 和约 2.31 GB 的公开指标权重。本机使用系统 TeX 时评分前缀约占 4.4 GiB，安装过程中还需给下载缓存留出空间。需要联网的步骤可以在相同架构和系统环境的节点完成。用 Python 虚拟环境时，运行节点还需要能按原绝对路径访问基础 Python。多次评测可复用同一份安装和下载，不同 checkpoint 使用各自的评测输出目录。

如果已经有按照 [assets.json](score_runtime/assets.json) 相对路径组织的原始文件，可以传 `--asset-cache /path/to/cache`。安装器会逐文件核对 SHA-256，缺少的文件按需下载。安装中断或需修复时，显式重跑同一条安装命令。

## 节点缺少系统包时

下列系统包对应 Debian 12 和 Ubuntu 22.04。已由集群提供时，用户安装步骤无需 sudo。管理员可在评分节点一次安装。

```bash
sudo apt-get update
sudo apt-get install -y bubblewrap util-linux patch poppler-utils ghostscript latexmk \
  texlive-science texlive-latex-extra texlive-pictures texlive-fonts-recommended lmodern \
  fontconfig fonts-liberation fonts-dejavu-core fonts-noto-cjk libgomp1 libcairo2 \
  libasound2 libatk1.0-0 libatk-bridge2.0-0 libatspi2.0-0 libcups2 libdbus-1-3 \
  libdrm2 libgbm1 libglib2.0-0 libnspr4 libnss3 libpango-1.0-0 libx11-6 libxcb1 \
  libxcomposite1 libxdamage1 libxext6 libxfixes3 libxkbcommon0 libxrandr2 libxrender1
```

### 没有 sudo

如果只缺 Bubblewrap，可在具有发行版软件源的 Debian/Ubuntu 节点将同发行版的二进制装到自己的评分前缀。

```bash
NATIVE="${VINCI_NATIVE_ROOT:-$PWD/work/vinci-eval/native}"
DEB_TMP=$(mktemp -d)
(cd "$DEB_TMP" && apt-get download bubblewrap && dpkg-deb -x ./*.deb extracted)
install -Dm755 "$DEB_TMP/extracted/usr/bin/bwrap" "$NATIVE/bin/bwrap"
```

内核仍须允许该用户创建隔离的用户和网络命名空间。如果作业策略禁止这些操作，可在 GPU 节点仅运行 `--phase generate`，将评测输出和测试数据保留在共享盘，在允许 Bubblewrap 的 Linux 节点运行 `--phase score` 和 `--phase judge`。[Bubblewrap 项目说明](https://github.com/containers/bubblewrap)

如果只缺系统 TeX，可把独立的用户 TeX Live 安装到 `$NATIVE/texlive`。安装器会查找其中的 `bin/<platform>/kpsewhich`，评分时按同一套 TeX 渲染。以下示例使用固定版的 TinyTeX，Poppler、Ghostscript 和浏览器的共享库仍由节点提供。

```bash
NATIVE="${VINCI_NATIVE_ROOT:-$PWD/work/vinci-eval/native}"
TEX_TMP=$(mktemp -d)
curl -fL --retry 3 'https://github.com/rstudio/tinytex-releases/releases/download/v2026.12.04/TinyTeX-linux-x86_64-v2026.12.04.tar.xz' -o "$TEX_TMP/tinytex.tar.xz"
(cd "$TEX_TMP" && echo '4623bb08cc7f7e591005d057f926d88b037bc8693222eb577140122a5a6058ea  tinytex.tar.xz' | sha256sum -c -) && \
  mkdir -p "$NATIVE/texlive" && \
  tar -xJf "$TEX_TMP/tinytex.tar.xz" --strip-components=1 -C "$NATIVE/texlive"
"$NATIVE/texlive/bin/x86_64-linux/tlmgr" install latexmk algorithms algorithmicx sttools datatool tracklang pgfplots \
  tikz-cd tikz-qtree tikz-dependency tikz-3dplot tikz-network threeparttable adjustbox
python scripts/setup_vinci_native.py --prefix "$NATIVE" --check-system
```

比较多个 checkpoint 时请沿用同一套 TeX 和字体。测试中同一条 Plot 参考答案在系统 TeX 下的 EMS 为 1.000000，在上述 TinyTeX 环境中为 0.999847。

请在专用的空 `texlive` 目录中解压。使用 `tlmgr` 时，镜像需与所选 TeX Live 的年度版本兼容。[TinyTeX 固定发布版](https://github.com/rstudio/tinytex-releases/releases/tag/v2026.12.04)
