# Diffusion-WorldModel-RL
HUST—CS大创项目：基于世界模型的扩散式强化学习算法研究

欢迎加入本项目！为了保证团队协作的顺畅，请所有成员在开始编写代码前，严格按照以下步骤配置本地开发环境。

以下内容具体细节部分，不明白如何操作的，可以使用AI指导操作。

## 0. 准备工作
在开始之前，请确保你的电脑上已经安装了以下基础软件：
* **Git**: 用于拉取和提交代码。
* **Anaconda**（强烈推荐）或 **Miniconda**: 用于管理 Python 虚拟环境。
* **PyCharm** (强烈推荐) 或 **VS Code**: 作为主力开发 IDE。

---

## 1. 克隆项目仓库到本地
请选择一个纯英文路径的文件夹存放项目，建议命名为“Diffusion-WorldModel-RL”：

1. 复制 GitHub 仓库链接：

    在仓库在主界面，点击绿色的 <> Code 按钮，确保选中的是 HTTPS 选项卡，然后点击右边的“复制”图标（链接应该是以 https://github.com/MrZhou-1234/Diffusion-WorldModel-RL.git 结尾）。

2. 在 PyCharm 中进行克隆（Clone）

    看顶部菜单栏，如果没有 “Git”，请点击 “版本控制”（英文版是 VCS） -> “获取自版本控制...” 或 “克隆...”。

3. 填写仓库信息

    在弹出的窗口中：

    URL：粘贴刚才从 GitHub 复制的 HTTPS 链接。

    目录（Directory）：点击右侧文件夹图标，选择刚才项目的位置。

    点击底部的 “克隆”（Clone）按钮。

4. 登录 GitHub 账号

    PyCharm 可能会弹出一个窗口要求你登录 GitHub。选择 “使用 GitHub 登录”（Log in via GitHub）。它会自动跳转到浏览器，点击授权按钮即可。
    
## 2. 创建 Conda 虚拟环境
本项目统一使用 Python 3.10 作为基础版本。打开 Anaconda Prompt（或终端），执行：

**创建名为 rl_env 的虚拟环境**

    conda create -n rl_env python=3.10 -y

**激活环境**
    
    conda activate rl_env

## 3. 安装核心引擎：Pytorch

由于团队成员的电脑硬件不同，请根据你当前使用的电脑硬件，选择对应的安装命令。

🔴 情况 A：电脑有 NVIDIA 独立显卡（如 RTX 4080、实验室 GPU 服务器）

适用对象：需要承担模型实际训练和大数据量推理的机器。

这将会安装带有 CUDA 加速的 PyTorch 版本（以 CUDA 12.1 为例，向下兼容绝大部分 30/40 系显卡）：

    conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

🔵 情况 B：电脑是 Intel/AMD 核显，或 Mac（纯写代码、跑小测试）

适用对象：仅用于本地编写代码、Debug、跑通极简基线网络的主机。

这将会安装纯 CPU 版本的 PyTorch，体积小且不会报底层的显卡驱动错误：

    conda install pytorch torchvision torchaudio cpuonly -c pytorch -y

## 4. 在 PyCharm 中配置该环境

环境安装好后，需要让 IDE 知道去哪里调用它：

1.用 PyCharm 打开 Diffusion-WorldModel-RL 文件夹。

2.点击右下角状态栏的 <无解释器> (No Interpreter) 或当前的 Python 版本号。

3.选择 添加新的解释器 (Add New Interpreter) -> 添加本地解释器 (Add Local Interpreter)。

4.在左侧选择 Conda 环境 (Conda Environment)。

5.在右侧勾选 使用现有环境 (Use existing environment)，并在下拉菜单中选中刚才创建的 rl_env。

6.点击确定，等待底部进度条扫描完成。

## 5. 最终验证

在 PyCharm 的终端（Terminal）中，确保最左侧带有 (rl_env)，输入 python 进入交互模式，粘贴以下代码进行测试：
   
      import torch
      print(f"PyTorch 版本: {torch.__version__}")
      print(f"是否支持 CUDA 加速: {torch.cuda.is_available()}")

如果你安装的是情况 A（GPU版），最后一行应输出 True。

如果你安装的是情况 B（CPU版），最后一行输出 False 属于正常现象，且不会有任何报错。