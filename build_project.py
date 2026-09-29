import os

# 这是项目的全套蓝图。只创建缺失文件，不覆盖已有代码。
file_structure = [
    ".gitignore",
    "README.md",
    "前期准备工作.md",
    "requirements.txt",
    "configs/__init__.py",
    "configs/world_model_config.yaml",
    "configs/diffusion_config.yaml",
    "envs/__init__.py",
    "envs/wrapper.py",
    "envs/register.py",
    "models/__init__.py",
    "models/world_model/__init__.py",
    "models/world_model/rssm.py",
    "models/world_model/latent_sampler.py",
    "models/world_models/__init__.py",
    "models/world_models/rssm.py",
    "models/diffusion/__init__.py",
    "models/diffusion/unet.py",
    "models/diffusion/gaussian_diffusion.py",
    "scripts/train_world_model.py",
    "scripts/train_policy.py",
    "scripts/evaluate.py",
    "utils/__init__.py",
    "utils/config.py",
    "utils/logger.py",
    "utils/normalization.py"
]

# 单独需要创建的空文件夹（比如放数据集的地方）
empty_dirs = [
    "data/d4rl_datasets",
    "checkpoints",
    "runs"
]

print("🚀 开始一键生成项目目录结构...\n")

# 1. 批量创建文件及其所在的父文件夹
for file_path in file_structure:
    # 提取文件所在的文件夹路径
    dir_name = os.path.dirname(file_path)
    
    # 如果文件夹路径存在，且还没被创建，就先建文件夹
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name)
        print(f"📁 创建文件夹: {dir_name}/")
        
    # 如果文件本身不存在，就创建一个空文件
    if not os.path.exists(file_path):
        with open(file_path, 'w', encoding='utf-8') as f:
            pass
        print(f"📄 创建文件:   {file_path}")

# 2. 批量创建单独的空文件夹
for d in empty_dirs:
    if not os.path.exists(d):
        os.makedirs(d)
        print(f"📁 创建空目录: {d}/")

print("\n🎉 大功告成！项目全套框架已瞬间生成！")
