import os
import fnmatch

# ================= 配置区域 =================
# 输出文件的保存路径
OUTPUT_DIR = './code-struct'
OUTPUT_FILENAME = 'code.txt'

# 要排除的文件或目录模式 (支持 Unix shell 风格通配符)
# 这里我已经按你的要求预设了一些
IGNORE_PATTERNS = [
    # 你的特定要求
    '*.log',
    '*.npy',
    '*.pth',       # 模型权重通常很大，建议排除
    '*.git*',      # git 目录
    '__pycache__', # python 缓存
    '*.png', '*.jpg', '*.jpeg', # 图片
    '*.pyc',
    '.DS_Store',   # Mac 系统文件
    'code-struct', # 排除输出目录本身，防止递归写入
    'venv',        # 排除虚拟环境
    '.idea', '.vscode' # IDE 配置
]

# ===========================================

def should_ignore(path, base_path):
    """检查文件或目录是否应该被忽略"""
    name = os.path.basename(path)
    
    # 检查是否匹配任何忽略模式
    for pattern in IGNORE_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False

def generate_tree(startpath):
    """生成文件树结构字符串"""
    tree_str = ["Project Directory Structure:", "============================"]
    
    for root, dirs, files in os.walk(startpath):
        # 过滤掉忽略的目录，修改 dirs 列表会影响 os.walk 的后续遍历
        dirs[:] = [d for d in dirs if not should_ignore(os.path.join(root, d), startpath)]
        
        level = root.replace(startpath, '').count(os.sep)
        indent = ' ' * 4 * (level)
        
        # 添加当前目录名
        if root != startpath:
            tree_str.append(f"{indent}{os.path.basename(root)}/")
        
        subindent = ' ' * 4 * (level + 1)
        
        # 添加文件
        for f in files:
            if not should_ignore(os.path.join(root, f), startpath):
                tree_str.append(f"{subindent}{f}")
                
    return "\n".join(tree_str) + "\n\n"

def is_binary(file_path):
    """简单的二进制文件检测"""
    try:
        with open(file_path, 'tr') as check_file:
            check_file.read()
            return False
    except:
        return True

def merge_files(startpath, output_path):
    """合并文件内容"""
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. 先生成树结构
    print("正在生成目录树...")
    tree_content = generate_tree(startpath)
    
    with open(output_path, 'w', encoding='utf-8') as outfile:
        # 写入树结构
        outfile.write(tree_content)
        outfile.write("="*50 + "\n")
        outfile.write("FILE CONTENTS START HERE\n")
        outfile.write("="*50 + "\n\n")
        
        # 2. 遍历并写入文件内容
        print("正在合并文件内容...")
        file_count = 0
        
        for root, dirs, files in os.walk(startpath):
            # 同样过滤目录，避免进入 .git 等深层目录
            dirs[:] = [d for d in dirs if not should_ignore(os.path.join(root, d), startpath)]
            
            for filename in files:
                file_path = os.path.join(root, filename)
                
                # 检查是否忽略
                if should_ignore(file_path, startpath):
                    continue
                    
                # 计算相对路径，方便 LLM 理解
                rel_path = os.path.relpath(file_path, startpath)
                
                # 检查是否是输出文件自己（防止无限循环）
                if os.path.abspath(file_path) == os.path.abspath(output_path):
                    continue

                # 尝试读取文件
                if is_binary(file_path):
                    print(f"跳过二进制文件: {rel_path}")
                    continue
                
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as infile:
                        content = infile.read()
                        
                        # 写入分隔符和文件名 (这是你要的格式)
                        outfile.write(f"\n{'='*60}\n")
                        outfile.write(f"File Path: {rel_path}\n")
                        outfile.write(f"{'='*60}\n")
                        outfile.write(content)
                        outfile.write("\n") # 确保文件末尾换行
                        
                        file_count += 1
                except Exception as e:
                    print(f"无法读取文件 {rel_path}: {e}")

    print(f"完成！已处理 {file_count} 个文件。")
    print(f"结果已保存至: {output_path}")

if __name__ == "__main__":
    current_dir = os.getcwd()
    target_file = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    
    merge_files(current_dir, target_file)