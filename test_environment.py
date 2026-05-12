#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境检查脚本 - 验证系统环境和输入文件
"""

import os
import sys
import cv2
import numpy as np

def print_header(text):
    """打印标题"""
    print("\n" + "=" * 60)
    print(text.center(60))
    print("=" * 60)

def print_check(result, text):
    """打印检查结果"""
    symbol = "✓" if result else "✗"
    status = "成功" if result else "失败"
    print(f"{symbol} {text}: {status}")

def check_environment():
    """检查环境"""
    print_header("环境检查")
    
    # 检查Python版本
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"\nPython版本: {py_version}")
    py_ok = sys.version_info >= (3, 7)
    print_check(py_ok, "Python版本 (>=3.7)")
    
    # 检查OpenCV
    cv_version = cv2.__version__
    print(f"OpenCV版本: {cv_version}")
    cv_ok = cv_version.startswith('4') or cv_version.startswith('3')
    print_check(cv_ok, "OpenCV版本")
    
    # 检查NumPy
    np_version = np.__version__
    print(f"NumPy版本: {np_version}")
    print_check(True, "NumPy")
    
    return py_ok and cv_ok

def check_files():
    """检查输入文件"""
    print_header("输入文件检查")
    
    video_file = "01e6e7d58b66ffc90103700191f99bea64_258.mp4"
    replacement_file = "WhatsApp Image 2026-05-12 at 13.03.09.jpg"
    
    # 检查视频文件
    video_exists = os.path.exists(video_file)
    print_check(video_exists, f"视频文件: {video_file}")
    
    if video_exists:
        # 检查视频是否可以打开
        cap = cv2.VideoCapture(video_file)
        video_ok = cap.isOpened()
        print_check(video_ok, "视频文件可读")
        
        if video_ok:
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"  分辨率: {width}×{height}")
            print(f"  帧率: {fps:.2f} FPS")
            print(f"  总帧数: {frames}")
        cap.release()
    else:
        video_ok = False
    
    # 检查替换图片
    img_exists = os.path.exists(replacement_file)
    print_check(img_exists, f"替换图片: {replacement_file}")
    
    if img_exists:
        # 检查图片是否可以加载
        img = cv2.imread(replacement_file)
        img_ok = img is not None
        print_check(img_ok, "替换图片可读")
        
        if img_ok:
            h, w, c = img.shape
            print(f"  分辨率: {w}×{h}")
            print(f"  通道数: {c}")
    else:
        img_ok = False
    
    return video_ok and img_ok

def check_disk_space():
    """检查磁盘空间"""
    print_header("磁盘空间检查")
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        free_mb = free / (1024 * 1024)
        print(f"可用空间: {free_mb:.2f} MB")
        
        space_ok = free_mb > 100
        print_check(space_ok, "磁盘空间充足 (>100MB)")
        return space_ok
    except:
        print("⚠ 无法检查磁盘空间")
        return True

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("视频相框替换系统 - 环境检查".center(60))
    print("=" * 60)
    
    env_ok = check_environment()
    files_ok = check_files()
    disk_ok = check_disk_space()
    
    print_header("检查结果")
    
    if env_ok and files_ok and disk_ok:
        print("\n✓ 所有检查通过！")
        print("\n您可以运行: python replace_frame_photo.py\n")
        return 0
    else:
        print("\n✗ 存在以下问题:")
        if not env_ok:
            print("  - 环境不符合要求")
        if not files_ok:
            print("  - 输入文件缺失或无法读取")
        if not disk_ok:
            print("  - 磁盘空间不足")
        print()
        return 1

if __name__ == '__main__':
    sys.exit(main())
