#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
视频相框照片替换系统 (Video Frame Photo Replacement System)
功能: 自动检测视频中的相框位置，并用新图片替换相框内的照片

Features:
- 自动相框检测与光流跟踪
- 智能尺寸调整与透视变换
- Lab颜色空间光照匹配
- Poisson无缝融合与阴影增强
- 高质量视频输出
"""

import cv2
import numpy as np
import os
import sys

class FrameReplacer:
    """视频相框照片替换器"""
    
    def __init__(self, video_path, replacement_img_path, output_path='output_replaced_video.avi'):
        """
        初始化处理器
        Args:
            video_path: 输入视频路径
            replacement_img_path: 替换图片路径
            output_path: 输出视频路径
        """
        self.video_path = video_path
        self.replacement_img_path = replacement_img_path
        self.output_path = output_path
        
        # 检查文件存在
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"���频文件不存在: {video_path}")
        if not os.path.exists(replacement_img_path):
            raise FileNotFoundError(f"替换图片不存在: {replacement_img_path}")
        
        # 打开视频
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")
        
        # 获取视频参数
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"✓ 视频信息: {self.width}x{self.height} @ {self.fps:.2f}FPS, 总帧数: {self.total_frames}")
        
        # 加载替换图片
        self.replacement_img = cv2.imread(replacement_img_path)
        if self.replacement_img is None:
            raise RuntimeError(f"无法加载替换图片: {replacement_img_path}")
        
        print(f"✓ 替换图片加载成功: {self.replacement_img.shape}")
        
        # 初始化输出视频
        self.fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.out = cv2.VideoWriter(output_path, self.fourcc, self.fps, (self.width, self.height))
        if not self.out.isOpened():
            raise RuntimeError(f"无法创建输出视频: {output_path}")
        
        # 参数
        self.prev_gray = None
        self.prev_pts = None
        self.frame_idx = 0
        self.frame_points = {}
        self.redetect_interval = 100
        
    def detect_frame_corners(self, frame):
        """检测相框的四个角点"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Canny边缘检测
        edges = cv2.Canny(gray, 30, 100)
        
        # 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # 找最大的四边形轮廓
        max_area = 0
        best_contour = None
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 1000:
                continue
                
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            
            if len(approx) == 4 and area > max_area:
                max_area = area
                best_contour = approx
        
        if best_contour is None:
            return None
        
        # 提取四个点并排序
        pts = best_contour.reshape(4, 2).astype(np.float32)
        rect = self._order_points(pts)
        return rect
    
    @staticmethod
    def _order_points(pts):
        """按顺序排列四个点"""
        rect = np.zeros((4, 2), dtype=np.float32)
        
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    def track_frame_corners(self, frame, prev_gray, prev_pts):
        """使用Lucas-Kanade光流跟踪相框角点"""
        if prev_pts is None or prev_gray is None:
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        prev_pts_lk = prev_pts.reshape(-1, 1, 2).astype(np.float32)
        new_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts_lk, None, **lk_params)
        
        if new_pts is None or status is None:
            return None
        
        good_pts = new_pts[status.flatten() == 1]
        
        if len(good_pts) < 4:
            return None
        
        if len(good_pts) > 4:
            good_pts = good_pts[:4]
        
        return good_pts.reshape(4, 2).astype(np.float32)
    
    def resize_replacement_image(self, frame_corners):
        """自动调整替换图片尺寸以适应相框"""
        # 计算相框的宽度和高度
        width = np.linalg.norm(frame_corners[1] - frame_corners[0])
        height = np.linalg.norm(frame_corners[3] - frame_corners[0])
        
        target_aspect = width / (height + 1e-6)
        img_aspect = self.replacement_img.shape[1] / (self.replacement_img.shape[0] + 1e-6)
        
        if target_aspect > img_aspect:
            new_h = int(height)
            new_w = int(height * img_aspect)
        else:
            new_w = int(width)
            new_h = int(width / (img_aspect + 1e-6))
        
        new_w = max(1, new_w)
        new_h = max(1, new_h)
        
        resized = cv2.resize(self.replacement_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # 如果尺寸不足，进行填充
        if resized.shape[0] < int(height) or resized.shape[1] < int(width):
            canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
            y_offset = (canvas.shape[0] - resized.shape[0]) // 2
            x_offset = (canvas.shape[1] - resized.shape[1]) // 2
            canvas[y_offset:y_offset+resized.shape[0], x_offset:x_offset+resized.shape[1]] = resized
            resized = canvas
        
        return resized
    
    def match_color_and_lighting(self, img_to_match, reference_frame, mask):
        """在Lab颜色空间进行颜色和光照匹配"""
        # 转换为Lab空间
        lab_img = cv2.cvtColor(img_to_match, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_ref = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        
        # 只考虑掩码区域的参考统计
        mask_float = mask.astype(np.float32) / 255.0
        mask_3d = np.dstack([mask_float] * 3)
        
        # 计算参考帧在掩码区域的均值和方差
        ref_mean = np.mean(lab_ref * mask_3d, axis=(0, 1)) / (np.mean(mask_float) + 1e-6)
        ref_std = np.std(lab_ref * mask_3d) + 1e-6
        
        # 计算待匹配图的均值和方差
        img_mean = np.mean(lab_img)
        img_std = np.std(lab_img) + 1e-6
        
        # 应用匹配
        lab_img_matched = (lab_img - img_mean) * (ref_std / img_std) + ref_mean
        
        # 限制数值范围
        lab_img_matched = np.clip(lab_img_matched, 0, 255)
        
        # 转换回BGR
        result = cv2.cvtColor(np.uint8(lab_img_matched), cv2.COLOR_LAB2BGR)
        
        return result
    
    def enhance_shadow_and_seamless_blend(self, frame, warped_img, mask):
        """增强阴影并进行无缝融合"""
        # 计算掩码中心
        M = cv2.moments(mask)
        center_x = int(M['m10'] / (M['m00'] + 1e-6))
        center_y = int(M['m01'] / (M['m00'] + 1e-6))
        center = (center_x, center_y)
        
        # 使用Poisson无缝融合
        try:
            output = cv2.seamlessClone(warped_img, frame, mask, center, cv2.NORMAL_CLONE)
        except:
            # 如果seamlessClone失败，使用简单融合
            mask_float = mask.astype(np.float32) / 255.0
            mask_3d = np.dstack([mask_float] * 3)
            output = (frame * (1 - mask_3d) + warped_img * mask_3d).astype(np.uint8)
        
        # 增强边缘阴影
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_eroded = cv2.erode(mask, kernel, iterations=2)
        shadow_region = cv2.subtract(mask, mask_eroded)
        
        # 在边界应用阴影
        shadow_region_3d = np.dstack([shadow_region] * 3).astype(np.float32) / 255.0
        shadow_strength = 0.08
        output = (output.astype(np.float32) * (1 - shadow_region_3d * shadow_strength) + 
                 np.zeros_like(output, dtype=np.float32) * shadow_region_3d * shadow_strength).astype(np.uint8)
        
        return output
    
    def process_video(self):
        """处理视频"""
        print("\n开始处理视频...\n")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            self.frame_idx += 1
            
            # 显示进度
            if self.frame_idx % 30 == 0:
                progress = (self.frame_idx / self.total_frames) * 100
                print(f"进度: {self.frame_idx}/{self.total_frames} ({progress:.1f}%)")
            
            # 检测或跟踪相框
            if self.frame_idx % self.redetect_interval == 1:
                frame_pts = self.detect_frame_corners(frame)
                if frame_pts is not None:
                    self.frame_points[self.frame_idx] = frame_pts
                    print(f"  ✓ 帧 {self.frame_idx}: 检测到相框")
            else:
                if self.prev_gray is not None and self.prev_pts is not None:
                    tracked_pts = self.track_frame_corners(frame, self.prev_gray, self.prev_pts)
                    if tracked_pts is not None:
                        self.frame_points[self.frame_idx] = tracked_pts
                    else:
                        if self.frame_idx - 1 in self.frame_points:
                            self.frame_points[self.frame_idx] = self.frame_points[self.frame_idx - 1]
            
            # 如果有相框点，进行替换
            if self.frame_idx in self.frame_points:
                frame_pts = self.frame_points[self.frame_idx]
                
                try:
                    # 调整替换图片尺寸
                    resized_img = self.resize_replacement_image(frame_pts)
                    
                    # 计算透视变换
                    src_pts = np.float32([[0, 0], [resized_img.shape[1], 0], 
                                         [resized_img.shape[1], resized_img.shape[0]], 
                                         [0, resized_img.shape[0]]])
                    M = cv2.getPerspectiveTransform(src_pts, frame_pts)
                    
                    # 透视变换
                    warped = cv2.warpPerspective(resized_img, M, (self.width, self.height))
                    
                    # 创建掩码
                    mask = np.zeros((self.height, self.width), dtype=np.uint8)
                    cv2.fillConvexPoly(mask, np.int32(frame_pts), 255)
                    
                    # 掩码羽化
                    mask = cv2.GaussianBlur(mask, (31, 31), 0)
                    
                    # 颜色和光照匹配
                    warped_matched = self.match_color_and_lighting(warped, frame, mask)
                    
                    # 无缝融合和阴影增强
                    frame = self.enhance_shadow_and_seamless_blend(frame, warped_matched, mask)
                    
                except Exception as e:
                    print(f"  ⚠ 帧 {self.frame_idx} 处理错误: {e}")
            
            # 保存灰度图用于光流跟踪
            self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.frame_idx in self.frame_points:
                self.prev_pts = self.frame_points[self.frame_idx]
            
            # 写入输出视频
            self.out.write(frame)
        
        # 释放资源
        self.cap.release()
        self.out.release()
        
        print(f"\n✓ 处理完成！")
        print(f"✓ 输出文件: {self.output_path}")
        print(f"✓ 总帧数: {self.frame_idx}")


def main():
    """主函数"""
    print("=" * 60)
    print("视频相框照片替换系统 (Video Frame Photo Replacement)")
    print("=" * 60)
    
    # 文件���
    video_file = "01e6e7d58b66ffc90103700191f99bea64_258.mp4"
    replacement_file = "WhatsApp Image 2026-05-12 at 13.03.09.jpg"
    output_file = "output_replaced_video.avi"
    
    # 检查文件
    if not os.path.exists(video_file):
        print(f"❌ 错误: 找不到视频文件 '{video_file}'")
        print(f"   请确保该文件在当前目录: {os.getcwd()}")
        sys.exit(1)
    
    if not os.path.exists(replacement_file):
        print(f"❌ 错误: 找不到替换图片 '{replacement_file}'")
        print(f"   请确保该文件在当前目录: {os.getcwd()}")
        sys.exit(1)
    
    try:
        # 创建处理器并处理
        replacer = FrameReplacer(video_file, replacement_file, output_file)
        replacer.process_video()
        
        print("\n" + "=" * 60)
        print("✓ 处理成功！您可以下载输出视频")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
