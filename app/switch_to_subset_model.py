#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
切换网页应用到使用thermal_weapon_subset模型（较小版本）
"""

import os
import shutil

def switch_to_subset_model():
    print("🔄 切换到 thermal_weapon_subset 模型")
    print("="*60)
    
    # 当前和新的模型路径
    current_model_dir = "../model_outputs/thermal_weapon_v72"
    subset_model_dir = "../model_outputs/thermal_weapon_subset"
    
    # 检查模型是否存在
    subset_model_path = os.path.join(subset_model_dir, "weights", "best.pt")
    if not os.path.exists(subset_model_path):
        print(f"❌ 找不到subset模型: {subset_model_path}")
        return False
    
    print(f"✅ 找到subset模型: {subset_model_path}")
    
    # 检查模型大小
    model_size = os.path.getsize(subset_model_path) / (1024*1024)  # MB
    print(f"📊 模型大小: {model_size:.1f} MB")
    
    # 更新main.py中的模型路径
    main_py_path = "main.py"
    if os.path.exists(main_py_path):
        with open(main_py_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 替换模型路径
        old_path = "'thermal_weapon_v72'"
        new_path = "'thermal_weapon_subset'"
        
        if old_path in content:
            new_content = content.replace(old_path, new_path)
            
            # 备份原文件
            backup_path = "main.py.backup"
            shutil.copy2(main_py_path, backup_path)
            print(f"📦 已备份原文件到: {backup_path}")
            
            # 写入新内容
            with open(main_py_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            print("✅ 已更新main.py中的模型路径")
            print(f"   {old_path} -> {new_path}")
            
            return True
        else:
            print(f"⚠️  在main.py中未找到: {old_path}")
            return False
    else:
        print("❌ 找不到main.py文件")
        return False

def show_model_comparison():
    print("\n📊 模型版本对比")
    print("="*60)
    
    models = [
        ("thermal_weapon_v72", "标准版本"),
        ("thermal_weapon_v73", "优化版本"), 
        ("thermal_weapon_subset", "轻量版本")
    ]
    
    for model_name, description in models:
        model_path = f"../model_outputs/{model_name}/weights/best.pt"
        if os.path.exists(model_path):
            size = os.path.getsize(model_path) / (1024*1024)
            print(f"✅ {model_name} ({description}): {size:.1f} MB")
        else:
            print(f"❌ {model_name} ({description}): 文件不存在")

def recommend_model():
    print("\n💡 模型选择建议")
    print("="*60)
    print("🚀 thermal_weapon_subset - 推荐用于网页应用")
    print("   ✅ 模型较小，加载速度快")
    print("   ✅ 推理速度快，适合实时检测")  
    print("   ✅ YOLOv8s架构，平衡性能和速度")
    print("")
    print("🎯 thermal_weapon_v73 - 追求最高精度")
    print("   ✅ 完整训练100轮")
    print("   ✅ 性能可能更好") 
    print("   ⚠️  可能推理稍慢")

if __name__ == '__main__':
    try:
        show_model_comparison()
        recommend_model()
        
        print("\n" + "="*60)
        choice = input("是否切换到subset模型？(y/n): ").lower().strip()
        
        if choice in ['y', 'yes', '是', '1']:
            success = switch_to_subset_model()
            if success:
                print("\n🎉 模型切换成功！")
                print("💻 现在可以重启网页应用来使用新模型")
                print("   cd app && python main.py")
            else:
                print("\n❌ 模型切换失败")
        else:
            print("\n✋ 已取消切换")
            
    except Exception as e:
        print(f"❌ 操作失败: {e}")
        import traceback
        traceback.print_exc() 