import torch
import numpy as np
from mmcv import Config
import os

print("=" * 60)
print("🔍 Testing Anchor3DLane Installation")
print("=" * 60)

# ------------------------------
# ✔ Use a config file that exists in your repo
# ------------------------------
config_file = 'configs/openlane/anchor3dlane.py'
checkpoint_file = 'checkpoints/openlane_anchor3dlane.pth'

print("\n📁 Checking files...")

# Check config file
if os.path.exists(config_file):
    print(f"   ✅ Config file found: {config_file}")
else:
    print(f"   ❌ Config file NOT found: {config_file}")
    print("   Available configs in configs/openlane/:")
    os.system("ls configs/openlane/")
    exit(1)

# Check checkpoint file
if os.path.exists(checkpoint_file):
    print(f"   ✅ Checkpoint found: {checkpoint_file}")
    file_size = os.path.getsize(checkpoint_file) / (1024 * 1024)
    print(f"      Size: {file_size:.2f} MB")
else:
    print(f"   ❌ Checkpoint NOT found: {checkpoint_file}")
    print("   Make sure you downloaded the pretrained weights.")
    exit(1)

# ------------------------------
# 🔧 Test PyTorch
# ------------------------------
print("\n🔧 Testing PyTorch installation...")
print(f"   PyTorch version: {torch.__version__}")
print(f"   CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"   GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA version: {torch.version.cuda}")
else:
    print(f"   ⚠️  No GPU detected - using CPU")

# ------------------------------
# 📦 Test MMCV
# ------------------------------
print("\n📦 Testing mmcv installation...")
try:
    import mmcv
    print(f"   ✅ mmcv version: {mmcv.__version__}")
except ImportError:
    print(f"   ❌ mmcv not installed properly")
    exit(1)

# ------------------------------
# 🏗️ Load Config
# ------------------------------
print("\n🏗️  Loading configuration...")
try:
    cfg = Config.fromfile(config_file)
    print(f"   ✅ Configuration loaded successfully")
    if "model" in cfg:
        print(f"      Model type: {cfg.model.get('type', 'Unknown')}")
except Exception as e:
    print(f"   ❌ Error loading config: {e}")
    exit(1)

# ------------------------------
# 🧠 Load Checkpoint
# ------------------------------
print("\n🧠 Loading checkpoint...")
try:
    checkpoint = torch.load(checkpoint_file, map_location='cpu')
    
    if 'state_dict' in checkpoint:
        print(f"   ✅ Checkpoint loaded successfully")
        print(f"      Number of parameters: {len(checkpoint['state_dict'])}")
    else:
        print(f"   ⚠️ Checkpoint loaded (unknown format), but no state_dict found.")
except Exception as e:
    print(f"   ❌ Error loading checkpoint: {e}")
    exit(1)

print("\n" + "=" * 60)
print("🎉 ALL TESTS PASSED!")
print("=" * 60)
print("\n✨ Your Anchor3DLane installation is correct!")
print("📝 Next: Run inference or training using your configs")
print("=" * 60)

