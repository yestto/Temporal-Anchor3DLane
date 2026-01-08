"""
Test suite for Temporal-Anchor3DLane implementation.
Tests loss components, temporal fusion, and module integration.
"""

import torch
import torch.nn as nn
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_temporal_consistency_loss():
    """Test TemporalConsistencyLoss module."""
    print("=" * 60)
    print("Testing TemporalConsistencyLoss...")
    
    from mmseg.models.losses.temporal_consistency_loss import TemporalConsistencyLoss
    
    loss_fn = TemporalConsistencyLoss(reduction='mean', smooth_type='smooth_l1')
    
    # Create dummy predictions
    batch_size = 4
    num_lanes = 10
    num_points = 20
    
    pred_t = torch.randn(batch_size, num_lanes, num_points)
    pred_t_minus_1 = torch.randn(batch_size, num_lanes, num_points)
    
    # Test forward
    loss = loss_fn(pred_t, pred_t_minus_1)
    
    assert loss.shape == torch.Size([]), f"Expected scalar, got {loss.shape}"
    assert not torch.isnan(loss), "Loss is NaN"
    print(f"   ✅ Temporal consistency loss: {loss.item():.4f}")
    
    # Test with valid mask
    valid_mask = torch.ones(batch_size, num_lanes, num_points)
    valid_mask[:, :, 10:] = 0  # Mask half the points
    
    loss_masked = loss_fn(pred_t, pred_t_minus_1, valid_mask=valid_mask)
    print(f"   ✅ Masked temporal loss: {loss_masked.item():.4f}")
    
    print("   ✅ TemporalConsistencyLoss tests passed!")
    return True


def test_balanced_l1_loss():
    """Test BalancedL1Loss module."""
    print("=" * 60)
    print("Testing BalancedL1Loss...")
    
    from mmseg.models.losses.balanced_l1_loss import BalancedL1Loss
    
    loss_fn = BalancedL1Loss(alpha=0.5, gamma=1.5, beta=1.0, reduction='mean')
    
    pred = torch.randn(10, 20)
    target = torch.randn(10, 20)
    
    loss = loss_fn(pred, target)
    
    assert not torch.isnan(loss), "Loss is NaN"
    print(f"   ✅ Balanced L1 loss: {loss.item():.4f}")
    print("   ✅ BalancedL1Loss tests passed!")
    return True


def test_chamfer_loss():
    """Test ChamferLoss module."""
    print("=" * 60)
    print("Testing ChamferLoss...")
    
    from mmseg.models.losses.chamfer_loss import ChamferLoss
    
    loss_fn = ChamferLoss(reduction='mean')
    
    # Create point sets
    batch_size = 4
    num_points = 20
    dim = 2
    
    pred_pts = torch.randn(batch_size, num_points, dim)
    gt_pts = torch.randn(batch_size, num_points, dim)
    
    loss = loss_fn(pred_pts, gt_pts)
    
    assert not torch.isnan(loss), "Loss is NaN"
    print(f"   ✅ Chamfer loss: {loss.item():.4f}")
    print("   ✅ ChamferLoss tests passed!")
    return True


def test_lane_loss_init():
    """Test LaneLoss initialization with new parameters."""
    print("=" * 60)
    print("Testing LaneLoss initialization...")
    
    from mmseg.models.losses.lane_loss import LaneLoss
    
    # Test with new parameters
    loss_fn = LaneLoss(
        focal_alpha=0.25,
        focal_gamma=2.0,
        anchor_len=20,
        gt_anchor_len=200,
        anchor_steps=[5, 10, 15, 20, 30, 40, 50, 60, 80, 100],
        use_dice=True,
        use_temporal=True,
        dice_weight=0.5,
        temporal_weight=0.3,
        escop_warmup=5000,
        use_uncertainty=True,
        assign_cfg=dict(
            type='TopkAssigner',
            pos_k=3,
            neg_k=450,
            anchor_len=20,
            metric='Euclidean'
        )
    )
    
    # Check parameters
    assert hasattr(loss_fn, 'use_dice'), "Missing use_dice"
    assert hasattr(loss_fn, 'use_temporal'), "Missing use_temporal"
    assert hasattr(loss_fn, 'escop_warmup'), "Missing escop_warmup"
    assert loss_fn.log_vars.shape[0] == 7, f"Expected 7 log_vars, got {loss_fn.log_vars.shape[0]}"
    
    print(f"   ✅ LaneLoss initialized with 7 uncertainty components")
    print(f"   ✅ ESCOP warmup: {loss_fn.escop_warmup}")
    print(f"   ✅ Dice enabled: {loss_fn.use_dice}")
    print(f"   ✅ Temporal enabled: {loss_fn.use_temporal}")
    print("   ✅ LaneLoss initialization tests passed!")
    return True


def test_module_imports():
    """Test that all modules can be imported."""
    print("=" * 60)
    print("Testing module imports...")
    
    try:
        from mmseg.models.losses import (
            BalancedL1Loss,
            ChamferLoss,
            TemporalConsistencyLoss,
            LaneLoss
        )
        print("   ✅ All loss modules imported successfully")
    except ImportError as e:
        print(f"   ❌ Import error: {e}")
        return False
    
    try:
        from mmseg.models.lane_detector.anchor_3dlane_multiframe import Anchor3DLaneMF
        print("   ✅ Anchor3DLaneMF imported successfully")
    except ImportError as e:
        print(f"   ❌ Import error: {e}")
        return False
    
    return True


def test_config_load():
    """Test that config file loads without errors."""
    print("=" * 60)
    print("Testing config file...")
    
    try:
        from mmcv import Config
        config_path = 'configs/openlane/anchor3dlane_mf.py'
        
        if os.path.exists(config_path):
            cfg = Config.fromfile(config_path)
            print(f"   ✅ Config loaded: {config_path}")
            
            # Check new parameters
            if hasattr(cfg.model, 'loss_lane'):
                loss_cfg = cfg.model.loss_lane
                print(f"   ✅ use_dice: {loss_cfg.get('use_dice', 'not set')}")
                print(f"   ✅ escop_warmup: {loss_cfg.get('escop_warmup', 'not set')}")
            
            if hasattr(cfg.model, 'temporal_dropout'):
                print(f"   ✅ temporal_dropout: {cfg.model.temporal_dropout}")
        else:
            print(f"   ⚠️  Config file not found: {config_path}")
    except Exception as e:
        print(f"   ❌ Config error: {e}")
        return False
    
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("🧪 Temporal-Anchor3DLane Test Suite")
    print("=" * 60 + "\n")
    
    results = {}
    
    # Run tests
    results['module_imports'] = test_module_imports()
    results['temporal_consistency_loss'] = test_temporal_consistency_loss()
    results['balanced_l1_loss'] = test_balanced_l1_loss()
    results['chamfer_loss'] = test_chamfer_loss()
    results['lane_loss_init'] = test_lane_loss_init()
    results['config_load'] = test_config_load()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, passed_flag in results.items():
        status = "✅ PASS" if passed_flag else "❌ FAIL"
        print(f"   {status}: {test_name}")
    
    print(f"\n   Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
    else:
        print("\n⚠️  Some tests failed. Please review.")
    
    print("=" * 60 + "\n")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
