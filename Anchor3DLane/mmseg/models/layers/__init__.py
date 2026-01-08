# inside __init__ of the head (after you know feature dim)
self.use_temporal = cfg.get('use_temporal', False)
if self.use_temporal:
    # feature_dim should match the per-frame pooled feature dim you will feed (e.g., C from backbone or head)
    feature_dim = cfg.get('temporal_feature_dim', 256)
    self.temporal_net = TemporalLSTM(
        in_channels=feature_dim,
        hidden_size=cfg.get('temporal_hidden', 256),
        num_layers=cfg.get('temporal_layers', 1),
        bidirectional=cfg.get('temporal_bi', False),
        proj_back=True,
        dropout=cfg.get('temporal_dropout', 0.0)
    )
else:
    self.temporal_net = None
