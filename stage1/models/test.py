import torch
from hgr_stage1 import HGRNetStage1

model = HGRNetStage1()
x = torch.randn(2, 3, 320, 320)
y = model(x)
print(y.shape)