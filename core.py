import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
FOREST, TILE = 1, 64
TILE_HA = 40.96  # 64 px x 10 m = 640 m per side
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = transforms.Compose([transforms.Resize(128), transforms.ToTensor(), NORM])

def build(name, pretrained=False):
    if name == "mobilenet":
        m = models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(CLASSES))
    else:
        m = models.resnet50(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m

@torch.no_grad()
def classify_grid(model, img):
    cols, rows = img.width // TILE, img.height // TILE
    tiles = [EVAL_TF(img.crop((c*TILE, r*TILE, (c+1)*TILE, (r+1)*TILE)))
             for r in range(rows) for c in range(cols)]
    probs = torch.cat([model(b).softmax(1) for b in torch.stack(tiles).split(64)])
    return probs.reshape(rows, cols, -1).numpy()

def detect_loss(model, before, after, threshold):
    b, a = classify_grid(model, before), classify_grid(model, after)
    was = (b.argmax(2) == FOREST) & (b.max(2) >= threshold)
    lost = was & (a.argmax(2) != FOREST) & (a.max(2) >= threshold)
    return was, lost, a.argmax(2)

def overlay(img, mask):
    out = np.array(img).astype(float)
    for r, c in zip(*np.nonzero(mask)):
        s = out[r*TILE:(r+1)*TILE, c*TILE:(c+1)*TILE]
        s[:] = s * 0.5 + np.array([255, 0, 0]) * 0.5
    return Image.fromarray(out.astype(np.uint8))
