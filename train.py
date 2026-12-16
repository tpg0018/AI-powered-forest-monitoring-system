import json, os, random, time, torch
from PIL import Image
from codecarbon import EmissionsTracker
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from core import CLASSES, FOREST, TILE, NORM, EVAL_TF, build

torch.manual_seed(42); random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
train_tf = transforms.Compose([transforms.Resize(128), transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), NORM])
full_train = datasets.EuroSAT("data", transform=train_tf, download=True)
full_eval = datasets.EuroSAT("data", transform=EVAL_TF)
idx = torch.randperm(len(full_train)).tolist()
a, b = int(0.7*len(idx)), int(0.85*len(idx))
loader = lambda ds, i, s=False: DataLoader(Subset(ds, i), 64, shuffle=s, num_workers=2)
tr, va, te = loader(full_train, idx[:a], True), loader(full_eval, idx[a:b]), loader(full_eval, idx[b:])

@torch.no_grad()
def evaluate(model, data):
    model.eval()
    cm = torch.zeros(10, 10, dtype=int)
    for x, y in data:
        for t, p in zip(y, model(x.to(device)).argmax(1).cpu()):
            cm[t, p] += 1
    return cm

os.makedirs("artifacts", exist_ok=True)
results = {}
for name in ["mobilenet", "resnet50"]:
    model = build(name, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tracker = EmissionsTracker(save_to_file=False, log_level="error")
    tracker.start(); start = time.time(); best = 0
    for epoch in range(5):
        model.train()
        for x, y in tr:
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
        cm = evaluate(model, va); acc = (cm.diag().sum() / cm.sum()).item()
        print(name, epoch + 1, round(acc, 4))
        if acc > best:
            best = acc; torch.save(model.state_dict(), f"artifacts/{name}.pt")
    kg = tracker.stop(); secs = time.time() - start
    model.load_state_dict(torch.load(f"artifacts/{name}.pt"))
    cm = evaluate(model, te)
    results[name] = {
        "test_accuracy": (cm.diag().sum() / cm.sum()).item(),
        "forest_precision": (cm[1, 1] / cm[:, 1].sum()).item(),
        "forest_recall": (cm[1, 1] / cm[1].sum()).item(),
        "params_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        "size_mb": os.path.getsize(f"artifacts/{name}.pt") / 1e6,
        "train_seconds": secs, "train_kg_co2": kg}
    json.dump(results, open("artifacts/metrics.json", "w"), indent=2)

# Simulated before/after scene built from unseen test tiles
raw = datasets.EuroSAT("data")
test = idx[b:]
forest = [i for i in test if raw.targets[i] == FOREST]
crop = [i for i in test if raw.targets[i] == 0]
before, after = Image.new("RGB", (6*TILE, 6*TILE)), Image.new("RGB", (6*TILE, 6*TILE))
for n, i in enumerate(random.sample(forest, 36)):
    pos = (n % 6 * TILE, n // 6 * TILE)
    before.paste(raw[i][0], pos)
    after.paste(raw[random.choice(crop)][0] if n in (7, 8, 13, 14, 15, 21) else raw[i][0], pos)
before.save("artifacts/demo_before.png"); after.save("artifacts/demo_after.png")
