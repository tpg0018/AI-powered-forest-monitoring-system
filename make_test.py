from PIL import Image, ImageOps

before = ImageOps.mirror(Image.open("artifacts/demo_before.png").convert("RGB"))
source = Image.open("artifacts/demo_after.png").convert("RGB")
after = before.copy()

def box(col, row):
    return (col * 64, row * 64, (col + 1) * 64, (row + 1) * 64)

# copy 4 cropland squares into new places
for old, new in zip([(1, 1), (2, 1), (3, 2), (3, 3)], [(0, 4), (1, 4), (4, 1), (4, 2)]):
    after.paste(source.crop(box(*old)), box(*new)[:2])

before.save("test_before.png")
after.save("test_after.png")
print("Made test_before.png and test_after.png")
