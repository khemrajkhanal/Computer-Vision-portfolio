import cv2
from pathlib import Path

frames = sorted(Path("frames").glob("*.jpg"))
output = Path("cropped_frames")
output.mkdir(exist_ok=True)

if not frames:
    raise RuntimeError("No JPG frames found")

image = cv2.imread(str(frames[0]))

x, y, w, h = cv2.selectROI("Select interpreter", image)
cv2.destroyAllWindows()

if w == 0 or h == 0:
    raise RuntimeError("Selection cancelled")

for file in frames:
    image = cv2.imread(str(file))
    if image is None:
        continue

    crop = image[y:y+h, x:x+w]
    cv2.imwrite(str(output / file.name), crop)

print("All frames cropped!")