import sys
import pickle
from pathlib import Path

import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11x-pose.pt")

video_dir = Path.home() / "GPJATK" / "Sequences"
out_dir = Path.home() / "GPJATK" / "pose"

videos = sorted(video_dir.glob("p*s*/Images/*.avi"))
limit = int(sys.argv[1])
videos = videos[:limit]

for video in videos:
    seq = video.parent.parent.name
    person, take = seq[1:].split("s")
    camera = video.name.split("_")[0]

    frames = []
    results = model(str(video), stream=True, verbose=False)
    for r in results:
        if len(r.boxes) == 0:
            continue
        best = r.boxes.conf.argmax()
        xy = r.keypoints.xy[best].cpu().numpy()
        conf = r.keypoints.conf[best].cpu().numpy()
        frame = np.concatenate([xy, conf[:, None]], axis=1)
        frames.append(frame)

    pose = np.stack(frames).astype(np.float32)

    save_dir = out_dir / person.zfill(3) / ("s" + take.zfill(2)) / camera
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / (camera + ".pkl"), "wb") as f:
        pickle.dump(pose, f)

    print(video.name, seq, pose.shape)