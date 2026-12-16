import itertools
import sys
import copy
import pickle
from pathlib import Path

import numpy as np
import torch

SUBJECTS = [f"{i:03d}" for i in range(1, 33)]
TAKES = [f"s{i:02d}" for i in range(1, 11)]
CAMERAS = ["c1", "c2", "c3", "c4"]
CONDITIONS = {"Normal": ["s02", "s03", "s04"], "Bag": ["s09", "s10"], "Clothes": ["s05", "s06", "s07", "s08"]}
TEST_FOLDS = [
    ["028", "009", "016", "025", "005", "031", "029", "018"],
    ["008", "001", "019", "007", "014", "004", "026", "010"],
    ["024", "023", "027", "006", "021", "022", "002", "011"],
    ["020", "012", "013", "017", "015", "032", "030", "003"],
]
SEEDS = [1, 2, 3]
STEPS = int(sys.argv[1])
CAMERA_COUNTS = [1, 2, 3]
METHODS = ["Matched single view", "3-camera equal averaging", "3-camera learned weights",
           "3-camera quality-adaptive weights", "3-camera distance averaging"]
device = "cuda" if torch.cuda.is_available() else "cpu"


# 1. Put every embedding into a table: x[subject, take, camera]
data = np.load("multiview/features/embeddings_GPJATK_all.npz")
x = torch.zeros(32, 10, 4, 256, 19)
valid = torch.zeros(32, 10, dtype=torch.bool)
for feature, subject, take, camera in zip(data["feature"], data["label"], data["seq_type"], data["view"]):
    i = SUBJECTS.index(subject)
    j = TAKES.index(take)
    k = CAMERAS.index(camera)
    x[i, j, k] = torch.from_numpy(feature)
    valid[i, j] = True
x = x.to(device)


# 2. Quality of each video = average keypoint confidence from YOLO
pose_dir = Path.home() / "GPJATK" / "pose"
q = torch.zeros(32, 10, 4)
for i in range(32):
    for j in range(10):
        if not valid[i, j]:
            continue
        for k in range(4):
            path = pose_dir / SUBJECTS[i] / TAKES[j] / CAMERAS[k] / (CAMERAS[k] + ".pkl")
            with open(path, "rb") as f:
                pose = pickle.load(f)
            q[i, j, k] = float(pose[:, :, 2].mean())
q = q.to(device)


def distance(a, b):
    a = a.permute(2, 0, 1)
    b = b.permute(2, 0, 1)
    d = torch.cdist(a, b)
    return d.mean(0)


def queries(subjects, views, qn):
    feats = []
    quality = []
    labels = []
    takes = []
    for n, i in enumerate(subjects):
        for j in range(1, 10):
            if valid[i, j]:
                feats.append(x[i, j, views])
                quality.append(qn[i, j, views])
                labels.append(n)
                takes.append(TAKES[j])
    feats = torch.stack(feats)
    quality = torch.stack(quality)
    labels = torch.tensor(labels, device=device)
    return feats, quality, labels, takes


class Fusion(torch.nn.Module):
    def __init__(self, use_quality):
        super().__init__()
        self.camera = torch.nn.Parameter(torch.zeros(4))
        self.slope = torch.nn.Parameter(torch.zeros(1))
        self.use_quality = use_quality

    def forward(self, feats, views, quality):
        score = self.camera[views].expand(quality.shape)
        if self.use_quality:
            score = score + self.slope * quality
        w = score.softmax(1)
        fused = (w[:, :, None, None] * feats).sum(1)
        return fused


def accuracy(model, subjects, qn):
    hits = []
    with torch.no_grad():
        for g in range(4):
            views = [v for v in range(4) if v != g]
            gallery = x[subjects, 0, g]
            feats, quality, labels, _ = queries(subjects, views, qn)
            d = distance(model(feats, views, quality), gallery)
            hits.append((d.argmin(1) == labels).float().mean())
    return torch.stack(hits).mean().item()


def train(fit, use_quality, seed, qn):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(fit).tolist()
    val = order[:6]
    fit = order[6:]

    batches = {}
    for g in range(4):
        views = [v for v in range(4) if v != g]
        batches[g] = queries(fit, views, qn)

    model = Fusion(use_quality).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_acc = accuracy(model, val, qn)
    best_state = copy.deepcopy(model.state_dict())

    for step in range(1, STEPS + 1):
        g = int(rng.integers(4))
        views = [v for v in range(4) if v != g]
        feats, quality, labels, _ = batches[g]
        d = distance(model(feats, views, quality), x[fit, 0, g])
        loss = torch.nn.functional.cross_entropy(-d, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            acc = accuracy(model, val, qn)
            if acc > best_acc:
                best_acc = acc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


# 3. Four folds: learn weights on 24 people (18 train + 6 validation), test on the other 8
correct = {k: {m: {c: [] for c in CONDITIONS} for m in METHODS} for k in CAMERA_COUNTS}
for test_names in TEST_FOLDS:
    test = [SUBJECTS.index(s) for s in test_names]
    fit = [i for i in range(32) if i not in test]

    fit_q = q[fit][valid[fit]]
    qn = (q - fit_q.mean()) / fit_q.std()

    learned = [train(fit, False, s, qn) for s in SEEDS]
    adaptive = [train(fit, True, s, qn) for s in SEEDS]

    for g in range(4):
        others = [v for v in range(4) if v != g]
        gallery = x[:, 0, g]
        for k in CAMERA_COUNTS:
            for combo in itertools.combinations(others, k):
                views = list(combo)
                feats, quality, labels, takes = queries(test, views, qn)
                labels = torch.tensor(test, device=device)[labels]

                single_d = [distance(feats[:, n], gallery) for n in range(k)]
                single_hits = [(d.argmin(1) == labels).float() for d in single_d]

                hit = {}
                hit["Matched single view"] = torch.stack(single_hits).mean(0)
                hit["3-camera equal averaging"] = (distance(feats.mean(1), gallery).argmin(1) == labels).float()
                hit["3-camera distance averaging"] = (torch.stack(single_d).mean(0).argmin(1) == labels).float()
                with torch.no_grad():
                    learned_hits = [(distance(m(feats, views, quality), gallery).argmin(1) == labels).float() for m in learned]
                    adaptive_hits = [(distance(m(feats, views, quality), gallery).argmin(1) == labels).float() for m in adaptive]
                hit["3-camera learned weights"] = torch.stack(learned_hits).mean(0)
                hit["3-camera quality-adaptive weights"] = torch.stack(adaptive_hits).mean(0)

                for m in METHODS:
                    for c, condition_takes in CONDITIONS.items():
                        mask = torch.tensor([t in condition_takes for t in takes], device=device)
                        correct[k][m][c].extend(hit[m][mask].tolist())


# 4. Results table (Rank-1 accuracy, %), one block per number of probe cameras
lines = ["Cameras,Method,Normal,Bag,Changed clothes"]
for k in CAMERA_COUNTS:
    for m in METHODS:
        normal = 100 * np.mean(correct[k][m]["Normal"])
        bag = 100 * np.mean(correct[k][m]["Bag"])
        clothes = 100 * np.mean(correct[k][m]["Clothes"])
        lines.append(f"{k},{m},{normal:.2f},{bag:.2f},{clothes:.2f}")

print("\n".join(lines))
Path("multiview/results").mkdir(parents=True, exist_ok=True)
Path("multiview/results/gpjatk_results_k123.csv").write_text("\n".join(lines) + "\n")