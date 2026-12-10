"""DeepCAD 2021 interlaced noisy-frame self-supervision, on the fixed split.

Paper backbone and combined loss; 32x64x64 input from 64 consecutive frames.
Shared training-input p99.9 normalization, AMP, patch sampling and validation
selection are experimental adaptations, not an exact replay of all paper settings.
Training and selection never open clean TIFFs. Clean-reference diagnostics are
performed only AFTER training by a separate evaluator.
"""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import inspect as pyinspect
import json
import random
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from deepcad_paper_backbone import DeepCADPaper3D
from prepare_supervised_mixed import fingerprint, stable_hash
from fixed_split_plan import split_for, noise_group


def model_content_hash(state):
    """Stable across reserialization of identical model tensors."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


class VideoReader:
    def __init__(self, path):
        self.mapped = None
        self.tif = None
        try:
            self.mapped = tifffile.memmap(path, mode="r")
        except (ValueError, OSError):
            self.tif = tifffile.TiffFile(path)

    def patch(self, coordinate, shape):
        t, y, x = coordinate
        dt, dy, dx = shape
        if self.mapped is not None:
            result = np.asarray(self.mapped[t:t+dt, y:y+dy, x:x+dx]).copy()
        else:
            result = np.stack([self.tif.pages[i].asarray()[y:y+dy, x:x+dx]
                               for i in range(t, t+dt)])
        if result.shape != tuple(shape) or result.dtype != np.uint16:
            raise ValueError("Unexpected TIFF patch shape/dtype")
        return result

    def close(self):
        if self.tif is not None:
            self.tif.close()
        if self.mapped is not None:
            self.mapped._mmap.close()


class SelfSupervisedVideoPatches(Dataset):
    """Read ONLY noisy data: 2T consecutive frames -> two T-frame stacks.

    Matches the authors' init_s:end_s:2 / init_s+1:end_s:2 pairing.
    No clean TIFF is opened, including during validation/model selection.
    """
    def __init__(self, manifest, split, shape, patches_per_video, cache_videos=2):
        self.records = [r for r in manifest["videos"] if r["split"] == split]
        self.split = split
        self.shape = tuple(shape)
        self.raw_shape = (2*self.shape[0], *self.shape[1:])
        self.patches_per_video = patches_per_video
        self.scale = float(manifest["normalization"]["scale"])
        self.seed = int(manifest["seed"])
        self.epoch = 0
        self.cache_limit = cache_videos
        self.cache = OrderedDict()
        if not self.records or patches_per_video < 1:
            raise ValueError("Empty split/invalid patch count")
        if any(any(a < b for a, b in zip(row["shape"], self.raw_shape)) for row in self.records):
            raise ValueError("Each noisy source must contain at least 2*T consecutive frames")

    def __len__(self):
        return len(self.records)*self.patches_per_video

    def reader(self, row):
        number = row["video"]
        value = self.cache.pop(number) if number in self.cache else VideoReader(row["noisy"]["path"])
        self.cache[number] = value
        while len(self.cache) > self.cache_limit:
            _, old = self.cache.popitem(last=False)
            old.close()
        return value

    def close(self):
        for value in self.cache.values():
            value.close()
        self.cache.clear()

    def __getitem__(self, index):
        row = self.records[index//self.patches_per_video]
        slot = index % self.patches_per_video
        train = self.split == "train"
        rng = np.random.default_rng(np.random.SeedSequence(
            [self.seed, {"train":1, "validation":2, "test":3}[self.split],
             row["video"], slot, self.epoch if train else 0]))
        maximum = np.array(row["shape"])-np.array(self.raw_shape)
        coordinate = [int(rng.integers(int(m)+1)) for m in maximum]
        if not train:
            coordinate[0] = int(round(maximum[0]*slot/max(1,self.patches_per_video-1)))
        raw = self.reader(row).patch(coordinate, self.raw_shape).astype(np.float32)/self.scale
        x, y = raw[0::2], raw[1::2]
        if train:
            for axis in (1,2):
                if rng.random() < .5:
                    x,y = np.flip(x,axis), np.flip(y,axis)
            if self.shape[1] == self.shape[2]:
                k = int(rng.integers(4))
                x,y = np.rot90(x,k,(1,2)), np.rot90(y,k,(1,2))
        return (torch.from_numpy(np.ascontiguousarray(x[None])),
                torch.from_numpy(np.ascontiguousarray(y[None])),row["video"],row["group"])


def amp_context(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def make_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def objective(prediction, target, loss):
    l1 = F.l1_loss(prediction, target)
    if loss == "l1":
        return l1
    if loss == "l1_mse":
        return .5*(l1+F.mse_loss(prediction, target))
    raise ValueError("Unknown loss")


def train_epoch(model, loader, optimizer, scaler, device, amp, loss):
    model.train()
    total, count = 0., 0
    l1_total, mse_total = 0., 0.
    for step, (x, y, _, _) in enumerate(loader, 1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(amp):
            prediction = model(x)
            l1_value = F.l1_loss(prediction, y)
            mse_value = F.mse_loss(prediction, y)
            value = l1_value if loss == "l1" else .5*(l1_value+mse_value)
        if not torch.isfinite(value):
            raise RuntimeError("Nonfinite training loss")
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
        # GradScaler handles overflow by skipping the optimizer step and reducing
        # its scale. In full precision, nonfinite gradients are an error.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not amp)
        scaler.step(optimizer)
        scaler.update()
        total += value.item()*len(x)
        l1_total += l1_value.item()*len(x)
        mse_total += mse_value.item()*len(x)
        count += len(x)
        if step == 1 or step % 100 == 0:
            print(f"  batch {step}/{len(loader)} | train loss={total/count:.6f}", flush=True)
    if not count:
        raise ValueError("Empty training loader")
    model.last_training_components = dict(train_l1=l1_total/count, train_mse=mse_total/count)
    return total/count


def snr(signal, error):
    return float(10*np.log10(signal/error)) if signal > 0 and error > 0 else None


@torch.no_grad()
def validate(model, loader, device, amp, loss):
    model.eval()
    totals, count, by_video = 0., 0, {}
    for x, y, ids, groups in loader:
        x, y = x.to(device), y.to(device)
        with amp_context(amp):
            prediction = model(x)
            value = objective(prediction, y, loss)
        if not torch.isfinite(prediction).all() or not torch.isfinite(value):
            raise RuntimeError("Nonfinite validation output/loss")
        totals += value.item()*len(x)
        count += len(x)
        target, output, inputs = y.double(), prediction.double(), x.double()
        axes = (1, 2, 3, 4)
        measurements = torch.stack([
            (target*target).sum(axes), ((inputs-target)**2).sum(axes),
            ((output-target)**2).sum(axes), (output-target).abs().sum(axes)
        ], dim=1).cpu().numpy()
        for i, number in enumerate(ids.tolist()):
            row = by_video.setdefault(number, dict(video=number, group=int(groups[i]),
                                                   patches=0, pixels=0,
                                                   signal=0., input_error=0., output_error=0., absolute_error=0.))
            row["patches"] += 1
            row["pixels"] += int(y[i].numel())
            for key, measured in zip(("signal", "input_error", "output_error", "absolute_error"),
                                     measurements[i]):
                row[key] += float(measured)
    if not count:
        raise ValueError("Empty validation loader")
    videos = []
    for number, row in sorted(by_video.items()):
        videos.append(dict(video=number, group=row["group"], patches=row["patches"],
                           pixels=row["pixels"], mae_normalized=row["absolute_error"]/row["pixels"],
                           mse_normalized=row["output_error"]/row["pixels"],
                           input_snr_db=snr(row["signal"], row["input_error"]),
                           output_snr_db=snr(row["signal"], row["output_error"])))
    for row in videos:
        row.pop("input_snr_db", None)
        row.pop("output_snr_db", None)
    summary = {}
    total_pixels = sum(r["pixels"] for r in videos)
    summary["val_l1"] = sum(r["mae_normalized"]*r["pixels"] for r in videos)/total_pixels
    summary["val_mse"] = sum(r["mse_normalized"]*r["pixels"] for r in videos)/total_pixels
    for group in range(1, 5):
        rows = [r for r in videos if r["group"] == group]
        if not rows:
            continue
        summary[f"g{group}_val_l1"] = float(np.mean([r["mae_normalized"] for r in rows]))
        summary[f"g{group}_val_mse"] = float(np.mean([r["mse_normalized"] for r in rows]))
        summary[f"g{group}_val_loss"] = (summary[f"g{group}_val_l1"] if loss == "l1" else
                                          .5*(summary[f"g{group}_val_l1"]+summary[f"g{group}_val_mse"]))
    return totals/count, summary, videos


def atomic_json(path, data):
    temporary = path.with_name(path.name+".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def atomic_torch(path, data):
    temporary = path.with_name(path.name+".partial")
    torch.save(data, temporary)
    temporary.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    temporary = path.with_name(path.name+".partial")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_curves(path, history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; CSV history is still saved", flush=True)
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = [r["epoch"] for r in history]
    for key, label in (("train_loss", "Training"), ("validation_loss", "Validation")):
        ax.plot(epochs, [r[key] for r in history], marker="o", label=label)
    ax.set(xlabel="Epoch", ylabel="Normalized loss (0.5 L1 + 0.5 MSE)", title="DeepCAD self-supervised training (noisy targets)")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def load_own_checkpoint(path):
    # Only resume our own checkpoint; it contains Python/NumPy RNG state.
    options = dict(map_location="cpu")
    if "weights_only" in pyinspect.signature(torch.load).parameters:
        options["weights_only"] = False
    return torch.load(path, **options)


def checked_manifest(path):
    manifest = json.loads(path.read_text())
    expected = manifest.pop("manifest_hash")
    if stable_hash(manifest) != expected:
        raise ValueError("Manifest was edited or corrupted")
    manifest["manifest_hash"] = expected
    ids = [r["video"] for r in manifest["videos"]]
    if sorted(ids) != list(range(1, 301)) or not manifest["has_test_set"]:
        raise ValueError("Expected 300 videos with a reserved test split")
    for split in ("train", "validation", "test"):
        if sum(r["split"] == split for r in manifest["videos"]) != 100:
            raise ValueError("Expected exactly 100 videos per split")
    for row in manifest["videos"]:
        if row["split"] != split_for(row["video"]):
            raise ValueError("Split must be IDs 1-100 / 101-200 / 201-300")
        if row["group"] != noise_group(row["video"], manifest["noise_layout"]):
            raise ValueError("Noise group differs from the declared layout")
        for key in ("noisy",):
            if fingerprint(row[key]["path"]) != row[key]:
                raise ValueError(f"Data changed after preparing manifest: {row[key]['path']}")
    return manifest


@contextmanager
def training_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output/".training.lock").open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another training process is using this output directory")
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("../experiment_fixed_split_v1/training/data_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("training/run_01"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patch", type=int, nargs=3, default=[32, 64, 64], metavar=("T", "H", "W"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--train-patches-per-video", type=int, default=8)
    parser.add_argument("--val-patches-per-video", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--loss", choices=["l1_mse"], default="l1_mse")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if (min(args.patch) < 8 or min(args.epochs, args.batch_size, args.train_patches_per_video,
                                  args.val_patches_per_video) < 1 or args.workers < 0
            or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Invalid patch, count, or learning rate")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: use a GPU allocation with a CUDA-enabled PyTorch environment")
    manifest = checked_manifest(args.manifest)
    seed = manifest["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = DeepCADPaper3D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.5, .9))
    scaler = make_scaler(amp)
    train_data = SelfSupervisedVideoPatches(manifest, "train", args.patch, args.train_patches_per_video)
    val_data = SelfSupervisedVideoPatches(manifest, "validation", args.patch, args.val_patches_per_video)
    validation_loader = DataLoader(val_data, batch_size=args.batch_size, num_workers=args.workers)
    code_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ("train_selfsupervised.py", "deepcad_paper_backbone.py")}
    config = dict(training_method="DeepCAD self-supervised interlaced noisy-frame pairs",
                  target="odd-offset noisy frames, never clean frames",
                  raw_patch=[2*args.patch[0], *args.patch[1:]],
                  validation_selection="minimum noisy-pair validation loss; no clean reference",
                  adaptations="32-frame input, shared noisy-training p99.9 scale without per-video min subtraction, random paired spatial augmentation, AMP, 20 epochs",
                  format_version=1, architecture="DeepCAD 2021 paper 3D U-Net; clg, 64/128/256/512",
                  backbone_reference="fe05b7dc130393cae98710325001ea437e71b725",
                  code_hashes=code_hashes, manifest_hash=manifest["manifest_hash"],
                  seed=seed, patch=args.patch, batch_size=args.batch_size,
                  train_patches_per_video=args.train_patches_per_video,
                  val_patches_per_video=args.val_patches_per_video, lr=args.lr,
                  adam_betas=[.5, .9], gradient_clip_norm=1., loss=args.loss, amp=amp,
                  loss_definition="0.5 * mean(abs(pred-target)) + 0.5 * mean((pred-target)^2)" if args.loss=="l1_mse" else "mean(abs(pred-target))",
                  normalization=manifest["normalization"], train_videos=100,
                  validation_videos=100, test_videos=100, has_test_set=True,
                  train_video_ids=[1, 100], validation_video_ids=[101, 200],
                  test_video_ids=[201, 300], noise_layout=manifest["noise_layout"],
                  validation_metric_scope="fixed interlaced NOISY pairs; not clean-reference denoising error",
                  parameters=sum(p.numel() for p in model.parameters()), torch_version=str(torch.__version__))
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", flush=True)
    print(f"One SELF-SUPERVISED model: noisy videos 1-100 training / 101-200 validation; 201-300 unused by trainer.", flush=True)
    print(f"Patch T,H,W={args.patch}; parameters={config['parameters']:,}; AMP={amp}", flush=True)
    print(f"Per epoch: {len(train_data)} training patches; {len(val_data)} fixed validation patches.", flush=True)
    if args.smoke_test:
        # A diagnostic optimizer step, followed by one held-out patch per group.
        loader = DataLoader(torch.utils.data.Subset(train_data, [0]), batch_size=1)
        loss = train_epoch(model, loader, optimizer, scaler, device, amp, args.loss)
        val_groups = sorted({r["group"] for r in val_data.records})
        selected = [next(i*val_data.patches_per_video for i, r in enumerate(val_data.records)
                         if r["group"] == group) for group in val_groups]
        val_loss, summary, videos = validate(model, DataLoader(torch.utils.data.Subset(val_data, selected),
                                                             batch_size=1), device, amp, args.loss)
        report = dict(config=config, diagnostic_only=True, training_loss=loss,
                      validation_loss=val_loss, groups=summary,
                      peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if amp or device.type == "cuda" else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output.parent/"smoke_report.json", report)
        print("SMOKE CHECK PASSED. Full training has not started.", flush=True)
        print("Peak GPU allocated GiB:", report["peak_gpu_allocated_gib"], flush=True)
        train_data.close()
        val_data.close()
        return
    with training_lock(args.output):
        configuration = args.output/"config.json"
        latest = args.output/"last_checkpoint.pt"
        epoch_models = args.output/"epoch_models"
        epoch_models.mkdir(exist_ok=True)
        if configuration.exists():
            if not args.resume:
                raise ValueError("Run already exists; use --resume or a new output directory")
            if json.loads(configuration.read_text()) != config:
                raise ValueError("Resume configuration/source/data differs; restore the original configuration or use a new run")
        else:
            if latest.exists():
                raise ValueError("Checkpoint exists without its run configuration")
            atomic_json(configuration, config)
            atomic_json(args.output/"data_manifest.json", manifest)
        history, last_epoch, best, best_epoch, elapsed_before = [], 0, float("inf"), 0, 0.
        if latest.exists():
            checkpoint = load_own_checkpoint(latest)
            if checkpoint["config"] != config:
                raise ValueError("Checkpoint configuration mismatch")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            restore_rng(checkpoint["rng"])
            history = checkpoint["history"]
            last_epoch, best, best_epoch = checkpoint["epoch"], checkpoint["best"], checkpoint["best_epoch"]
            elapsed_before = checkpoint["elapsed_seconds"]
            save_csv(args.output/"training_history.csv", history)
            if checkpoint.get("validation_videos"):
                save_csv(args.output/"validation_per_video.csv", checkpoint["validation_videos"])
            if last_epoch > 0 and not (epoch_models/f"epoch_{last_epoch:03d}.pt").exists():
                atomic_torch(epoch_models/f"epoch_{last_epoch:03d}.pt", dict(
                    model=checkpoint["model"], epoch=last_epoch,
                    validation_loss=history[-1]["validation_loss"], config=config))
            if best_epoch == last_epoch and last_epoch > 0:
                atomic_torch(args.output/"best_model.pt", dict(model=checkpoint["model"], epoch=last_epoch,
                                                             validation_loss=best, config=config))
            print(f"Resuming after completed epoch {last_epoch}; best epoch={best_epoch}", flush=True)
        started = time.time()

        def snapshot(epoch, validation_videos):
            return dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scaler=scaler.state_dict(), rng=rng_state(), history=history,
                        best=best, best_epoch=best_epoch, config=config,
                        validation_videos=validation_videos,
                        elapsed_seconds=elapsed_before+time.time()-started)

        if not latest.exists():
            atomic_torch(latest, snapshot(0, []))
        try:
            for epoch in range(last_epoch+1, args.epochs+1):
                train_data.epoch = epoch
                generator = torch.Generator().manual_seed(seed+epoch)
                loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                                    num_workers=args.workers, generator=generator)
                print(f"Epoch {epoch}/{args.epochs}", flush=True)
                train_loss = train_epoch(model, loader, optimizer, scaler, device, amp, args.loss)
                val_loss, summary, videos = validate(model, validation_loader, device, amp, args.loss)
                improved = val_loss < best
                if improved:
                    best, best_epoch = val_loss, epoch
                row = dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                           best_epoch=best_epoch, elapsed_seconds=elapsed_before+time.time()-started,
                           **model.last_training_components,
                           **summary)
                history.append(row)
                # Save THIS epoch's inference weights, not only the best/last.
                atomic_torch(epoch_models/f"epoch_{epoch:03d}.pt", dict(
                    model=model.state_dict(), epoch=epoch,
                    validation_loss=val_loss, config=config))
                # Commit the resumable epoch before updating derived artifacts.
                atomic_torch(latest, snapshot(epoch, videos))
                if improved:
                    atomic_torch(args.output/"best_model.pt", dict(model=model.state_dict(), epoch=epoch,
                                                                 validation_loss=best, config=config))
                save_csv(args.output/"training_history.csv", history)
                save_csv(args.output/"validation_per_video.csv", videos)
                save_curves(args.output/"loss_curves.png", history)
                print(f"Epoch {epoch}: train={train_loss:.6f}, validation={val_loss:.6f}, "
                      f"best epoch={best_epoch}", flush=True)
                for group in sorted({r["group"] for r in val_data.records}):
                    print(f"  group {group}: validation loss={summary[f'g{group}_val_loss']:.6f} "
                          f"(L1={summary[f'g{group}_val_l1']:.6f}, MSE={summary[f'g{group}_val_mse']:.6f})", flush=True)
        except KeyboardInterrupt:
            print("Interrupted. --resume restarts from the last completed epoch; files are preserved.", flush=True)
            raise
        finally:
            train_data.close()
            val_data.close()
        best_checkpoint = load_own_checkpoint(args.output/"best_model.pt")
        if best_checkpoint["epoch"] != best_epoch or best_checkpoint["config"] != config:
            raise ValueError("Best checkpoint does not match the completed run")
        archive = []
        for number in range(1, args.epochs+1):
            path = epoch_models/f"epoch_{number:03d}.pt"
            saved = load_own_checkpoint(path)
            if saved["epoch"] != number or saved["config"] != config:
                raise ValueError(f"Epoch checkpoint mismatch: {path}")
            archive.append(dict(epoch=number, filename=path.name,
                                model_content_sha256=model_content_hash(saved["model"])))
            del saved
        atomic_json(args.output/"training_complete.json", dict(
            completed_epochs=history[-1]["epoch"], requested_epochs=args.epochs,
            manifest_hash=manifest["manifest_hash"], best_epoch=best_epoch,
            best_validation_loss=best,
            model_content_sha256=model_content_hash(best_checkpoint["model"]),
            epoch_models=archive,
            selection="minimum interlaced noisy-pair validation loss; clean/test data not used by trainer"))
        print(f"TRAINING COMPLETE. Best validation loss={best:.6f} at epoch {best_epoch}. No test evaluation performed by trainer.", flush=True)
        print("Results:", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
