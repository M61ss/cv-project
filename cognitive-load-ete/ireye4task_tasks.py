import os
import re

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Normalize, v2


def resize_with_padding(image, target_size):
    """Resize an image to the target shape without changing its aspect ratio."""
    target_h, target_w = target_size
    height, width = image.shape[:2]
    scale = min(target_w / width, target_h / height)
    resized_w = round(width * scale)
    resized_h = round(height * scale)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)

    top = (target_h - resized_h) // 2
    bottom = target_h - resized_h - top
    left = (target_w - resized_w) // 2
    right = target_w - resized_w - left
    return cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=int(image.mean()),
    )


class IREye4TaskTaskDataset(Dataset):
    """Load each contiguous task segment as a bag of fixed-length video windows."""

    task_actions = {
        "cogL": {"Task"}, "cogH": {"Task"},
        "perL": {"Task"}, "perH": {"Task"},
        "phyL": {"Task"}, "phyH": {"Task"},
        "comL": {"lisnH", "spkL"}, "comH": {"spkH", "lisnL"},
    }
    load_map = {
        "cogL": 0, "perL": 0, "phyL": 0, "comL": 0,
        "cogH": 1, "perH": 1, "phyH": 1, "comH": 1,
    }
    frame_rate = 60.0
    frame_name_pattern = re.compile(r"frame_(\d+)\.jpg$")

    def __init__(
        self,
        dataset_dir,
        subject_ids=None,
        num_frames=16,
        frame_stride=1,
        clip_stride=16,
        target_size=(224, 224),
        only_cognitive=False,
        rgb_format=True,
        normalization_mean=None,
        normalization_std=None,
        transform=None,
    ):
        self.dataset_dir = dataset_dir
        self.subject_ids = (
            {str(subject) for subject in subject_ids}
            if subject_ids is not None
            else None
        )
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.clip_stride = clip_stride
        self.target_size = target_size
        self.only_cognitive = only_cognitive
        self.rgb_format = rgb_format
        if (normalization_mean is None) != (normalization_std is None):
            raise ValueError("normalization_mean and normalization_std must be provided together")
        if normalization_mean is None:
            if self.rgb_format:
                normalization_mean = (0.485, 0.456, 0.406)
                normalization_std = (0.229, 0.224, 0.225)
            else:
                normalization_mean = (0.485,)
                normalization_std = (0.229,)
        expected_channels = 3 if self.rgb_format else 1
        if len(normalization_mean) != expected_channels or len(normalization_std) != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} normalization values for each of mean and std"
            )
        if any(value <= 0 for value in normalization_std):
            raise ValueError("normalization_std values must be positive")
        self.normalization_mean = tuple(normalization_mean)
        self.normalization_std = tuple(normalization_std)
        self.transform = transform
        self.samples = []

        if self.num_frames <= 0 or self.frame_stride <= 0 or self.clip_stride <= 0:
            raise ValueError("num_frames, frame_stride, and clip_stride must be positive")
        if not os.path.isdir(self.dataset_dir):
            raise FileNotFoundError(f"Dataset directory does not exist: {self.dataset_dir}")

        self._index_dataset()

    def _get_frame_directory(self, subject_id):
        for eye in ("eye0", "eye1"):
            frame_dir = os.path.join(self.dataset_dir, f"{eye}_sub{subject_id}")
            if os.path.isdir(frame_dir):
                return frame_dir
        return None

    def _get_frame_count(self, frame_dir):
        frame_count = 0
        max_index = -1
        for filename in os.listdir(frame_dir):
            match = self.frame_name_pattern.fullmatch(filename)
            if match:
                frame_count += 1
                max_index = max(max_index, int(match.group(1)))

        if frame_count == 0:
            raise ValueError(f"No frame_*.jpg images found in {frame_dir}")
        if frame_count != max_index + 1:
            raise ValueError(
                f"Frame files in {frame_dir} are not a continuous sequence from frame 0"
            )
        return frame_count

    def _index_dataset(self):
        for filename in sorted(os.listdir(self.dataset_dir)):
            if not filename.startswith("tasks_sub") or not filename.endswith(".csv"):
                continue

            subject_id = filename.removeprefix("tasks_sub").removesuffix(".csv")
            if self.subject_ids is not None and subject_id not in self.subject_ids:
                continue

            frame_dir = self._get_frame_directory(subject_id)
            if frame_dir is None:
                continue

            eye_name = os.path.basename(frame_dir).split("_")[0]
            annotation_path = os.path.join(
                self.dataset_dir, f"{eye_name}_sub{subject_id}.txt"
            )
            if not os.path.isfile(annotation_path):
                raise FileNotFoundError(f"Missing frame timestamps: {annotation_path}")

            csv_path = os.path.join(self.dataset_dir, filename)
            task_df = pd.read_csv(csv_path)
            if task_df.shape[1] < 2:
                raise ValueError(f"Expected task block and action columns in {csv_path}")

            timestamps = pd.read_csv(
                annotation_path,
                sep=r"\s+",
                header=None,
                skiprows=1,
                usecols=[0],
                engine="python",
            ).iloc[:, 0].to_numpy(dtype=np.float64)
            if len(timestamps) != len(task_df):
                raise ValueError(
                    f"Task rows ({len(task_df)}) do not match timestamp rows "
                    f"({len(timestamps)}) for subject {subject_id}"
                )
            if not np.isfinite(timestamps).all():
                raise ValueError(f"Non-finite frame timestamp in {annotation_path}")

            frame_indices = np.rint(timestamps * self.frame_rate).astype(np.int64)
            if (
                (frame_indices < 0).any()
                or (np.abs(timestamps * self.frame_rate - frame_indices) > 0.1).any()
            ):
                raise ValueError(
                    f"Frame timestamps do not map to frame indices in {annotation_path}"
                )

            frame_count = self._get_frame_count(frame_dir)
            if (frame_indices >= frame_count).any():
                raise ValueError(
                    f"Timestamp references a missing frame in {frame_dir} "
                    f"(frame count: {frame_count})"
                )

            current_segment = []
            current_block = None
            for frame_idx, row in zip(
                frame_indices,
                task_df.itertuples(index=False, name=None),
            ):
                task_block = str(row[0]).strip()
                action = str(row[1]).strip()
                label = self.load_map.get(task_block)
                is_task_action = action in self.task_actions.get(task_block, set())
                if self.only_cognitive and not task_block.startswith("cog"):
                    is_task_action = False

                is_contiguous = not current_segment or frame_idx == current_segment[-1] + 1
                if (
                    label is None
                    or not is_task_action
                    or not is_contiguous
                    or task_block != current_block
                ):
                    self._add_task_segment(
                        frame_dir, subject_id, current_block, current_segment
                    )
                    current_segment = []
                    current_block = None

                if label is not None and is_task_action:
                    if not current_segment:
                        current_block = task_block
                    current_segment.append(int(frame_idx))

            self._add_task_segment(frame_dir, subject_id, current_block, current_segment)

    def _add_task_segment(self, frame_dir, subject_id, task_block, frame_indices):
        if not frame_indices or task_block is None:
            return

        required_span = (self.num_frames - 1) * self.frame_stride + 1
        if len(frame_indices) < required_span:
            return

        window_starts = [
            frame_indices[start_pos]
            for start_pos in range(
                0,
                len(frame_indices) - required_span + 1,
                self.clip_stride,
            )
        ]
        if not window_starts:
            return

        self.samples.append({
            "frame_dir": frame_dir,
            "subject_id": subject_id,
            "task_block": task_block,
            "label": self.load_map[task_block],
            "window_starts": window_starts,
        })

    def __len__(self):
        return len(self.samples)

    def _load_window(self, frame_dir, start_frame):
        frames = []
        for offset in range(self.num_frames):
            frame_idx = start_frame + offset * self.frame_stride
            frame_path = os.path.join(frame_dir, f"frame_{frame_idx:06d}.jpg")
            gray = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise OSError(f"Could not read frame: {frame_path}")
            if self.target_size:
                gray = resize_with_padding(gray, self.target_size)
            frames.append(gray)

        video_tensor = torch.from_numpy(np.stack(frames)).to(torch.float32).unsqueeze(1) / 255.0
        if self.rgb_format:
            video_tensor = video_tensor.repeat(1, 3, 1, 1)

        if self.transform:
            video_tensor = self.transform(video_tensor)

        normalize = Normalize(
            mean=self.normalization_mean,
            std=self.normalization_std,
        )
        return normalize(video_tensor).permute(1, 0, 2, 3)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        windows = torch.stack([
            self._load_window(sample["frame_dir"], start_frame)
            for start_frame in sample["window_starts"]
        ])
        return {
            "windows": windows,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "subject_id": sample["subject_id"],
            "task_block": sample["task_block"],
        }


def collate_task_bags(batch):
    """Batch variable-length task bags without padding their window dimension."""
    return {
        "windows": [sample["windows"] for sample in batch],
        "labels": torch.stack([sample["label"] for sample in batch]),
        "subject_ids": [sample["subject_id"] for sample in batch],
        "task_blocks": [sample["task_block"] for sample in batch],
    }


def get_subject_splits():
    """Return subject-level train, validation, and test splits."""
    train_subjects = [1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 17]
    val_subjects = [10, 14, 16]
    test_subjects = [11, 18, 19]
    return train_subjects, val_subjects, test_subjects


def build_datasets(
    dataset_dir,
    num_frames=32,
    frame_stride=4,
    clip_stride=64,
    only_cognitive=False,
    rgb_format=True,
    normalization_mean=None,
    normalization_std=None,
    subject_splits=None,
):
    """Build subject-disjoint train, validation, and test task-bag datasets."""
    if subject_splits is None:
        subject_splits = get_subject_splits()
    if len(subject_splits) != 3:
        raise ValueError("subject_splits must contain train, validation, and test subjects")

    train_subjects, val_subjects, test_subjects = subject_splits
    subject_sets = [
        {str(subject) for subject in subjects}
        for subjects in (train_subjects, val_subjects, test_subjects)
    ]
    if (
        subject_sets[0] & subject_sets[1]
        or subject_sets[0] & subject_sets[2]
        or subject_sets[1] & subject_sets[2]
    ):
        raise ValueError("Train, validation, and test subjects must be disjoint")

    train_transform = v2.Compose([
        v2.RandomResizedCrop(
            size=(224, 224),
            scale=(0.85, 1.0),
            ratio=(1.0, 1.0),
            antialias=True,
        ),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
    ])
    eval_transform = v2.Compose([
        v2.Resize((224, 224), antialias=True),
    ])

    common_args = {
        "dataset_dir": dataset_dir,
        "num_frames": num_frames,
        "frame_stride": frame_stride,
        "clip_stride": clip_stride,
        "only_cognitive": only_cognitive,
        "rgb_format": rgb_format,
        "normalization_mean": normalization_mean,
        "normalization_std": normalization_std,
    }
    train_dataset = IREye4TaskTaskDataset(
        **common_args,
        subject_ids=train_subjects,
        transform=train_transform,
    )
    val_dataset = IREye4TaskTaskDataset(
        **common_args,
        subject_ids=val_subjects,
        transform=eval_transform,
    )
    test_dataset = IREye4TaskTaskDataset(
        **common_args,
        subject_ids=test_subjects,
        transform=eval_transform,
    )
    return train_dataset, val_dataset, test_dataset