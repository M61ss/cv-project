import os
import cv2
import torch
import pandas as pd
import numpy as np
from torchvision.transforms import Normalize
from torchvision.transforms import v2
from torch.utils.data import Dataset


def resize_with_padding(image, target_size):
    """Ridimensiona l'immagine mantenendo il rapporto d'aspetto."""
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


class IREye4TaskVideoDataset(Dataset):
    """
    Dataset PyTorch per caricare sequenze di frame IR (clip video) dal dataset IREye4Task.
    Pensato per modelli video 3D come Video Swin Transformer.
    
    - Input (x): Tensor video 4D con shape [C, T, H, W]
    - Target (y): Scalare torch.long (0 = Low Load, 1 = High Load)
    """
    task_actions = {
        'cogL': {'Task'}, 'cogH': {'Task'},
        'perL': {'Task'}, 'perH': {'Task'},
        'phyL': {'Task'}, 'phyH': {'Task'},
        'comL': {'lisnH', 'spkL'}, 'comH': {'spkH', 'lisnL'},
    }

    def __init__(
        self, 
        dataset_dir, 
        subject_ids=None, 
        num_frames=16, 
        frame_stride=1, 
        clip_stride=16, 
        target_size=(224, 224), 
        only_cognitive=False,
        rgb_format=False,
        transform=None
    ):
        """
        :param dataset_dir: Cartella contenente i file del dataset.
        :param subject_ids: Lista di ID soggetti (es. [1, 2, 3]). Se None, li carica tutti.
        :param num_frames: Numero di frame per sequenza (es. 16 o 32).
        :param frame_stride: Passo di campionamento tra frame (1 = frame consecutivi).
        :param clip_stride: Passo di scorrimento della finestra per estrarre clip sovrapposte o meno.
        :param target_size: Risoluzione spaziale (Altezza, Larghezza).
        :param only_cognitive: Se True, include solo le azioni del task cognitivo.
        :param rgb_format: Se True, duplica il canale IR su 3 canali [3, T, H, W] per backbone pre-addestrate su RGB.
        :param transform: Eventuali trasformazioni PyTorch.
        """
        self.dataset_dir = dataset_dir
        self.subject_ids = [str(s) for s in subject_ids] if subject_ids is not None else None
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.clip_stride = clip_stride
        self.target_size = target_size
        self.only_cognitive = only_cognitive
        self.rgb_format = rgb_format
        self.transform = transform
        self.samples = []  # Tupla: (video_path, start_frame_idx, load_level)

        self.load_map = {
            'cogL': 0, 'perL': 0, 'phyL': 0, 'comL': 0,
            'cogH': 1, 'perH': 1, 'phyH': 1, 'comH': 1
        }

        if self.num_frames <= 0 or self.frame_stride <= 0 or self.clip_stride <= 0:
            raise ValueError("num_frames, frame_stride, and clip_stride must be positive")

        self._index_dataset()

    def _index_dataset(self):
        for file in sorted(os.listdir(self.dataset_dir)):
            if file.startswith("tasks_sub") and file.endswith(".csv"):
                sub_id = file.replace("tasks_sub", "").replace(".csv", "")

                if self.subject_ids is not None and sub_id not in self.subject_ids:
                    continue

                csv_path = os.path.join(self.dataset_dir, file)
                video_path = None
                fps = 0.0
                video_frame_count = 0
                existing_videos = []
                for eye in ("eye0", "eye1"):
                    candidate = os.path.join(self.dataset_dir, f"{eye}_sub{sub_id}.mp4")
                    if not os.path.exists(candidate):
                        continue

                    existing_videos.append(candidate)
                    cap = cv2.VideoCapture(candidate)
                    if cap.isOpened():
                        video_path = candidate
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        cap.release()
                        break
                    cap.release()

                if video_path is None:
                    if existing_videos:
                        raise OSError(f"Could not open any eye video for subject {sub_id}: {existing_videos}")
                    continue

                if fps <= 0 or video_frame_count <= 0:
                    raise ValueError(f"Invalid video metadata for {video_path}: fps={fps}, frames={video_frame_count}")

                eye_name = os.path.basename(video_path).split("_")[0]
                annotation_path = os.path.join(self.dataset_dir, f"{eye_name}_sub{sub_id}.txt")
                if not os.path.exists(annotation_path):
                    raise FileNotFoundError(f"Missing frame timestamps: {annotation_path}")

                df = pd.read_csv(csv_path)
                if df.shape[1] < 2:
                    raise ValueError(f"Expected task block and action columns in {csv_path}")

                timestamps = pd.read_csv(
                    annotation_path,
                    sep=r"\s+",
                    header=None,
                    skiprows=1,
                    usecols=[0],
                    engine="python",
                ).iloc[:, 0].to_numpy(dtype=np.float64)
                if len(timestamps) != len(df):
                    raise ValueError(
                        f"Task rows ({len(df)}) do not match timestamp rows "
                        f"({len(timestamps)}) for subject {sub_id}"
                    )
                if not np.isfinite(timestamps).all():
                    raise ValueError(f"Non-finite frame timestamp in {annotation_path}")

                # These dataset timestamps map to zero-based frame indices at the video FPS.
                frame_indices = np.rint(timestamps * fps).astype(np.int64)
                if (
                    (frame_indices < 0).any()
                    or (frame_indices >= video_frame_count).any()
                    or (np.abs(timestamps * fps - frame_indices) > 0.1).any()
                ):
                    raise ValueError(
                        f"Frame timestamps do not map to valid frames in {video_path}"
                    )

                current_segment = []
                current_key = None
                current_label = None
                for frame_idx, row in zip(frame_indices, df.itertuples(index=False, name=None)):
                    task_block = str(row[0]).strip()
                    action = str(row[1]).strip()
                    label = self.load_map.get(task_block)
                    is_task_action = action in self.task_actions.get(task_block, set())
                    if self.only_cognitive and not task_block.startswith("cog"):
                        is_task_action = False
                    segment_key = (task_block, action)
                    is_contiguous = not current_segment or frame_idx == current_segment[-1] + 1

                    if label is None or not is_task_action or not is_contiguous or segment_key != current_key:
                        self._extract_clips_from_segment(video_path, current_segment, current_label)
                        current_segment = []
                        current_key = None
                        current_label = None

                    if label is not None and is_task_action:
                        if not current_segment:
                            current_key = segment_key
                            current_label = label
                        current_segment.append(int(frame_idx))

                self._extract_clips_from_segment(video_path, current_segment, current_label)

    def _extract_clips_from_segment(self, video_path, frame_indices, label):
        if not frame_indices or label is None:
            return

        required_span = (self.num_frames - 1) * self.frame_stride + 1
        n_frames = len(frame_indices)

        if n_frames < required_span:
            return

        for start_pos in range(0, n_frames - required_span + 1, self.clip_stride):
            start_frame = frame_indices[start_pos]
            self.samples.append((video_path, start_frame, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, start_frame, load_level = self.samples[idx]

        cap = cv2.VideoCapture(video_path)
        frames = []
        read_step = 0

        try:
            if not cap.isOpened():
                raise OSError(f"Could not open video: {video_path}")
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                raise RuntimeError(f"Could not seek to frame {start_frame} in {video_path}")

            while len(frames) < self.num_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise RuntimeError(
                        f"Could not read {self.num_frames} frames starting at frame "
                        f"{start_frame} from {video_path}"
                    )

                if read_step % self.frame_stride == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if self.target_size:
                        gray = resize_with_padding(gray, self.target_size)
                    frames.append(gray)

                read_step += 1
        finally:
            cap.release()

        frames = np.stack(frames)
        video_tensor = torch.tensor(frames, dtype=torch.float32).unsqueeze(0) / 255.0

        if self.rgb_format:
            video_tensor = video_tensor.repeat(3, 1, 1, 1)

        video_tensor = video_tensor.permute(1, 0, 2, 3)

        if self.transform:
            video_tensor = self.transform(video_tensor)
        
        if self.rgb_format:
            normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        else:
            normalize = Normalize(mean=[0.485], std=[0.229])
        video_tensor = normalize(video_tensor)
        video_tensor = video_tensor.permute(1, 0, 2, 3)

        target_tensor = torch.tensor(load_level, dtype=torch.long)

        return video_tensor, target_tensor


def get_subject_splits():
    """
    Restituisce una suddivisione dei soggetti del dataset IREye4Task per Train, Validation e Test.
    Nota: i soggetti 15 e 20 sono esclusi perché non dispongono di video pubblici[cite: 1].
    """
    # Soggetti disponibili con video: 1-14, 16-19 (18 soggetti in totale)[cite: 1]
    train_subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # ~67%
    val_subjects = [13, 14, 16]                              # ~16%
    test_subjects = [17, 18, 19]                             # ~16%

    return train_subjects, val_subjects, test_subjects


dataset_path = "/work/cvcs2026/LZMM/IREye4Task"
train_subs, val_subs, test_subs = get_subject_splits()

train_transforms = v2.Compose([
    v2.RandomResizedCrop(size=(224, 224),     # Simula micro-spostamenti della telecamera
                         scale=(0.85, 1.0),   # Prende sempre almeno l'85% dell'immagine (impossibile perdere la pupilla)
                         ratio=(1.0, 1.0),    # Mantiene il rapporto 1:1 (zero distorsione geometrica su pupilla e iride)
                         antialias=True),
    v2.RandomHorizontalFlip(p=0.5),                          # L'occhio destro specchiato sembra un occhio sinistro
    v2.ColorJitter(brightness=0.2, contrast=0.2),            # Altera i riflessi IR
])

val_test_transforms = v2.Compose([
    v2.Resize((224, 224), antialias=True),
])

# Dataset di addestramento (es. sequenze da 16 frame)
train_dataset = IREye4TaskVideoDataset(
    dataset_dir=dataset_path,
    subject_ids=train_subs,
    num_frames=32,
    frame_stride=4,
    transform=train_transforms,
    clip_stride=64,         # Finestre sovrapposte del 50% per il training
    rgb_format=True,        # Imposta True se la backbone Swin accetta 3 canali
)

# Dataset di validazione
val_dataset = IREye4TaskVideoDataset(
    dataset_dir=dataset_path,
    subject_ids=val_subs,
    num_frames=32,
    frame_stride=4,
    transform=val_test_transforms,
    clip_stride=64,        # Clip non sovrapposte per validazione
    rgb_format=True,
)

test_dataset = IREye4TaskVideoDataset(
    dataset_dir=dataset_path,
    subject_ids=test_subs,
    num_frames=16,
    transform=val_test_transforms,
    clip_stride=16,        # Clip non sovrapposte per validazione
    rgb_format=True,
)
