import os
import cv2
import torch
import pandas as pd
import numpy as np
from torchvision.transforms import Normalize
from torchvision.transforms import v2
from torch.utils.data import Dataset

class IREye4TaskVideoDataset(Dataset):
    """
    Dataset PyTorch per caricare sequenze di frame IR (clip video) dal dataset IREye4Task.
    Pensato per modelli video 3D come Video Swin Transformer.
    
    - Input (x): Tensor video 4D con shape [C, T, H, W] (C=1 per IR, T=num_frames)
    - Target (y): Scalare torch.long (0 = Low Load, 1 = High Load)
    """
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
        :param rgb_format: Se True, duplica il canale IR su 3 canali [3, T, H, W] per backbone pre-addestrate su RGB.
        :param transform: Eventuali trasformazioni PyTorch.
        """
        self.dataset_dir = dataset_dir
        self.subject_ids = [str(s) for s in subject_ids] if subject_ids is not None else None
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.clip_stride = clip_stride
        self.target_size = target_size
        self.rgb_format = rgb_format
        self.transform = transform
        self.samples = []  # Tupla: (video_path, start_frame_idx, load_level)

        # Mappatura blocchi al livello di carico[cite: 1]
        self.load_map = {
            'cogL': 0, 'perL': 0, 'phyL': 0, 'comL': 0,
            'cogH': 1, 'perH': 1, 'phyH': 1, 'comH': 1
        }

        self._index_dataset()

    def _index_dataset(self):
        for file in sorted(os.listdir(self.dataset_dir)):
            if file.startswith("tasks_sub") and file.endswith(".csv"):
                sub_id = file.replace("tasks_sub", "").replace(".csv", "")

                # Filtro per soggetto per prevenire data leakage tra split
                if self.subject_ids is not None and sub_id not in self.subject_ids:
                    continue

                csv_path = os.path.join(self.dataset_dir, file)
                
                # Selezione video occhio destro (eye0) o occhio sinistro (eye1)[cite: 1]
                video_name = f"eye0_sub{sub_id}.mp4"
                video_path = os.path.join(self.dataset_dir, video_name)
                if not os.path.exists(video_path):
                    video_name = f"eye1_sub{sub_id}.mp4"
                    video_path = os.path.join(self.dataset_dir, video_name)

                # Salta se il video è assente (es. sub15 e sub20)[cite: 1]
                if not os.path.exists(video_path):
                    continue

                df = pd.read_csv(csv_path, header=None)
                
                current_segment = []
                current_label = None

                # Estrazione di segmenti contigui con etichetta uniforme
                for frame_idx, row in df.iterrows():
                    task_block = str(row[0]).strip()

                    if task_block in self.load_map:
                        label = self.load_map[task_block]
                        if current_label is None or current_label == label:
                            current_label = label
                            current_segment.append(frame_idx)
                        else:
                            self._extract_clips_from_segment(video_path, current_segment, current_label)
                            current_segment = [frame_idx]
                            current_label = label
                    else:
                        self._extract_clips_from_segment(video_path, current_segment, current_label)
                        current_segment = []
                        current_label = None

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
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        read_step = 0

        # Lettura sequenziale dei frame per massima velocità
        while len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if read_step % self.frame_stride == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # IR in scala di grigi[cite: 1]
                if self.target_size:
                    gray = cv2.resize(gray, self.target_size)
                frames.append(gray)

            read_step += 1

        cap.release()

        # Padding di sicurezza se la lettura del file fallisce in anticipo
        while len(frames) < self.num_frames:
            if len(frames) > 0:
                frames.append(frames[-1])
            else:
                frames.append(torch.zeros(self.target_size, dtype=torch.uint8).numpy())

        # Costruzione Tensor: [T, H, W] -> [1, T, H, W]
        frames = np.array(frames)
        video_tensor = torch.tensor(frames, dtype=torch.float32).unsqueeze(0) / 255.0

        # Prepara i canali RGB se richiesto: passa da [1, T, H, W] a [3, T, H, W]
        if self.rgb_format:
            video_tensor = video_tensor.repeat(3, 1, 1, 1)

        # 1. Permuta in [T, C, H, W] -> [16, 3, 224, 224]
        # In questo modo sia v2.transforms che Normalize vedono C=3 al posto giusto
        video_tensor = video_tensor.permute(1, 0, 2, 3)

        # 2. Applica le Data Augmentation (ColorJitter, RandomResizedCrop, ecc.)
        # v2 applica lo stesso crop/flip in modo coerente su tutti i 16 frame
        if self.transform:
            video_tensor = self.transform(video_tensor)
        
        # I valori standard prevengono l'esplosione/saturazione delle attivazioni
        normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # 3. Applica la Normalizzazione
        video_tensor = normalize(video_tensor)

        # 4. SOLO ORA riordina nel formato per Swin Transformer: [C, T, H, W] -> [3, 16, 224, 224]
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
    v2.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)), # Simula micro-spostamenti della telecamera
    v2.RandomHorizontalFlip(p=0.5),                          # L'occhio destro specchiato sembra un occhio sinistro
    v2.ColorJitter(brightness=0.2, contrast=0.2),            # Altera i riflessi IR
])


# Dataset di addestramento (es. sequenze da 16 frame)
train_dataset = IREye4TaskVideoDataset(
    dataset_dir=dataset_path,
    subject_ids=train_subs,
    num_frames=16,
    transform=train_transforms,
    clip_stride=8,         # Finestre sovrapposte del 50% per il training
    rgb_format=True,        # Imposta True se la backbone Swin accetta 3 canali
)

# Dataset di validazione
val_dataset = IREye4TaskVideoDataset(
    dataset_dir=dataset_path,
    subject_ids=val_subs,
    num_frames=16,
    clip_stride=16,        # Clip non sovrapposte per validazione
    rgb_format=True,
)

test_dataset = IREye4TaskVideoDataset(
    dataset_dir=dataset_path,
    subject_ids=val_subs,
    num_frames=16,
    clip_stride=16,        # Clip non sovrapposte per validazione
    rgb_format=True,
)
