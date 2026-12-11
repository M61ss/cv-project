import logging
import sys
import time

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import KFold

import numpy as np

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, ConcatDataset, Subset
import wandb

from datasets.ireye4task import get_subject_splits, IREye4Task, train_transforms, val_test_transforms, mil_collate
from models.lstm import LightLSTM, MILAvgLSTM, MILAttnLSTM
from earlystopper import EarlyStopping


if __name__ == "__main__":
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    wandb.login()
    wandb_project_name = "RNN Head"
    config = dict(
        dataset="IREye4Task",
        frame_stride=4,
        min_frames=16,
        architecture='MIL-Attn-LSTM',
        kfold_splits=10,
        input_dim=3,
        output_dim=1,
        hidden_dim=16,
        num_layers=4,
        learning_rate=1e-4,
        num_epoches=50
    )
    run = wandb.init(project=wandb_project_name, config=config)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    print('Device:', device)

    dataset_config = dict(
        dataset_dir="/work/cvcs2026/LZMM/IREye4Task",
        group_by="trial",
        frame_stride=config['frame_stride'],
        min_frames=config['min_frames'],
        instance_length=32,
        load_frames=False,
        only_cognitive=False,
        rgb_format=True,
    )
    loader_config = dict(
        batch_size=1, 
        num_workers=8, 
        collate_fn=mil_collate
    )
    train_subs, val_subs, test_subs = get_subject_splits()

    start_time = time.perf_counter()
    train_dataset = IREye4Task(subject_ids=train_subs, transform=train_transforms, **dataset_config)
    val_dataset = IREye4Task(subject_ids=val_subs, transform=val_test_transforms, **dataset_config)
    test_dataset = IREye4Task(subject_ids=test_subs, transform=val_test_transforms, **dataset_config)

    print(f"Dataset loaded in {time.perf_counter() - start_time:.3f} s")
    for name, ds in (("Train", train_dataset), ("Validation", val_dataset), ("Test", test_dataset)):
        lengths = [len(s["frame_indices"]) for s in ds.samples]
        bags = [s["num_instances"] for s in ds.samples]
        print(f"{name}: {len(ds)} bags, frames per bag min/median/max = "
              f"{min(lengths)}/{int(np.median(lengths))}/{max(lengths)}, "
              f"instances of {dataset_config['instance_length']} frames per bag min/median/max = "
              f"{min(bags)}/{int(np.median(bags))}/{max(bags)}")
    print('Dataset config:')
    for key, value in dataset_config.items():
        print(f' - {key} : {value}')

    model = MILAttnLSTM(
        input_size=config['input_dim'],
        out_size=config['output_dim'],
        hidden_size=config['hidden_dim'],
        num_layers=config['num_layers']
    ).to(device)

    num_epochs = config['num_epoches']
    lr = config['learning_rate']

    loss_fn = nn.BCEWithLogitsLoss().to(device)
    opt = Adam(model.parameters(), lr=lr)
    early_stop = EarlyStopping(delta=0.001, patience=7, verbose=True)

    splits = config['kfold_splits']
    kfold = KFold(n_splits=splits, shuffle=True)
    full_dataset = ConcatDataset([train_dataset, test_dataset])

    test_accuracies = []
    test_f1s = []

    for fold_number, (train_idxs, test_idxs) in enumerate(kfold.split(full_dataset)):
        print('#' * 20)
        print(f'FOLD {fold_number}')
        print('#' * 20)

        train_fold = Subset(full_dataset, train_idxs)
        test_fold = Subset(full_dataset, test_idxs)
        train_dl = DataLoader(train_fold, shuffle=True, **loader_config)
        test_dl = DataLoader(test_fold, **loader_config)

        for epoch in range(num_epochs):
            print("=" * 20)
            print(f"EPOCH {epoch + 1}/{num_epochs}")

            model.train()

            train_loss = 0
            for i, train_batch in enumerate(train_dl):
                x = train_batch[1].to(device)
                y = train_batch[2].float().unsqueeze(-1).to(device)

                opt.zero_grad()
                y_pred = model(x)
                loss = loss_fn(y_pred, y)
                loss.backward()

                opt.step()

                train_loss += loss.item()
                print(f"\t{i+1}/{len(train_dl)} train_loss: {loss.item():.4f}")

            train_loss /= len(train_dl)
            print(f"\tAverage train loss: {train_loss:.4f}")
            run.log({'train_loss': train_loss})

        print(f"TRAINING COMPLETED!")

        with torch.no_grad():
            model.eval()

            y_pred = torch.empty(0)
            y_true = torch.empty(0)
            test_loss = 0
            for _, x, y, *_ in test_dl:
                x = x.to(device)
                y = y.float().unsqueeze(-1).to(device)

                pred = model(x)
                loss = loss_fn(pred, y)
                test_loss += loss.item()
                y_pred = torch.concat(
                    [y_pred, torch.round(torch.sigmoid(pred.cpu()))])
                y_true = torch.concat(
                    [y_true, torch.round(torch.sigmoid(y.cpu()))])

            print(f'Average test loss:  {test_loss / len(test_dl.dataset)}')
            print(f'Accuracy:           {accuracy_score(y_true, y_pred)}')
            print(f'Precision:          {precision_score(y_true, y_pred)}')
            print(f'Recall:             {recall_score(y_true, y_pred)}')
            print(f'F1:                 {f1_score(y_true, y_pred)}')
            print('Confusion matrix:')
            print(f'{confusion_matrix(y_true, y_pred)}')

            test_accuracies.append(accuracy_score(y_true, y_pred))
            test_f1s.append(f1_score(y_true, y_pred))

    print('K-FOLD COMPLETED!')
    print(f'Average accuracy:\t{np.mean(np.array(test_accuracies))} +- {np.std(np.array(test_accuracies))}')
    print(f'Average F1-score:\t{np.mean(np.array(test_f1s))} +- {np.std(np.array(test_f1s))}')
