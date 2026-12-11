import logging
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import numpy as np

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import wandb

from datasets.ireye4task import VIDEO_SUBJECTS, loso
from models.lstm import LightLSTM, MILAvgLSTM, MILAttnLSTM
from utilities.earlystopper import EarlyStopping


if __name__ == "__main__":
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    wandb.login()
    wandb_project_name = "RNN Head"
    config = dict(
        dataset="IREye4Task",
        frame_stride=4,
        min_frames=16,
        architecture='MIL-Attn-LSTM',
        pupil_features=['x', 'y', 'diameter'],     # any of 'x', 'y', 'diameter': one LSTM input each
        output_dim=1,
        hidden_dim=16,
        num_layers=4,
        learning_rate=1e-4,
        num_epoches=50
    )
    run = wandb.init(project=wandb_project_name, config=config)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    print('Device:', device)

    # One bag per trial: windows of 32 frames, one every frame_stride frames, with the pupil features of each frame
    dataset_config = dict(
        modality='pupil',
        pupil_features=config['pupil_features'],
        mil=True,
        group_by='trial',
        num_frames=32,
        frame_stride=config['frame_stride'],
        min_frames=config['min_frames'],
    )
    # Bags have a different number of windows: batch_size=1 keeps the default collate
    loader_config = dict(
        batch_size=1,
        # The pupil features are already in memory: workers would only add the cost of starting them
        num_workers=0,
    )
    # Subjects with video, as in the video pipelines (ALL_SUBJECTS adds 15 and 20, pupil only)
    subjects = VIDEO_SUBJECTS

    print('Dataset config:')
    for key, value in dataset_config.items():
        print(f' - {key} : {value}')

    num_epochs = config['num_epoches']
    lr = config['learning_rate']

    test_accuracies = []
    test_f1s = []

    # Weights are saved in classification/rnn/checkpoints, wherever the script is launched from
    WEIGHTS_PATH = Path(__file__).parent / 'checkpoints'
    WEIGHTS_PATH.mkdir(exist_ok=True)

    best_val_loss = float('inf')
    best_val_loss_coords = (-1, -1)

    # Leave-one-subject-out: test on one subject, validate on the next one, train on the others.
    # The annotations are read once and cached: only the first fold takes a few seconds to load.
    folds = loso(subjects, **dataset_config)
    for fold_number, (test_subject, train_fold, val_fold, test_fold) in enumerate(folds):
        print('#' * 20)
        print(f'FOLD {fold_number}: test subject {test_subject}')
        print(f'{len(train_fold)} train, {len(val_fold)} validation, {len(test_fold)} test bags')
        print('#' * 20)

        model = MILAttnLSTM(
            input_size=len(config['pupil_features']),
            out_size=config['output_dim'],
            hidden_size=config['hidden_dim'],
            num_layers=config['num_layers']
        ).to(device)

        loss_fn = nn.BCEWithLogitsLoss().to(device)
        opt = Adam(model.parameters(), lr=lr)
        early_stop = EarlyStopping(delta=0.001, patience=7, verbose=True)

        train_dl = DataLoader(train_fold, shuffle=True, **loader_config)
        val_dl = DataLoader(val_fold, **loader_config)
        test_dl = DataLoader(test_fold, **loader_config)

        for epoch in range(num_epochs):
            print("=" * 20)
            print(f"EPOCH {epoch + 1}/{num_epochs}")

            model.train()

            train_loss = 0
            for i, (x, y) in enumerate(train_dl):
                x = x.to(device)                            # (1, K, 32, 3)
                y = y.float().unsqueeze(-1).to(device)      # (1, 1)

                opt.zero_grad()
                y_pred = model(x)
                loss = loss_fn(y_pred, y)
                loss.backward()

                opt.step()

                train_loss += loss.item()
                print(f"\t{i+1}/{len(train_dl)} train_loss: {loss.item():.4f}")

            with torch.no_grad():
                model.eval()

                val_loss = 0
                for x, y in val_dl:
                    x = x.to(device)
                    y = y.float().unsqueeze(-1).to(device)

                    y_pred = model(x)
                    loss = loss_fn(y_pred, y)
                    val_loss += loss.item()

                val_loss /= len(val_dl.dataset)
                print(f"\tAverage validation loss: {val_loss:.4f}")
                run.log({'validation_loss': val_loss})

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_loss_coords = (fold_number, epoch)
                    torch.save(model.state_dict(), WEIGHTS_PATH / f'{run.name}.pth')

                early_stop.check_early_stop(val_loss)

            if early_stop.stop_training:
                print('#' * 20)
                print(f"EARLY STOPPING REACHED at epoch {epoch}")
                print('#' * 20)
                break

            train_loss /= len(train_dl)
            print(f"\tAverage train loss: {train_loss:.4f}")
            run.log({'train_loss': train_loss})

        print(f"TRAINING COMPLETED!")

        with torch.no_grad():
            model.eval()

            y_pred = torch.empty(0)
            y_true = torch.empty(0)
            test_loss = 0
            for x, y in test_dl:
                x = x.to(device)
                y = y.float().unsqueeze(-1).to(device)

                pred = model(x)
                loss = loss_fn(pred, y)
                test_loss += loss.item()
                y_pred = torch.concat(
                    [y_pred, torch.round(torch.sigmoid(pred.cpu()))])
                y_true = torch.concat([y_true, y.cpu()])

            print(f'Average test loss:  {test_loss / len(test_dl.dataset)}')
            print(f'Accuracy:           {accuracy_score(y_true, y_pred)}')
            print(f'Precision:          {precision_score(y_true, y_pred)}')
            print(f'Recall:             {recall_score(y_true, y_pred)}')
            print(f'F1:                 {f1_score(y_true, y_pred)}')
            print('Confusion matrix:')
            print(f'{confusion_matrix(y_true, y_pred)}')

            test_accuracies.append(accuracy_score(y_true, y_pred))
            test_f1s.append(f1_score(y_true, y_pred))

    print('LOSO COMPLETED!')
    print(f'Average accuracy:\t{np.mean(np.array(test_accuracies))} +- {np.std(np.array(test_accuracies))}')
    print(f'Average F1-score:\t{np.mean(np.array(test_f1s))} +- {np.std(np.array(test_f1s))}')
