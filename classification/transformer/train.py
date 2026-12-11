import logging
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import wandb

from models.transformer import TransformerClassifier
from datasets.ireye4task import IREye4Task, TRAIN_SUBJECTS, VAL_SUBJECTS, TEST_SUBJECTS
from utilities.earlystopper import EarlyStopping


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# One clip of 32 frames every 160 frames, one every 5 frames, inside each action
ds_config = dict(
    modality='pupil',
    pupil_features=['diameter'],    # any of 'x', 'y', 'diameter': d_model is their number
    group_by='action',
    num_frames=32,
    frame_stride=5,
    clip_stride=160,
)
train_dataset = DataLoader(IREye4Task(TRAIN_SUBJECTS, **ds_config), batch_size=1, shuffle=True)
val_dataset = DataLoader(IREye4Task(VAL_SUBJECTS, **ds_config), batch_size=1)
test_dataset = DataLoader(IREye4Task(TEST_SUBJECTS, **ds_config), batch_size=1)

wandb.login()
wandb_project_name = "Transformer Head"
config = {
    "dataset": "IREye4Task",
    'architecture': 'Vanilla TC CLS + Pos',
    'd_model': len(ds_config['pupil_features']),
    'num_classes': 1,
    'n_head': 1,
    'num_layers': 1,
    'learning_rate': 1e-4,
    "num_epoches": 50
}
run = wandb.init(project=wandb_project_name, config=(config | ds_config))

logging.basicConfig(stream=sys.stdout, level=logging.INFO)

print('Device:', device)

model = TransformerClassifier(
    d_model=config['d_model'],
    nhead=config['n_head'],
    num_classes=config['num_classes'],
    max_len=64
).to(device)

num_epochs = config['num_epoches']
lr = config['learning_rate']

loss_fn = nn.BCEWithLogitsLoss().to(device)
opt = Adam(model.parameters(), lr=lr)
early_stop = EarlyStopping(delta=0.001, patience=7, verbose=True)

# Weights are saved in classification/transformer/checkpoints, wherever the script is launched from
WEIGHTS_PATH = Path(__file__).parent / 'checkpoints'
WEIGHTS_PATH.mkdir(exist_ok=True)

best_val_loss = float('inf')
best_val_loss_epoch = -1

for epoch in range(num_epochs):
    print("=" * 20)
    print(f"EPOCH {epoch + 1}/{num_epochs}")

    model.train()

    train_loss = 0
    for i, (x, y) in enumerate(train_dataset):
        x = x.to(device)                            # (1, 32, d_model)
        y = y.float().unsqueeze(-1).to(device)      # (1, 1)

        opt.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()

        opt.step()

        train_loss += loss.item()
        print(f"\t{i}/{len(train_dataset)} train_loss: {loss.item():.4f}")

    train_loss /= len(train_dataset)
    print(f"\tAverage train loss: {train_loss:.4f}")
    run.log({'train_loss': train_loss})

    with torch.no_grad():
        model.eval()

        val_loss = 0
        for x, y in val_dataset:
            x = x.to(device)
            y = y.float().unsqueeze(-1).to(device)

            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            val_loss += loss.item()

        val_loss /= len(val_dataset)
        print(f"\tAverage validation loss: {val_loss:.4f}")
        run.log({'validation_loss': val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_loss_epoch = epoch + 1
            torch.save(model.state_dict(), WEIGHTS_PATH / f'{run.name}.pth')
        
        early_stop.check_early_stop(val_loss)

        if early_stop.stop_training:
            print('#' * 20)
            print(f"EARLY STOPPING REACHED at epoch {epoch}")
            print('#' * 20)
            break

print(f"TRAINING COMPLETED!")
print(f"best_metric: {best_val_loss:.4f} at epoch: {best_val_loss_epoch}")

with torch.no_grad():
    model.eval()

    y_pred = torch.empty(0)
    y_true = torch.empty(0)
    test_loss = 0
    for x, y in test_dataset:
        x = x.to(device)
        y = y.float().unsqueeze(-1).to(device)

        pred = model(x)
        loss = loss_fn(pred, y)
        test_loss += loss.item()
        y_pred = torch.concat([y_pred, torch.round(torch.sigmoid(pred.cpu()))])
        y_true = torch.concat([y_true, y.cpu()])

    print(f'Average test loss:  {test_loss / len(test_dataset)}')
    print(f'Accuracy:   {accuracy_score(y_true, y_pred)}')
    print(f'Precision:  {precision_score(y_true, y_pred)}')
    print(f'Recall:     {recall_score(y_true, y_pred)}')
    print(f'F1:         {f1_score(y_true, y_pred)}')
    print('Confusion matrix:')
    print(f'{confusion_matrix(y_true, y_pred)}')
