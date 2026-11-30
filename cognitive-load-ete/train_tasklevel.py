from ireye4task_tasks import build_datasets, collate_task_bags
from config_tasklevel import checkpoint_dir, run, device
from attentionmil import AttentionMIL
import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from torch.utils.data import DataLoader
from torchvision.models.video import swin3d_t, Swin3D_T_Weights
from torchvision.models.video import r3d_18, R3D_18_Weights
from sklearn.metrics import classification_report, confusion_matrix
from earlystopper import EarlyStopping

# 1. Configurazione del dispositivo
print(f"Device: {device}")

# 2. Initialize the selected pretrained encoder and its normalization statistics
encoder_name = run.config["encoder"]
if encoder_name == "swin":
    weights = Swin3D_T_Weights.DEFAULT
    encoder = swin3d_t(weights=weights)
    embedding_dim = encoder.head.in_features
    encoder.head = nn.Identity()
    checkpoint_name = "swin_ireye4task_tasklevel.pth"
elif encoder_name in {"cnn", "r3d_18"}:
    weights = R3D_18_Weights.DEFAULT
    encoder = r3d_18(weights=weights)
    embedding_dim = encoder.fc.in_features
    encoder.fc = nn.Identity()
    checkpoint_name = 'r3d_tasklevel.pth'
else:
    raise ValueError(f"Unsupported encoder configured: {encoder_name}")

weight_transforms = weights.transforms()

# 3. Setup DataLoaders
dataset_path = "/work/cvcs2026/LZMM/IREye4Task"
train_dataset, val_dataset, test_dataset = build_datasets(
    dataset_dir=dataset_path,
    only_cognitive=False,
    normalization_mean=weight_transforms.mean,
    normalization_std=weight_transforms.std,
)

batch_size = run.config['batch_size']
loader_args = {
    "batch_size": batch_size,
    "num_workers": 4,
    "pin_memory": False,
    "collate_fn": collate_task_bags,
}
train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
if run.config['test']:
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)

encoder = encoder.to(device)

model = AttentionMIL(
    encoder,
    embedding_dim,
    dropout=run.config["dropout"],
    num_classes=run.config["output_classes"],
    window_batch_size=1,
    freeze_encoder=False,
).to(device)

# 4. Funzione di Loss e Ottimizzatore (Con LR Differenziato)
criterion = nn.CrossEntropyLoss()

# Assegniamo un LR intero alla head nuova, e un LR 10 volte più piccolo alla backbone pre-addestrata
base_lr = run.config['learning_rate']
mil_head_parameters = (
    list(model.attention_v.parameters())
    + list(model.attention_u.parameters())
    + list(model.attention_w.parameters())
    + list(model.classifier.parameters())
)
optimizer = optim.AdamW([
    {'params': model.encoder.parameters(), 'lr': base_lr * 0.1},
    {'params': mil_head_parameters, 'lr': base_lr},
], weight_decay=run.config['weight_decay'])

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# 5. Loop di Addestramento
num_epochs = run.config['epoches']
early_stop = EarlyStopping(delta=0.001, patience=5, verbose=True)
checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
os.makedirs(checkpoint_dir, exist_ok=True)
best_val_loss = float("inf")
best_val_loss_epoch = 0

for epoch in range(num_epochs):
    # --- FASE DI TRAINING ---
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for batch_idx, batch in enumerate(train_loader):
        bags = batch["windows"]
        targets = batch["labels"].to(device, non_blocking=True)

        if batch_idx == 0 and epoch == 0:
            print("Task bag window dimensions: ", [bag.shape for bag in bags])
            print("Targets: ", targets)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(bags)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        
        # Gradient Clipping per prevenire l'esplosione numerica
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * targets.size(0)
        _, predicted = torch.max(outputs, 1)
        total_train += targets.size(0)
        correct_train += (predicted == targets).sum().item()

    print(f"Training step of epoch {epoch} completed!")
    train_acc = correct_train / total_train
    train_loss = running_loss / total_train
    run.log({'train_loss': train_loss})
    run.log({'train_acc': train_acc})
    
    # --- FASE DI VALIDAZIONE ---
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    val_preds_list = []

    print(f"Starting validation step of epoch {epoch}!")
    with torch.no_grad():
        for batch in val_loader:
            bags = batch["windows"]
            targets = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(bags)
                loss = criterion(outputs, targets)

            val_loss += loss.item() * targets.size(0)
            _, predicted = torch.max(outputs, 1)
            total_val += targets.size(0)
            correct_val += (predicted == targets).sum().item()

            # Salviamo le predizioni
            val_preds_list.extend(predicted.cpu().numpy())

    if total_val == 0:
        raise RuntimeError("The validation set is empty")

    val_acc = correct_val / total_val
    val_loss /= total_val
    run.log({'val_loss': val_loss})
    run.log({'val_acc': val_acc})

    scheduler.step(val_loss)

    is_best = (
        early_stop.best_loss is None
        or val_loss < early_stop.best_loss - early_stop.delta
    )
    early_stop.check_early_stop(val_loss)
    if is_best:
        best_val_loss = val_loss
        best_val_loss_epoch = epoch + 1
        torch.save(model.state_dict(), checkpoint_path)

    # Diagnostica: Controlla se il modello prevede solo 0 o solo 1
    unique_preds, counts = np.unique(val_preds_list, return_counts=True)
    pred_distribution = dict(zip(unique_preds, counts))

    print(f"Epoch [{epoch+1:02d}/{num_epochs}] "
          f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")
    print(f"-> Distribuzione Predizioni Val: {pred_distribution}")

    if early_stop.stop_training:
        print('#' * 20)
        print(f"EARLY STOPPING REACHED at epoch {epoch + 1}")
        print('#' * 20)
        break

# Ripristiniamo il modello con la migliore loss di validazione prima di salvarlo o testarlo.
best_checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(best_checkpoint)
print(f"Best validation loss: {best_val_loss:.4f} at epoch {best_val_loss_epoch}")

print("Training completed!")

if run.config['test']:
    model.eval()
    test_loss = 0.0
    correct_test = 0
    total_test = 0
    test_targets = []
    test_preds = []

    print("Starting test step!")
    with torch.no_grad():
        for batch in test_loader:
            bags = batch["windows"]
            targets = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(bags)
                loss = criterion(outputs, targets)

            _, predicted = torch.max(outputs, 1)
            test_loss += loss.item() * targets.size(0)
            total_test += targets.size(0)
            correct_test += (predicted == targets).sum().item()
            test_targets.extend(targets.cpu().numpy())
            test_preds.extend(predicted.cpu().numpy())

    if total_test == 0:
        raise RuntimeError("The test set is empty")

    test_loss /= total_test
    test_acc = correct_test / total_test
    run.log({"test_loss": test_loss})
    run.log({"test_acc": test_acc})

    print(
        f"Test Loss: {test_loss:.4f} - Test Acc: {test_acc:.4f}"
    )
    print("--- Classification Report ---")
    print(classification_report(
        test_targets,
        test_preds,
        target_names=["Low Load (0)", "High Load (1)"],
        zero_division=0,
    ))
    print("--- Confusion Matrix ---")
    print(confusion_matrix(test_targets, test_preds))

