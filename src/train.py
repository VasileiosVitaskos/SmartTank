import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import Config
from fno_dataset import FNOSloshDataset
from fno_model import FNO3d
from loss_func import KinematicSobolevLoss
import os



def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fly off: {device}")
    dataset = FNOSloshDataset(data_dir = Config.DATA_DIR, x_mean=Config.X_MEAN, x_std=Config.X_STD, y_mean=Config.Y_MEAN, y_std=Config.Y_STD)
    dataloader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle =True) 
    model = FNO3d().to(device)
    if os.path.exists(Config.SAVE_MODEL_PATH):
        print(f"[*] Βρέθηκε υπάρχον μοντέλο: {Config.SAVE_MODEL_PATH}")
        model.load_state_dict(torch.load(Config.SAVE_MODEL_PATH, map_location=device, weights_only=True))
        print("[*] Συνεχίζουμε το Fine-Tuning...")
    else:
        print("[*] Δεν βρέθηκε παλιό μοντέλο. Ξεκινάμε από το μηδέν.")
    criterion = KinematicSobolevLoss() #Sobolev Loss (H2 norm) 
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=Config.SCHEDULER_STEP,gamma=Config.SCHEDULER_GAMMA)

    print(f"Start training")
    for epoch in range(1, Config.EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for batch_idx, (inputs, targets) in enumerate(dataloader):

            inputs = inputs.to(device)

            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += loss.item()
            if batch_idx % 100 == 0:
                print(f"we are at {batch_idx}")

        scheduler.step()

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch}/{Config.EPOCHS}] - Loss: {avg_loss:.6f}")

        if epoch % 10 == 0 or epoch == Config.EPOCHS:
            torch.save(model.state_dict(), Config.SAVE_MODEL_PATH)
            print(f"--> Checkpoint saved at Epoch {epoch}")

if __name__ == "__main__":
    main()
    
