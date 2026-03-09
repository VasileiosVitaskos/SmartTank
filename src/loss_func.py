from config import Config
import torch.nn as nn

class KinematicSobolevLoss(nn.Module):
    def __init__(self, lambda_pos = Config.LOSS_LAMBDA_POS, lambda_vel=Config. LOSS_LAMBDA_VEL, lambda_acc=Config.LOSS_LAMBDA_ACC, delta=Config.LOSS_HUBER_DELTA):
        super().__init__()
        # Τα βάρη (lambdas) για την 0-άρα, 1-η και 2-η παράγωγο του συστήματος
        self.lambda_pos = lambda_pos
        self.lambda_vel = lambda_vel
        self.lambda_acc = lambda_acc
        
        # Η Huber Loss προστατεύει το σύστημα από τα outliers χωρίς "μαγικά" νούμερα
        self.robust_loss = nn.HuberLoss(delta=delta)

    def forward(self, predictions, targets):
        # predictions και targets έχουν σχήμα (Batch, 6)
        
        # 1. Σφάλμα Θέσης (Γωνίες q)
        loss_pos = self.robust_loss(predictions[:, 0:2], targets[:, 0:2])
        
        # 2. Σφάλμα Ταχύτητας (dq) - H^1 norm part
        loss_vel = self.robust_loss(predictions[:, 2:4], targets[:, 2:4])
        
        # 3. Σφάλμα Επιτάχυνσης (ddq) - H^2 norm part
        loss_acc = self.robust_loss(predictions[:, 4:6], targets[:, 4:6])
        
        # Σταθμισμένο άθροισμα (Sobolev H^2 Norm)
        total_loss = (self.lambda_pos * loss_pos) + \
                     (self.lambda_vel * loss_vel) + \
                     (self.lambda_acc * loss_acc)
                     
        return total_loss