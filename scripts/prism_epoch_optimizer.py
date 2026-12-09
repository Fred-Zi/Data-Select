"""ms-swift 4.4.2 plugin for the PRISM first-epoch optimizer schedule."""
import math

from swift.optimizers import OptimizerCallback, optimizers_map
from torch.optim.lr_scheduler import LambdaLR


def make_lr_factor(updates_in_epoch):
    horizon = 10 * updates_in_epoch
    warm = max(1, math.ceil(horizon * 0.03))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, horizon - warm)))

    return factor


class PrismEpochAdamW(OptimizerCallback):
    def create_optimizer_and_scheduler(self, num_training_steps):
        batch = self.args.world_size * self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps
        rows = len(self.trainer.train_dataset)
        if rows != num_training_steps * batch:
            raise ValueError(f'PRISM epoch expects {num_training_steps * batch} training rows, loaded {rows}')
        self.trainer.create_optimizer()
        self.trainer.create_scheduler(num_training_steps, self.trainer.optimizer)

    def create_scheduler(self, num_training_steps, optimizer):
        return LambdaLR(optimizer, make_lr_factor(num_training_steps))


optimizers_map['prism_epoch_adamw'] = PrismEpochAdamW
