"""Keep a step-limited ms-swift smoke run inside the first epoch."""
from swift.callbacks import TrainerCallback, callbacks_map


class OneEpochGuard(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        # Transformers computes this using the actual distributed DataLoader.
        if state.num_train_epochs > 1:
            raise ValueError(
                f"--max-steps {args.max_steps} would require {state.num_train_epochs} epochs. "
                "Omit --max-steps for exactly one epoch or use a smaller smoke-test limit."
            )


callbacks_map["one_epoch_guard"] = OneEpochGuard
