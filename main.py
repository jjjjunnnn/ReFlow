import os

# Removed CUDA_VISIBLE_DEVICES to avoid duplicate settings; train.py handles device selection.
import torch
from train import Trainer
if __name__ == "__main__":
    checkpoint = "experiments/" + "exp004_rf/" + "checkpoint_epoch_41.pth"
    trainer = Trainer(checkpoint_path=checkpoint,rf=False)
    trainer()
    trainer.test(epoch = 1000,sampling_step=1,save_path="/home/intern6/T1FlAIR/results/rf/step_1")
    trainer.test(epoch = 1000,sampling_step=2,save_path="/home/intern6/T1FlAIR/results/rf/step_2")
    # trainer.test(epoch = 1000,sampling_step=5,save_path="/home/intern6/T1FlAIR/results/test/step_5")
    # trainer.test(epoch = 1000,sampling_step=10,save_path="/home/intern6/T1FlAIR/results/test/step_10")
    # trainer.test(epoch = 1000,sampling_step=5,save_path="/home/intern6/T1FlAIR/results/exp004_rf/step_5")
    # trainer.test(epoch = 1000,sampling_step=10,save_path="/home/intern6/T1FlAIR/results/exp004_rf/step_10")
