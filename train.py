import os
import numpy as np
# Removed global CUDA_VISIBLE_DEVICES setting; enforce inside Trainer
import torch
import yaml
from model.rectified_flow import RectifiedFlow
from components.datawrapper import DataWrapper,get_data_wrapper_loader
from torch.utils.data import DataLoader
from components.metriccontroller import MetricController
from common.wrapper import timer, safe_run
from pathlib import Path
import time
from parts import train_epoch, save_checkpoint, log_summary , test_part,validation_part , load_checkpoint



class Trainer:
    def __init__(
        self,
      
        checkpoint_path: str | None = None,
        rf: bool = False
        
    ):
        # Force using physical GPU 1 for this trainer
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = '1'
        self.checkpoint = checkpoint_path
        self.rf = rf
        # After masking to GPU 1, the selected device is cuda:0
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
    def __call__(self):
        self.set_network()
        print("set_network complete")
        self.set_data()
        print("set_data complete")
        if self.rf == True:
            self.config['experiment']['name'] = 'exp004_rf'

    @safe_run
    def set_data(self)->None:
        if self.rf == False:
            m = 'train'
        else:
            m = 'ReFlow'
        self.train_data_loader,_,self.train_len = get_data_wrapper_loader(
            file_path=self.config['data']['path'],
            config=self.config,
            mode=m,
            num_workers=self.config['training']['num_workers'],
            batch=self.config['training']['batch_size'],
            shuffle=self.config['training']['shuffle']
        )
        self.val_data_loader,_,self.val_len = get_data_wrapper_loader(
            file_path=self.config['data']['path'],
            config=self.config,
            mode='validation',
            num_workers=self.config['training']['num_workers'],
            batch=self.config['training']['batch_size'],
            shuffle=self.config['training']['shuffle']
        )
        self.test_data_loader,_,self.test_len = get_data_wrapper_loader(
            file_path=self.config['data']['path'],
            config=self.config,
            mode='test',
            num_workers=self.config['training']['num_workers'],
            batch=self.config['training']['batch_size'],
            shuffle=self.config['training']['shuffle']
        )
        print(f"Train data length: {self.train_len}")
        print(f"Validation data length: {self.val_len}")
        print(f"Test data length: {self.test_len}")

    @safe_run
    def set_network(self) -> None:
            if self.checkpoint is None:
                with open('config.yaml', 'r') as file:
                    self.config = yaml.safe_load(file)
        # Store as float for time arithmetic
                self.config['training']['init_time'] = time.time()
                self.network = RectifiedFlow(
                    device=self.device,
                    config=self.config
                ).to(self.device)
                self.optimizer = torch.optim.Adam(
                    self.network.parameters(),
                    lr=self.config['training']['learning_rate']
                )
                print("Network and optimizer set.")
            else:
                load = load_checkpoint(
                    path=self.checkpoint,
                    device=self.device
                )
                self.network = load['model']
                self.optimizer = load['optimizer']
                self.network.to(self.device)
            
                self.config = load['config']
                self.config['training']['init_time'] = time.time()
                print("Network and optimizer loaded from checkpoint.")

    @safe_run
    @timer
    def train(self,
              do_test:bool = False) -> None:
        print("Starting training...")
        best_val_loss = float('inf')
        train_state = MetricController()
        for epoch in range(self.config['training']['start_epoch'] , self.config['training']['num_epochs'] + self.config['training']['start_epoch']):
            print(f"Epoch {epoch + 1}/{self.config['training']['num_epochs']}")
            train_state.reset()
            train_epoch(
                  train_state= train_state,
                  train_loader=self.train_data_loader,
                  optimizer=self.optimizer,
                  network=self.network,
                  device=self.device,
                  config=self.config
            )
            if (epoch + 1) % self.config['training']['checkpoint_interval'] == 0:
                print(f"Saving checkpoint for epoch {epoch + 1}")
                save_checkpoint(
                    epoch=epoch,
                    network=self.network,
                    optimizer=self.optimizer,
                        config=self.config
                )
            if (epoch + 1) % self.config['training']['validation_interval'] == 0:
               
                val_loss = self.validate(epoch)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        
                        network=self.network,
                        optimizer=self.optimizer,
                        config=self.config
                    )
        if do_test:
            self.test(epoch)
            


    @safe_run
    @timer
    def validate(self, epoch: int) -> float:
        metric_state = MetricController()
        metric_state.reset()
        print("Running validation...")
        with torch.no_grad():
            val_loss = validation_part(
                train_state=metric_state,
                train_loader=self.val_data_loader,
                network=self.network,
                optimizer=self.optimizer,
                device=self.device,
                config=self.config,
                epoch = epoch
            )
        print(f"Validation loss: {val_loss:0.3e}")
        return val_loss
    @safe_run
    @timer
    def test(self, epoch: int , sampling_step:int,save_path:str) -> None:
        metric_state = MetricController()
        metric_state.reset()
        print("Running test...")
        with torch.no_grad():
            test_part(
                epoch=epoch,
                train_state=metric_state,
                train_loader=self.test_data_loader,
                network=self.network,
                device=self.device,
                config=self.config,

                save_dir=save_path,
                do_save=True,
                sampling_step = sampling_step
            )