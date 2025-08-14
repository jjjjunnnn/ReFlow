import torch
import torch.nn as nn
from model.tunet import TimeUnet
from torch import Tensor
from common.wrapper import timer
class RectifiedFlow(nn.Module):
    def __init__(
            self,
            device: torch.device,
            config
    ):
        super().__init__()
        self.device = device
        train_cfg = config['training']
        self.unet = TimeUnet(
            in_chans=train_cfg['in_chans'],
            out_chans=train_cfg['out_chans'],
            time_emb_dim=train_cfg['time_emb_dim'],
            chans=train_cfg['chans'],
            num_pool_layers=train_cfg['num_pool_layers']
        ).to(device)
        self.device = device
        self.config = config
        self.time_steps: int = train_cfg['time_steps']
        self.sampling_steps: int = train_cfg['sampling_steps']

    def forward(
            self,
            source:Tensor,
            target:Tensor,

    ) -> dict[str, Tensor]:
        """
        Forward pass of the Rectified Flow model.
        :param source: Input source tensor.
        :param target: Target tensor for training.
        :return: {'output': Tensor, 'target': Tensor}
        """
        batch_size = source.shape[0]
        t = torch.randint(
            low = 0,
            high = self.time_steps,
            size = (batch_size,),
            device=self.device
        )
        source = source.to(self.device)
        target = target.to(self.device)
        t_n = t / self.time_steps
        t_n_img = t_n.view(-1, 1, 1, 1)
        x_t = (t_n_img * target + (1 - t_n_img) * source).type(torch.float32)
        output_v = self.unet(x_t, t_n.type(torch.float32))
        target_v = target - source
        return {
            'output' : output_v,
            'target': target_v
        }
    @torch.inference_mode()
    @timer
    def construct(
            self,
            source:Tensor,
            sampling_steps:int 
    ) -> Tensor:
        batch_size = source.shape[0]
        x_t = source.to(self.device)
        # sampling_interval = self.time_steps /sampling_steps
        # times = torch.linspace(0, self.time_steps, sampling_steps, dtype = torch.float32, device=self.device)
 
        # dt = 1 / self.time_steps * sampling_interval
      
        # for i in range(sampling_steps):
        #     t = i * dt
        #     print(t)
        #     t_batch = torch.full(
        #         size=(batch_size,),
        #         fill_value=t ,
        #         device=self.device,
        #         dtype=torch.float32,
        #     )
        #     v_t = self.unet(x_t,t_batch)
        #     x_t = x_t + v_t * dt


        # log_t = torch.logspace(-4,0,sampling_steps + 1 , device = self.device, dtype=torch.float32)
        # time_points = 1.0 - log_t
       
        # for i in range(sampling_steps):
        #     t_now = time_points[i+1]
        #     t_next = time_points[i]
        #     dt = t_next - t_now

        #     t_batch = torch.full(
        #         size=(batch_size,),
        #         fill_value=t_now.item() if isinstance(t_now, torch.Tensor) else t_now,
        #         device=self.device,
        #         dtype=torch.float32,
        #     )
        #     v_t = self.unet(x_t, t_batch)
        #     x_t = x_t + v_t * dt
        # t_grid = torch.linspace(0.0, 1.0, steps=sampling_steps + 1, device=self.device, dtype=torch.float32)

        # for i in range(sampling_steps):
        #     t_now = t_grid[i]
        #     t_next = t_grid[i + 1]
        #     dt = t_next - t_now

        #     t_b_now  = torch.full((batch_size,), t_now.item(),  device=self.device, dtype=torch.float32)
        #     v_now = self.unet(x_t, t_b_now)

        #     x_pred = x_t + v_now * dt

        #     t_b_next = torch.full((batch_size,), t_next.item(), device=self.device, dtype=torch.float32)
        #     v_next = self.unet(x_pred, t_b_next)

        #     x_t = x_t + 0.5 * (v_now + v_next) * dt
        t_grid = torch.linspace(0.0, 1.0, steps=sampling_steps + 1, device=self.device, dtype=torch.float32)
        for i in range(sampling_steps):
            t_now = t_grid[i]
            t_next = t_grid[i + 1]
            dt = t_next - t_now
            t_batch = torch.full(
                size=(batch_size,),
                fill_value=t_now.item() if isinstance(t_now, torch.Tensor) else t_now,
                device=self.device,
                dtype=torch.float32,
            )
            v_t = self.unet(x_t,t_batch)
            x_t = x_t + v_t * dt
        return x_t