"""Different numerical resolutions for 49 charge values and 9 source energies."""
import numpy as np
import torch
from torch import nn
from kan.KANLayer import KANLayer
from .modified_edges import NumericalSource


class SplitFirstLayer(nn.Module):
    def __init__(self, original, z_grid=24, e_grid=3, seed=1):
        super().__init__()
        self.in_dim, self.out_dim, self.k, self.num = 2, 4, 3, z_grid
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+2000)
            self.z_layer=KANLayer(1,4,num=z_grid,k=3,grid_eps=1.,noise_scale=.1).double()
            self.e_layer=KANLayer(1,4,num=e_grid,k=3,grid_eps=1.,noise_scale=.1).double()
        with torch.no_grad():
            self.z_layer.coef.copy_(original.coef[:1])
            self.z_layer.grid.copy_(original.grid[:1])
            for i,layer in enumerate([self.z_layer,self.e_layer]):
                layer.scale_base.copy_(original.scale_base[i:i+1])
                layer.scale_sp.copy_(original.scale_sp[i:i+1])
                layer.mask.copy_(original.mask[i:i+1])
        # The union contains every real breakpoint. It is used by the exact
        # polynomial compiler; training evaluates the two original splines.
        knots=np.unique(np.concatenate([self.z_layer.grid.detach().numpy().ravel(),
                                        self.e_layer.grid.detach().numpy().ravel()]))
        self.register_buffer('grid',torch.tensor(np.stack([knots,knots]),dtype=torch.float64))

    @property
    def scale_base(self):return torch.cat([self.z_layer.scale_base,self.e_layer.scale_base])

    @property
    def mask(self):return torch.cat([self.z_layer.mask,self.e_layer.mask])

    def forward(self,x):
        z=self.z_layer(x[:,:1]);e=self.e_layer(x[:,1:2])
        return (z[0]+e[0],*[torch.cat([z[i],e[i]],dim=2) for i in [1,2,3]])


class SplitGridSource(NumericalSource):
    def __init__(self,seed=1,grids=(24,5,5),scale=20.,energy_grid=3):
        super().__init__(seed,grids,scale)
        self.core.act_fun[0]=SplitFirstLayer(self.core.act_fun[0],grids[0],energy_grid,seed)
        self.config=dict(seed=seed,grids=list(grids),scale=scale,energy_grid=energy_grid)
