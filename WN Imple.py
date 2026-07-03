from torch import nn
import numpy as np
class CausalDialConv(nn.Module):
    def __init__(self, ic, oc, kernel, dilation):
        super().__init__()
        self.conv=nn.Conv1d(in_channels=ic,out_channels=oc,kernel_size=kernel, dilation=dilation, bias=False)
        self.pad=(kernel-1)*dilation
    def forward(self,x):
        x=nn.functional.pad(x,(self.pad,0))  #left pad
        return self.conv(x)


class ResiBlock(nn.Module):
    def __init__(self,ic, oc, kernel,dial,): #actually we cant just take in dialations cuz there is many layers
        super().__init__()
        dcc1=CausalDialConv(ic, oc, kernel,dial)



    def forward(self):
        pass




class WaveNet(nn.Module):
    def __init__(self,ic, oc, kernel, stack, layers):
        # stack and layers have basicaly the number of layers in a Residual block and how much the dilation stacks to in 2^n
        # for each layer there is a stack cuz each layer has its own convolution [2 of them actually if u remember the figure]

        super().__init__()
        self.nondcc1=CausalDialConv(ic,oc,kernel,dilation=1)
        npdilfunc=np.vectorize(self.build_dilation)
        self.dilations=npdilfunc(stack, layers)






    def forward(self):
       pass

    def build_dilation(self, stack, layers):

        dilall=[]

        for i in range(layers):
            dils = []
            for j in range (stack):
                dils.append(2**(j%10))

            dilall.append(dils)

        return dilall