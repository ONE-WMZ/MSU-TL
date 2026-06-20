import torch.nn as nn
from model_.unit_ import encoder_, decoder_, MSU_, Class_

#  ! %% Compute model parameters
def count_parameters(name, model, human_readable=True):
    total_params = sum(p.numel() for p in model.parameters())
    if not human_readable:
        print(f"{name}:{total_params}")
        return total_params
    # human can read
    print('-'*30)
    print(f"{name}:{total_params / 1e6:.3f}M")
    print('-'*30)
    return f"{total_params / 1e6:.3f}M"



# ! %% Case
# ! ----------------------------------------------------------------------------
count_parameters("encoder" ,encoder_(), human_readable=True)
count_parameters("decoder" ,decoder_(), human_readable=True)
count_parameters("MSU" ,MSU_(), human_readable=True)
count_parameters("Class" ,Class_(512, 2) , human_readable=True)
# ! ----------------------------------------------------------------------------
from model_.EEGNet_ import EEGNet
from model_.DeepNet_ import DeepNet

count_parameters("EEGNet" ,EEGNet(num_temporal_filts=64, 
                                    num_spatial_filts=4, 
                                    num_chans=16, 
                                    window_length=400, 
                                    avgpool_factor=2, 
                                    num_classes=2), human_readable=True)
count_parameters("DeepNet" ,DeepNet(
                                num_channels=16,
                                num_timepoints=400,
                                num_classes=2
                                ), human_readable=True)
