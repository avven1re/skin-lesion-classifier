from torchvision.transforms import v2
import torch
import skinlesion.config as config

def build_transforms(input_size: int, 
                        mean: list = config.IMAGENET_MEAN, 
                        std: list = config.IMAGENET_STD, 
                        *, 
                        is_train: bool = False) -> v2.Compose:
    
    if not isinstance(input_size, int):
        raise TypeError('input_size should be an integer')
    elif input_size <= 0:
        raise ValueError('input_size should greater than zero')
    
    seq = [
            v2.ToImage(),
            v2.Resize((input_size, input_size)),
    ]
    
    augmentation = [v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(45),
    ]
    
    postprocessing = [
        v2.ToDtype(torch.float32, scale = True),
        v2.Normalize(mean=mean, std=std),
    ]
    
    if is_train:
        seq.extend(augmentation)
    seq.extend(postprocessing)
    
    

    return v2.Compose(seq)