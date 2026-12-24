import torch
from skinlesion.make_MobileNetV2 import SkinLesionMobileNet
import skinlesion.config as config

def main():
    model = SkinLesionMobileNet()
    checkpoint_path = config.MODEL_DIR / "final_model.pth"
    onnx_path = config.MODEL_DIR / "skinlesion_final_model.onnx"
    model.load_state_dict(
        torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    )
    model.eval()

        
    input_size = config.TRAIN_CONFIG["input_size"]
    dummy_input = torch.randn(2, 3, input_size, input_size)


    torch.onnx.export(
        model, 
        (dummy_input,),
        onnx_path, 
        input_names=['input'], 
        output_names=['output'], 
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim('batch_size')}, ),
        external_data=False,
        verify = True,
    )

    print(f'Model exported to {onnx_path}')
    
if __name__ == "__main__":
    main()