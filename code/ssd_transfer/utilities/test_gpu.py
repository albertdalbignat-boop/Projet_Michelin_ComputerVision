"""
You can first check if your computer is compatible with CUDA using `nvidia-smi` in cmd.
"""

import torch


def test_gpu():
    # Vérifier si CUDA est disponible
    print(f"CUDA est disponible : {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        # Afficher les informations sur le GPU
        print(f"Nombre de GPUs : {torch.cuda.device_count()}")
        print(f"Nom du GPU : {torch.cuda.get_device_name(0)}")
        
        # Créer un tenseur sur GPU
        x = torch.rand(5, 3).cuda()
        print(f"\nTenseur créé sur GPU :")
        print(x)
        print(f"Device du tenseur : {x.device}")
    else:
        print("Pas de GPU disponible. PyTorch utilisera le CPU.")

if __name__ == "__main__":
    test_gpu()
