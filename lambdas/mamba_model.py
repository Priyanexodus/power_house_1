import mamba_helper
import numpy as np
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_1, _ = mamba_helper.load_model_for_inference("/content/mamba_deployment.pth", device=device)

preprocessed_data = [[ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
         0.00000000e+00,  0.00000000e+00,  1.00000000e+00,
         0.00000000e+00,  7.07106781e-01, -7.07106781e-01,
        -1.20208045e-01,  9.92748722e-01,  2.42900000e+00,
         7.55000000e-01,  3.03000000e-01,  3.71000000e+00,
         1.46000000e+00,  2.51000000e+02,  3.95000000e+00,
         1.03095000e+03,  8.50000000e-01,  3.71000000e+00,
         6.65875000e+00,  1.46000000e+00,  4.00250000e+00,
         2.51000000e+02,  2.65166667e+02,  3.95000000e+00,
         6.00166667e+00,  1.03095000e+03,  1.02022667e+03,
         8.50000000e-01,  8.31666667e-01]]

data = np.array(preprocessed_data)
response = mamba_helper.predict_with_loaded_model(model_1, data, device=device)

