import torch
import torch.nn as nn
import numpy as np
import os
import argparse
import math


#import matplotlib.pyplot as plt
#plt.rcParams['font.family'] = 'Times New Roman'

from autospec_eigs_model import EigsBackbone, EigsInputAdapter, EigsEmbedding
from autospec_eigs_model import OneLayerMLPwithNorm
mlp_block_dict = {
    'mlp_norm': OneLayerMLPwithNorm,
}

def obtain_coefficients(model, input_vec, spec=None, approx_inference=True, args=None):
    if spec is None:
        spec = input_vec
    _, approx_coeffs_list, _, _ = model(input_vec, spec, args, train=True, coeff_only=True, approx_inference=approx_inference)

    all_coeffs = []
    for layer_idx, coeffs in enumerate(approx_coeffs_list):
        gamma = coeffs[:, 0].squeeze(0).clone().item()
        eta = coeffs[:, 1].squeeze(0).clone().item()
        alpha = coeffs[:, 2].squeeze(0).clone().item()
        beta = coeffs[:, 3].squeeze(0).clone().item()
        norm_factor = coeffs[:, 4].squeeze(0).clone().item()

        gamma /= (norm_factor + 1e-8)
        eta /= (norm_factor + 1e-8)
        alpha /= (norm_factor + 1e-8)
        beta /= (norm_factor + 1e-8)
        all_coeffs.append([gamma, eta, alpha, beta])

    return np.asarray(all_coeffs, dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_path', type=str, default='', help='Path to the model checkpoint')
    parser.add_argument('--input_dir', type=str, default='', help='Directory of input data')
    parser.add_argument('--degree', type=int, default=10, help='Input dimension')
    parser.add_argument('--save_dir', type=str, default='/pscratch/sd/z/zhliu02/repos/LearningNLA/eval_results', help='Directory to save evaluation results')
    parser.add_argument('--num_approx_eigvals', type=int, default=104)
    parser.add_argument('--test_k_idx', type=int, default=10, help='Number of desired eigenvalues to approximate during testing')
    parser.add_argument('--test_l_idx', type=int, default=100, help='Subspace dimension')
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    checkpoint_path = args.checkpoint_path

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading model from {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)

    base_model = EigsBackbone(m=1000, T=args.degree, num_coeffs=4, hid_dim=16, norm='aq_2_randperm', input_dim=5, num_layers=args.degree, mlp_block='mlp_norm', init_process=False).to(device)
    adapter_model = EigsInputAdapter(base_model).to(device)
    model = EigsEmbedding(adapter_model, eigs_dim=args.num_approx_eigvals, args=args).to(device)

    model.load_state_dict(state_dict)

    # input = np.load(os.path.join(args.input_dir, f'input_degree_{args.degree}.npy'))
    test_input = torch.tensor([0.9116346959, 0.9115789618, 0.9112478980, 0.9110997373, 0.9108872142,
        0.9107125360, 0.9105433022, 0.9104111893, 0.9102757531, 0.9100827980,
        0.9100025536, 0.9098811784, 0.9097790631, 0.9097391745, 0.9095375817,
        0.9094666353, 0.9093895533, 0.9092658472, 0.9090936984, 0.9089570796,
        0.9089006028, 0.9087643222, 0.9086936291, 0.9086120646, 0.9085227089,
        0.9085090255, 0.9083149462, 0.9082189530, 0.9081124301, 0.9079807068,
        0.9078502128, 0.9078038599, 0.9077322097, 0.9075809283, 0.9075461921,
        0.9073920983, 0.9073356549, 0.9073064132, 0.9071553028, 0.9070548419,
        0.9069841843, 0.9068513159, 0.9068293330, 0.9067464585, 0.9066795940,
        0.9066394058, 0.9065550700, 0.9065013966, 0.9064404764, 0.9063582208,
        0.9062498974, 0.9061558535, 0.9061053071, 0.9059636120, 0.9059120702,
        0.9058713459, 0.9057631312, 0.9056385807, 0.9054822457, 0.9054186123,
        0.9053313306, 0.9052851266, 0.9052301059, 0.9051444385, 0.9049733548,
        0.9048770461, 0.9048335783, 0.9046663403, 0.9045670487, 0.9044245383,
        0.9043494195, 0.9042526389, 0.9042322809, 0.9041345421, 0.9040398533,
        0.9040105190, 0.9037731315, 0.9036942220, 0.9036079498, 0.9035449762,
        0.9033441207, 0.9032813072, 0.9032148952, 0.9031200567, 0.9029494631,
        0.9028605663, 0.9027553818, 0.9027474966, 0.9026028591, 0.9025100291,
        0.9023658472, 0.9021748330, 0.9021111269, 0.9019602577, 0.9019345762,
        0.9018313666, 0.9016701242, 0.9015008166, 0.9014492815, 0.9012121508,
        0.9011219393, 0.9008980950, 0.9006813475, 0.9003902587, 0.0621995057,
        0.0623738355, 0.0622804895, 0.0624423069, 0.0622125312, 0.0620628021,
        0.0623208898, 0.0621401570, 0.0621957909, 0.0627488091, 0.0619826406,
        0.0625414161, 0.0621575775, 0.0622994422, 0.0622383803, 0.0628689475,
        0.0621022042, 0.0623539823, 0.0622211752, 0.0625477332, 0.0628541179,
        0.0625547700, 0.0627205209, 0.0628973504, 0.0624385455, 0.0625347012,
        0.0623002004, 0.0626202960, 0.0624594609, 0.0627380661, 0.0625600176,
        0.0628961758, 0.0628747195, 0.0630164687, 0.0625267125, 0.0629463439,
        0.0625957364, 0.0623762994, 0.0630919467, 0.0629563484, 0.0631031123,
        0.0625386982, 0.0626503449, 0.0628047304, 0.0631826189, 0.0629560971,
        0.0629775183, 0.0624817653, 0.0629542802, 0.0628135027, 0.0631325495,
        0.0626828122, 0.0626363835, 0.0629586597, 0.0626276333, 0.0629054144,
        0.0628118422, 0.0630226963, 0.0629101233, 0.0631606158, 0.0628160301,
        0.0630436253, 0.0633156859, 0.0629934032, 0.0631605171, 0.0632941067,
        0.0627921090, 0.0630793925, 0.0631693429, 0.0631773936, 0.0631425401,
        0.0635661833, 0.0632209657, 0.0636212825, 0.0629112752, 0.0630698835,
        0.0631919501, 0.0633406370, 0.0629882918, 0.0637865479, 0.0630729829,
        0.0635123848, 0.0633229433, 0.0632983295, 0.0632165767, 0.0632460816,
        0.0638904321, 0.0634704515, 0.0632780216, 0.0637319587, 0.0634913487,
        0.0635795750, 0.0639223599, 0.0635756505, 0.0639053895, 0.0638156809,
        0.0632857831, 0.0636753022, 0.0635009260, 0.0639766902, 0.0640019912,
        0.0641823002, 0.0639052560, 0.0637893231], device=device)
    # the test input consists of [top 20 approximated largest eigenvalues, corresponding residuals, bottom 20 approximated smallest eigenvalues, corresponding residuals]

    print("Obtaining coefficients...")
    coeffs = obtain_coefficients(model, test_input, args=args)
    print("Coefficients obtained:")
    print(coeffs)

    os.makedirs(args.save_dir, exist_ok=True)
    coeffs_dir = os.path.join(args.save_dir, 'obtained_coefficients.npy')
    np.save(coeffs_dir, coeffs)
    print(f"Coefficients saved to {coeffs_dir}")
    exit(0)