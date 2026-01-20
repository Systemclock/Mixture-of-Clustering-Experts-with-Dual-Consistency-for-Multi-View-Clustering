import os
import torch
import numpy as np
from network import Network
from Loda_data import load_data
from utils import evaluate
import argparse
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

def test_c5():
    parser = argparse.ArgumentParser(description='test')
    parser.add_argument('--dataset', default='C5')
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument("--num_experts", default=10, type=int)
    parser.add_argument("--feature_dim", default=10, type=int)
    parser.add_argument("--alpha", default=0.01, type=float)
    parser.add_argument("--kl_w", default=0.01, type=float)
    parser.add_argument("--ep_w", default=10, type=float)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    print(f"Loading dataset: {args.dataset}...")
    dataset = load_data(args.dataset)
    view_num = dataset.views
    view_shapes = [dataset.x[v].shape[1] for v in range(view_num)]
    n_clusters = len(np.unique(dataset.labels))


    x_gpu = [x_v.to(device) for x_v in dataset.x]
    y_true = dataset.labels

    print("Initializing model and loading weights...")
    model = Network(
        input_dim=view_shapes,
        feature_dim=args.feature_dim,
        view_shape=view_num,
        alpha=args.alpha,
        clusters=n_clusters,
        num_experts=args.num_experts,
        device=device
    ).to(device)

    model_path = f'./results/{args.dataset}/model_path/best_model_{args.kl_w}_{args.ep_w}.pth'

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Successfully loaded weights from: {model_path}")
    else:
        print(f"Error: Weight file not found at {model_path}")
        return


    model.eval()
    q_all = [[] for _ in range(view_num)]

    print("Running inference...")
    with torch.no_grad():
        for i in range(0, dataset.x[0].shape[0], args.batch_size):
            x_batch = [x_gpu[v][i:i + args.batch_size] for v in range(view_num)]

            q_batch, _, _, _ = model(x_batch)

            for v in range(view_num):
                q_all[v].append(q_batch[v])

    q_all_views = [torch.cat(q_list, dim=0).cpu() for q_list in q_all]

    y_q = sum(q_all_views)
    y_pred = y_q.argmax(dim=1).numpy()


    acc, nmi, ari, pur, fscore = evaluate(y_true, y_pred)


    print("\n" + "=" * 30)
    print(f"Final Results for {args.dataset}:")
    print(f"ACC: {acc * 100:.2f}%")
    print(f"NMI: {nmi * 100:.2f}%")
    print(f"ARI: {ari * 100:.2f}%")
    print(f"PUR: {pur * 100:.2f}%")
    print(f"F-score: {fscore * 100:.2f}%")
    print("=" * 30)


if __name__ == '__main__':
    test_c5()