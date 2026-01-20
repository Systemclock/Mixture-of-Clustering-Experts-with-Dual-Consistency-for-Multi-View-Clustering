import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import torch

from network import Network
from utils import evaluate, new_P, target_distribution, info_nce_loss, balance_loss
from torch.utils.data import Dataset
import numpy as np
import argparse
import random
from Loda_data import load_data
from sklearn.cluster import KMeans



Dataname = 'C5'
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default=Dataname)
parser.add_argument('--batch_size', default=512, type=int)
parser.add_argument("--learning_rate", default=0.0001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--pre_epochs", default=500)
parser.add_argument("--num_experts", default=10)
parser.add_argument("--tune_epochs", default=10000)  # 50
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--alpha", default=0.01)
parser.add_argument("--beta", default=10)
parser.add_argument("--UpdateCoo", default=1000)
parser.add_argument("--Pre_train", default=True)
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 10  # 10 114514 3407
if args.dataset == 'ORL':
    args.batch_size = 256
PATH = './results/'
path = PATH + Dataname
args.save_dir = path
print("begin")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def pretrain():
    criterion = torch.nn.MSELoss()
    epoch = 0
    while epoch <= args.pre_epochs:
        model.train()
        tot_loss = 0.
        for batch_idx, (xs, _, _) in enumerate(data_loader):
            for v in range(view):
                xs[v] = xs[v].to(device)
            optimizer.zero_grad()
            _, xrs, _, _ = model(xs)
            loss_list = []
            for v in range(view):
                loss_list.append(criterion(xs[v], xrs[v]))
            loss = sum(loss_list)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()
        print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss / len(data_loader)))
        epoch += 1
    torch.save(model.state_dict(), args.save_dir + '/pretrain_weights.pth')


def fine_tune(global_sl, kl_w, ep_w):
    x = dataset.x
    y = dataset.labels
    view = args.view

    args.ARtime = 1
    x_gpu = [x_v.to(device) for x_v in x]
    global_sl_gpu = global_sl.to(device)
    print("deep cluster stage")

    ite = 0

    center_init = 0
    KL_function = torch.nn.KLDivLoss(reduction='batchmean')
    MSE_function = torch.nn.MSELoss()
    Losses = []

    ACC_res = []
    NMI_res = []
    ARI_res = []
    best_model_state = None
    best_acc = -np.inf
    best_nmi = -np.inf
    best_ari = -np.inf
    alignment_large = 0
    while True:
        # update target distribution
        if ite % args.UpdateCoo == 0:

            with torch.no_grad():
                model.eval()
                features = [[] for _ in range(view)]
                q_all = [[] for _ in range(view)]

                for i in range(0, x[0].shape[0], args.batch_size):
                    x_batch = [x_gpu[v][i:i + args.batch_size] for v in range(view)]
                    p_batch = global_sl_gpu[i:i + args.batch_size]
                    q, _, emb, _ = model(x_batch)
                    for v in range(view):
                        q_all[v].append(q[v])
                        features[v].append(emb[v])


                q_all = [torch.cat(qv, dim=0).cpu() for qv in q_all]
                features = [torch.cat(fea_list, dim=0).cpu() for fea_list in features]

                y_pred_sp = [q.argmax(1) for q in q_all]

                z = np.hstack([features[v].numpy() for v in range(view)])  # Ö±½Ó×ªnumpy

                kmean = KMeans(n_clusters=args.n_clusters, n_init=100)
                y_pred = kmean.fit_predict(z)
            preds = torch.stack(y_pred_sp, dim=0)  # [V, N]
            alignment = (preds == preds[0:1]).all(dim=0).float().mean().item()

            print('Aligned Ratio: %.2f%%. %d' % (alignment * 100, len(y)))

            if alignment > 0.90:
                alignment_large += 1
            else:
                alignment_large = 0
            if alignment_large < args.ARtime:
                Center_init = kmean.cluster_centers_
                new_p = new_P(z, Center_init)
                p = target_distribution(new_p)
                p = p.to(device)
                global_sl_gpu = p.detach().clone().to(device)
                center_init += 1
            else:
                break

        # train
        tot_loss = 0.
        recon_l = 0.
        kl_l = 0.
        batch_indices = list(range(0, len(x[0]), args.batch_size))

        for batch_idx, start_idx in enumerate(batch_indices):
            end_idx = min(start_idx + args.batch_size, len(x[0]))
            xs_batch = [x_gpu[v][start_idx:end_idx] for v in range(len(x))]
            p_batch = global_sl_gpu[start_idx:end_idx]

            optimizer.zero_grad()
            q, x_bar, encoder, gate_probs = model(xs_batch)

            kl_loss = 0.
            recon_loss = 0.
            clu_loss = 0.
            for v in range(len(xs_batch)):
                recon_loss += MSE_function(xs_batch[v], x_bar[v])
                kl_loss += KL_function(torch.log(q[v]), p_batch)

            # balance_loss = jsd_balance_loss(gate_probs)
            ba_loss = balance_loss(gate_probs)
            clu_loss = info_nce_loss(q)

            loss = kl_w * (kl_loss + clu_loss) + 1 * recon_loss + ep_w * ba_loss
            tot_loss += loss.item()
            loss.backward()
            optimizer.step()

        if ite % 100 == 0:
            print('Epoch {}'.format(ite), 'Loss:{:.6f}'.format(tot_loss / len(batch_indices)))
            model.eval()
            q_all = [[] for _ in range(view)]

            with torch.no_grad():
                for i in range(0, x[0].shape[0], args.batch_size):
                    x_batch = [x_gpu[v][i:i + args.batch_size] for v in range(view)]
                    p_label = global_sl_gpu[i:i + args.batch_size]
                    q_batch, _, _, _ = model(x_batch)
                    for v in range(view):
                        q_all[v].append(q_batch[v])

            q_all_views = [torch.cat(q_list, dim=0).cpu() for q_list in q_all]
            y_pred = [q.argmax(dim=1).numpy() for q in q_all_views]
            y_q = sum(q_all_views)
            y_mean_pred = y_q.argmax(dim=1).numpy()

            acc_all, nmi_all, ari_all, pur_all, fscore_all = evaluate(y, y_mean_pred)

            if best_acc < acc_all:
                best_acc = acc_all
                best_nmi = nmi_all
                best_ari = ari_all
                best_model_state = model.state_dict().copy()

        Losses.append(tot_loss / len(batch_indices))
        ite += 1
        if ite >= int(args.tune_epochs):
            break

    if best_model_state is not None:
        model_dir = f'./results/{args.dataset}/model_path/'
        os.makedirs(model_dir, exist_ok=True)

        model_path = os.path.join(model_dir, f'best_model_{kl_w}_{ep_w}.pth')
        torch.save(best_model_state, model_path)

    return best_acc, best_nmi, best_ari


if not os.path.exists('./results'):
    os.makedirs('./results')


T = 1
for i in range(T):
    setup_seed(seed)
    dataset = load_data(args.dataset)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    eval_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Keep order consistent for evaluation
        drop_last=False,
    )
    view = dataset.views
    view_shapes = []
    args.view = view
    for v in range(view):
        view_shapes.append(dataset.x[v].shape[1])
    n_clusters = len(np.unique(dataset.labels))
    args.n_clusters = n_clusters
    x = dataset.x
    y = dataset.labels
    sp = [0.001, 0.01, 0.1, 1, 10, 100]
    results = []
    iter = 1

    model_evel = False

    if model_evel == True:

        iter = 10

    else:
        for kl in range(len(sp)):
            # kl_w = sp[kl]
            kl_w = 0.01
            for ep in range(len(sp)):
                # ep_w = sp[ep]
                ep_w = 10
                print('----------')
                print('kl_w:', kl_w)
                print('ep_w:', ep_w)
                print('----------')

                ACCList = np.zeros((iter, 1))
                NMIList = np.zeros((iter, 1))
                ARIList = np.zeros((iter, 1))
                ACC_MEAN = np.zeros((1, 2))
                NMI_MEAN = np.zeros((1, 2))
                ARI_MEAN = np.zeros((1, 2))

                for it in range(iter):
                    model = Network(input_dim=view_shapes, feature_dim=args.feature_dim, view_shape=view,
                                    alpha=args.alpha,
                                    clusters=n_clusters, num_experts=args.num_experts, device=device)
                    model = model.to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                                 weight_decay=args.weight_decay)

                    args.Pre_train = False
                    if args.Pre_train:
                        pretrain()
                    else:
                        model.load_state_dict(torch.load(args.save_dir + '/pretrain_weights.pth'))

                    global_sl = torch.full((x[0].size(0), args.n_clusters), 1.0 / args.n_clusters).to(device)

                    best_acc, best_nmi, best_ari = fine_tune(global_sl, kl_w, ep_w)

                    ACCList[it, :] = best_acc
                    NMIList[it, :] = best_nmi
                    ARIList[it, :] = best_ari

                ACC_MEAN[0, :] = np.around([np.mean(ACCList), np.std(ACCList)], decimals=4)
                NMI_MEAN[0, :] = np.around([np.mean(NMIList), np.std(NMIList)], decimals=4)
                ARI_MEAN[0, :] = np.around([np.mean(ARIList), np.std(ARIList)], decimals=4)

                with open('./results/' + args.dataset + '/' + 'result1.txt', 'a') as f:
                    f.write(args.dataset + '_m_Result:' + '\n')
                    f.write('kl Loss:' + str(kl_w) + '\n')
                    f.write('expert Loss:' + str(ep_w) + '\n')
                    f.write('expert:' + str(args.num_experts) + '\n')
                    f.write('ACC_MEAN:' + str(ACC_MEAN[0][0] * 100) + '(' + str(ACC_MEAN[0][1] * 100) + ')\n')
                    f.write('NMI_MEAN:' + str(NMI_MEAN[0][0] * 100) + '(' + str(NMI_MEAN[0][1] * 100) + ')\n')
                    f.write('ARI_MEAN:' + str(ARI_MEAN[0][0] * 100) + '(' + str(ARI_MEAN[0][1] * 100) + ')\n')
                    f.write('\n')







