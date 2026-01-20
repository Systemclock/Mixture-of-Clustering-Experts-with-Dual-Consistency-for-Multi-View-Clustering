import math

import numpy as np
import torch
from typing import Optional
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score
from sklearn.metrics.cluster._supervised import check_clusterings
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Dataset
import torch.nn.functional as F
# nmi ari acc pur fscore

def evaluate(label, pred):

    nmi = normalized_mutual_info_score(label, pred)
    ari = adjusted_rand_score(label, pred)
    resment, acc = cluster_accuracy(label, pred)
    pur = purity(label, pred)
    pre, recal, fscore = b3_precision_recall_fscore(label, pred)
    return acc, nmi, ari, pur, fscore

def diver_loss(q_exp):
    M = q_exp.size(1)
    loss = 0.0
    count = 0
    for i in range(M):
        for j in range(i+1, M):
            qi = q_exp[:, i, :].mean(dim=0)
            qj = q_exp[:, j, :].mean(dim=0)
            sim = F.cosine_similarity(qi, qj, dim=0)
            loss += sim
            count += 1

    return loss / count

def purity(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner

    return accuracy_score(y_true, y_voted_labels)


def cluster_accuracy(y_true, y_predicted, cluster_number: Optional[int] = None):
    """
    Calculate clustering accuracy after using the linear_sum_assignment function in SciPy to
    determine reassignments.

    :param y_true: list of true cluster numbers, an integer array 0-indexed
    :param y_predicted: list  of predicted cluster numbers, an integer array 0-indexed
    :param cluster_number: number of clusters, if None then calculated from input
    :return: reassignment dictionary, clustering accuracy
    """
    if cluster_number is None:
        cluster_number = (
            max(y_predicted.max(), y_true.max()) + 1
        )  # assume labels are 0-indexed
    count_matrix = np.zeros((cluster_number, cluster_number), dtype=np.int64)
    for i in range(y_predicted.size):
        count_matrix[y_predicted[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(count_matrix.max() - count_matrix)
    reassignment = dict(zip(row_ind, col_ind))
    accuracy = count_matrix[row_ind, col_ind].sum() / y_predicted.size
    return reassignment, accuracy

def b3_precision_recall_fscore(labels_true, labels_pred):
    """Compute the B^3 variant of precision, recall and F-score.
    Parameters
    ----------
    :param labels_true: 1d array containing the ground truth cluster labels.
    :param labels_pred: 1d array containing the predicted cluster labels.
    Returns
    -------
    :return float precision: calculated precision
    :return float recall: calculated recall
    :return float f_score: calculated f_score
    Reference
    ---------
    Amigo, Enrique, et al. "A comparison of extrinsic clustering evaluation
    metrics based on formal constraints." Information retrieval 12.4
    (2009): 461-486.
    """
    # Check that labels_* are 1d arrays and have the same size

    labels_true, labels_pred = check_clusterings(labels_true, labels_pred)

    # Check that input given is not the empty set
    if labels_true.shape == (0,):
        raise ValueError(
            "input labels must not be empty.")

    # Compute P/R/F scores
    n_samples = len(labels_true)
    true_clusters = {}  # true cluster_id => set of sample indices
    pred_clusters = {}  # pred cluster_id => set of sample indices

    for i in range(n_samples):
        true_cluster_id = labels_true[i]
        pred_cluster_id = labels_pred[i]

        if true_cluster_id not in true_clusters:
            true_clusters[true_cluster_id] = set()
        if pred_cluster_id not in pred_clusters:
            pred_clusters[pred_cluster_id] = set()

        true_clusters[true_cluster_id].add(i)
        pred_clusters[pred_cluster_id].add(i)

    for cluster_id, cluster in true_clusters.items():
        true_clusters[cluster_id] = frozenset(cluster)
    for cluster_id, cluster in pred_clusters.items():
        pred_clusters[cluster_id] = frozenset(cluster)

    precision = 0.0
    recall = 0.0

    intersections = {}

    for i in range(n_samples):
        pred_cluster_i = pred_clusters[labels_pred[i]]
        true_cluster_i = true_clusters[labels_true[i]]

        if (pred_cluster_i, true_cluster_i) in intersections:
            intersection = intersections[(pred_cluster_i, true_cluster_i)]
        else:
            intersection = pred_cluster_i.intersection(true_cluster_i)
            intersections[(pred_cluster_i, true_cluster_i)] = intersection

        precision += len(intersection) / len(pred_cluster_i)
        recall += len(intersection) / len(true_cluster_i)

    precision /= n_samples
    recall /= n_samples

    f_score = 2 * precision * recall / (precision + recall)

    return precision, recall, f_score

def target_distribution(batch: torch.Tensor) -> torch.Tensor:

    weight = (batch ** 2) / torch.sum(batch, 0)
    return (weight.t() / torch.sum(weight, 1)).t()


def new_P(inputs, centers):
    # eq (11)
    alpha = 1
    q = 1.0 / (1.0 + (np.sum(np.square(np.expand_dims(inputs, axis=1) - centers), axis=2) / alpha))
    q **= (alpha + 1.0) / 2.0
    q = np.transpose(np.transpose(q) / np.sum(q, axis=1))
    return torch.tensor(q)


def balance_loss(gate_list):
    V = len(gate_list)
    balance_loss = 0.0

    for gates_v in gate_list:
        # gates_v: [B, E]
        assert gates_v.dim() == 2
        B, E = gates_v.shape

        # p_e^v = 1/B * sum_i g_{i,e}^v
        p_v = gates_v.mean(dim=0)  # [E]

        # Switch-style balance: E * sum_e (p_e^v)^2
        balance_loss += (p_v * p_v).sum()

    balance_loss = E * balance_loss / V

    return balance_loss

def orthogonal_con(q):
    B, C = q.shape
    if C <= 1:
        return torch.tensor(0.0, device=q.device, requires_grad=True)

    q_norm = F.normalize(q, p=2, dim=0)  # [B, C], ||q^{(k)}||_2 = 1
    gram = torch.mm(q_norm.t(), q_norm)
    off_diag = gram - torch.diag_embed(torch.diag(gram))
    loss = (off_diag ** 2).mean()
    return loss


def sinkhorn(Q, eps=0.05, n_iters=3):
    Q = torch.exp(Q / eps).t()  # [K, B]
    B = Q.shape[1]
    K = Q.shape[0]
    # make the matrix sums to 1
    sum_Q = torch.sum(Q)
    Q /= sum_Q
    for it in range(n_iters):
        # normalize each row: total weight per prototype must be 1/K
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= K
        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B
    Q *= B  # recover
    return Q.t()

def sharpen(Q, T=0.5, eps=1e-8):
    Q = torch.clamp(Q, min=eps)
    Q = Q ** (1.0 / T)
    return Q / Q.sum(dim=-1, keepdim=True)


def info_nce_loss(q_list, eps=1e-8):
    V, B, C = q_list.shape

    with torch.no_grad():
        # # q_sharp = sharpen(q_list)
        # q_target_list = []
        # for v in range(V):
        #     # DEC target: square normalization + balancing
        #     q_target = target_distribution(q_list[v].detach())  # [B, C]
        #     q_target_list.append(q_target)
        #
        # q_targets = torch.stack(q_target_list, dim=0)

        Q = torch.stack(
            [sinkhorn(q_list[v]) for v in range(V)],
            dim=0
        )

    logP = torch.log(q_list + eps)  # [V, B, C]

    loss_contrast = 0.0
    for v in range(V):
        target = (Q.sum(dim=0) - Q[v]) / (V - 1)  # avg over other views
        loss_contrast += - (target * logP[v]).sum()

    total_loss = loss_contrast / (B * V * (V - 1))
    return total_loss


