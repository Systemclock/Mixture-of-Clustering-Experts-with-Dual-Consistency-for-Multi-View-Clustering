import torch
from sklearn import preprocessing
import scipy.io as sio
import numpy as np

import warnings

from torch.utils.data import Dataset

warnings.filterwarnings("ignore")

path = '../dataset/'

# 制作dataloader

class BBCSport(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'BBCSport.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class HW(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'handwritten_6viewsy.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        x4 = data['X'][0][3]
        x5 = data['X'][0][4]
        x6 = data['X'][0][5]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x4 = min_max_scaler.fit_transform(x4).astype(np.float32)
        self.x5 = min_max_scaler.fit_transform(x5).astype(np.float32)
        self.x6 = min_max_scaler.fit_transform(x6).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3), torch.from_numpy(self.x4),
                  torch.from_numpy(self.x5), torch.from_numpy(self.x6)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 6

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx]), torch.from_numpy(
            self.x4[idx]),torch.from_numpy(self.x5[idx]), torch.from_numpy(
            self.x6[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class Caltech(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'Caltech101-20.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        x4 = data['X'][0][3]
        x5 = data['X'][0][4]
        x6 = data['X'][0][5]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x4 = min_max_scaler.fit_transform(x4).astype(np.float32)
        self.x5 = min_max_scaler.fit_transform(x5).astype(np.float32)
        self.x6 = min_max_scaler.fit_transform(x6).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3), torch.from_numpy(self.x4),
                  torch.from_numpy(self.x5), torch.from_numpy(self.x6)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 6

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx]), torch.from_numpy(
            self.x4[idx]),torch.from_numpy(self.x5[idx]), torch.from_numpy(
            self.x6[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class C5(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'Caltech-5V.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        x4 = data['X'][0][3]
        x5 = data['X'][0][4]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x4 = min_max_scaler.fit_transform(x4).astype(np.float32)
        self.x5 = min_max_scaler.fit_transform(x5).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3), torch.from_numpy(self.x4),
                  torch.from_numpy(self.x5)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 5

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx]), torch.from_numpy(
            self.x4[idx]),torch.from_numpy(self.x5[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class C4(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'Caltech-5V.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        x4 = data['X'][0][3]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x4 = min_max_scaler.fit_transform(x4).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3), torch.from_numpy(self.x4)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 4

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx]), torch.from_numpy(
            self.x4[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class ORL(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'ORL.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        x4 = data['X'][0][3]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x4 = min_max_scaler.fit_transform(x4).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3), torch.from_numpy(self.x4)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 4

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx]), torch.from_numpy(
            self.x4[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class MNIST(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'NoisyMnist.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class MNIST_USPS(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'MNIST_USPS.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class Fashion(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'Fashion_MV.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 3

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class BDGP(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'BDGP.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

class PIE(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'PIE.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 3

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index


class ALOI(Dataset):

    def __init__(self, path):
        data = sio.loadmat(path + 'ALOI.mat')
        x1 = data['X'][0][0]
        x2 = data['X'][0][1]
        x3 = data['X'][0][2]
        x4 = data['X'][0][3]
        min_max_scaler = preprocessing.MinMaxScaler()
        self.x1 = min_max_scaler.fit_transform(x1).astype(np.float32)
        self.x2 = min_max_scaler.fit_transform(x2).astype(np.float32)
        self.x3 = min_max_scaler.fit_transform(x3).astype(np.float32)
        self.x4 = min_max_scaler.fit_transform(x4).astype(np.float32)
        self.x = [torch.from_numpy(self.x1), torch.from_numpy(self.x2), torch.from_numpy(self.x3), torch.from_numpy(self.x4)]
        Y = data['Y'].flatten().astype(np.int32)
        if np.min(Y) == 1:
            Y = Y - 1
        self.labels = torch.from_numpy(Y)
        self.views = 4

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        x = [torch.from_numpy(self.x1[idx]), torch.from_numpy(
            self.x2[idx]), torch.from_numpy(self.x3[idx]), torch.from_numpy(
            self.x4[idx])]
        y = self.labels[idx]
        index = torch.from_numpy((np.array(idx)))
        return x, y, index

def load_data(dataset):
    print("load: ", dataset)
    if dataset == 'BBCSport':
        return BBCSport(path)
    elif dataset == 'Caltech101-20':
        return Caltech(path)
    elif dataset == 'MNIST_USPS':
        return MNIST_USPS(path)
    elif dataset == 'Fashion':
        return Fashion(path)
    elif dataset == 'BDGP':
        return BDGP(path)
    elif dataset == "HW":
        return HW(path)
    elif dataset == "C5":
        return C5(path)
    elif dataset == "ORL":
        return ORL(path)
    elif dataset == "PIE":
        return PIE(path)
    elif dataset == "ALOI":
        return ALOI(path)
    else:
        raise ValueError('Not defined for loading %s' % dataset)